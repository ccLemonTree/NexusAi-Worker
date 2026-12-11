import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor


class TaskTimingTest(unittest.IsolatedAsyncioTestCase):
    async def test_slow_log_sink_runs_after_sampling_and_reports_thread_cpu(self):
        import time
        from inference.task_timing import Sampler, span

        rows = []

        def slow_emit(row):
            time.sleep(0.005)
            rows.append(row)

        sampler = Sampler(180, every=1, emit=slow_emit)
        with sampler.request("topic:1:2"):
            with span("decode"):
                time.sleep(0.02)
            with span("async_request", thread_cpu=False):
                await asyncio.sleep(0)
        self.assertEqual([], rows)
        await sampler._stop()
        ends = {r["stage"]: r for r in rows if r["event"] == "end"}
        self.assertGreaterEqual(ends["decode"]["elapsed_ms"], 15)
        self.assertLess(ends["decode"]["thread_cpu_ms"], ends["decode"]["elapsed_ms"])
        self.assertNotIn("thread_cpu_ms", ends["async_request"])
        self.assertEqual("sampling_stopped", rows[-1]["event"])

    def new_sampler(self, seconds=180, tail=30):
        from inference.task_timing import Sampler

        self.events = []
        return Sampler(seconds, tail=tail, every=1, emit=self.events.append)

    async def test_default_off_and_expiry_stop_admitting(self):
        off = self.new_sampler(0)
        with off.request("topic:1:2") as trace:
            self.assertIsNone(trace)
        self.assertEqual([], self.events)
        sampler = self.new_sampler(0.01, 0.01)
        with sampler.request("topic:1:3") as trace:
            self.assertIsNotNone(trace)
        await asyncio.sleep(0.04)
        with sampler.request("topic:1:4") as trace:
            self.assertIsNone(trace)
        self.assertTrue(any(e["event"] == "sampling_stopped" for e in self.events))

    async def test_cross_thread_timing_survives_timeout(self):
        from inference.task_timing import bind, note, span, submit

        sampler = self.new_sampler()
        release = threading.Event()
        started = threading.Event()
        finished = threading.Event()

        def background():
            started.set()
            try:
                with span("second_stage", "smoking"):
                    release.wait(2)
                    submit(inner, "triton_pool", lambda: note("after_timeout")).result(1)
            finally:
                finished.set()

        with ThreadPoolExecutor(1) as outer, ThreadPoolExecutor(1) as inner:
            gate = threading.Event()
            outer.submit(gate.wait, 1)
            try:
                with sampler.request("topic:1:3"):
                    job = asyncio.get_running_loop().run_in_executor(
                        outer, bind("logic_pool", background)
                    )
                    await asyncio.sleep(0.02)
                    gate.set()
                    self.assertTrue(await asyncio.to_thread(started.wait, 1))
                    with self.assertRaises(asyncio.TimeoutError):
                        await asyncio.wait_for(job, 0.01)
                    note("model_timeout")
                release.set()
                self.assertTrue(await asyncio.to_thread(finished.wait, 2))
            finally:
                gate.set()
                release.set()
        await sampler._stop()
        rows = [e for e in self.events if e.get("task_id") == "topic:1:3"]
        self.assertEqual(1, len({e["trace_id"] for e in rows}))
        queued = next(e for e in rows if e.get("stage") == "logic_pool" and e["event"] == "start")
        self.assertGreaterEqual(queued["queue_ms"], 10)
        events = [e["event"] for e in rows]
        self.assertLess(events.index("model_timeout"), events.index("after_timeout"))
        timeout = next(e for e in rows if e["event"] == "model_timeout")
        self.assertIn("second_stage", {e["stage"] for e in timeout["active_spans"]})
        self.assertTrue(next(e for e in rows if e["event"] == "after_timeout")["after_timeout"])
        self.assertTrue(any(e.get("stage") == "second_stage" and e["event"] == "end" for e in rows))

    async def test_cutoff_marks_running_span_and_drops_later_events(self):
        from inference.task_timing import note, span

        sampler = self.new_sampler(0.01, 0.01)
        with sampler.request("topic:2:9"):
            with span("triton_rpc", "model"):
                await asyncio.sleep(0.04)
                note("too_late")
        rows = [e for e in self.events if e.get("task_id") == "topic:2:9"]
        self.assertTrue(any(e["event"] == "still_running" and e["stage"] == "triton_rpc" for e in rows))
        self.assertFalse(any(e["event"] in ("too_late", "end") for e in rows))

    async def test_jpeg_read_and_decode_have_separate_spans(self):
        import json
        import tempfile
        from pathlib import Path

        import cv2
        import numpy as np

        from inference.task_timing import read_local_jpeg
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "sample.jpg")
            self.assertTrue(cv2.imwrite(path, np.full((13, 17, 3), 90, np.uint8)))
            expected = cv2.imread(path)
            sampler = self.new_sampler()
            with sampler.request("model_analyse:2:10"):
                actual = read_local_jpeg(path)
            await sampler._stop()
            np.testing.assert_array_equal(expected, actual)
            ends = [e["stage"] for e in self.events if e["event"] == "end"]
            self.assertEqual(["file_read", "image_decode"], ends)
            self.assertNotIn(path, json.dumps(self.events))
