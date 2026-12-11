"""Bounded diagnostic spans for admitted Worker requests."""

import asyncio
import itertools
import json
import logging
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass

_current = ContextVar("worker_timing_trace", default=None)
_parent = ContextVar("worker_timing_parent", default=None)
_logger = logging.getLogger("inference")
MAX_EVENTS = 32_000


def _log(row):
    _logger.info("worker_timing %s", json.dumps(row, ensure_ascii=True))


@dataclass
class Trace:
    sampler: "Sampler"
    task_id: str
    id: int
    started: float
    timed_out: bool = False


class Sampler:
    def __init__(self, seconds, *, tail=30, every=4, emit=_log):
        self.seconds = max(0, min(seconds, 180))
        self.tail = tail
        self.every = every
        self.emit = emit
        self.deadline = None
        self.cutoff = None
        self.lock = threading.Lock()
        self.ids = itertools.count(1)
        self.requests = 0
        self.active = {}
        self.rows = []
        self.dropped = 0

    def _buffer(self, row):
        if len(self.rows) < MAX_EVENTS:
            self.rows.append(row)
        else:
            self.dropped += 1

    def _write(self, trace, event, now, **fields):
        self._buffer(dict(event=event, task_id=trace.task_id, trace_id=trace.id,
                       at_ms=round((now - trace.started) * 1000, 3),
                       after_timeout=trace.timed_out, **fields))

    @contextmanager
    def request(self, task_id):
        if not self.seconds:
            yield None
            return
        now = time.monotonic()
        if self.deadline is not None and now >= self.deadline:
            yield None
            return
        if self.deadline is None:
            self.deadline = now + self.seconds
            self.cutoff = self.deadline + self.tail
            loop = asyncio.get_running_loop()
            loop.call_later(self.seconds + self.tail, lambda: loop.create_task(self._stop()))
            self._buffer({"event": "sampling_started", "seconds": self.seconds, "tail": self.tail,
                          "start_unix": time.time()})
        self.requests += 1
        if (self.requests - 1) % self.every:
            yield None
            return
        trace = Trace(self, task_id, next(self.ids), now)
        token = _current.set(trace)
        try:
            yield trace
        finally:
            _current.reset(token)

    async def _stop(self):
        with self.lock:
            now = self.cutoff = min(self.cutoff, time.monotonic())
            for sid, (trace, start, fields) in self.active.items():
                self._write(trace, "still_running", now, span_id=sid,
                            elapsed_ms=round((now - start) * 1000, 3), **fields)
            self.active.clear()
            rows, self.rows = self.rows, []
        await asyncio.to_thread(self._flush, rows)

    def _flush(self, rows):
        for row in rows:
            self.emit(row)
        self.emit({"event": "admission_stopped"})
        self.emit({"event": "sampling_stopped", "dropped": self.dropped})


def note(event, **fields):
    trace = _current.get()
    if trace is None:
        return
    sampler = trace.sampler
    with sampler.lock:
        now = time.monotonic()
        if now >= sampler.cutoff:
            return
        if event == "model_timeout":
            trace.timed_out = True
            fields["active_spans"] = [
                dict(span_id=sid, elapsed_ms=round((now - start) * 1000, 3), **details)
                for sid, (owner, start, details) in sampler.active.items() if owner is trace
            ]
        sampler._write(trace, event, now, **fields)


def sampling():
    trace = _current.get()
    return trace is not None and time.monotonic() < trace.sampler.cutoff


@contextmanager
def span(stage, name=None, *, queued_at=None, thread_cpu=True):
    trace = _current.get()
    if trace is None:
        yield
        return
    sampler = trace.sampler
    fields = dict(stage=stage, name=name, parent_id=_parent.get())
    with sampler.lock:
        now = time.monotonic()
        sid = None
        if now < sampler.cutoff:
            sid = next(sampler.ids)
            sampler.active[sid] = (trace, now, fields)
            queue = {} if queued_at is None else {"queue_ms": round((now - queued_at) * 1000, 3)}
            sampler._write(trace, "start", now, span_id=sid, **queue, **fields)
    if sid is None:
        yield
        return
    token = _parent.set(sid)
    outcome = "ok"
    now = time.monotonic()
    cpu = time.thread_time_ns() if thread_cpu else None
    try:
        yield
    except BaseException:
        outcome = "error"
        raise
    finally:
        now_end = time.monotonic()
        cpu_fields = {} if cpu is None else {"thread_cpu_ms": round((time.thread_time_ns() - cpu) / 1e6, 3)}
        _parent.reset(token)
        with sampler.lock:
            if sampler.active.pop(sid, None) is not None and now_end < sampler.cutoff:
                sampler._write(trace, "end", now_end, span_id=sid, outcome=outcome,
                               elapsed_ms=round((now_end - now) * 1000, 3), **cpu_fields, **fields)


def bind(stage, fn, *, name=None):
    if _current.get() is None:
        return fn
    context = copy_context()
    queued_at = time.monotonic()

    def call(*args, **kwargs):
        def run():
            with span(stage, name, queued_at=queued_at):
                return fn(*args, **kwargs)

        return context.run(run)

    return call


def submit(pool, stage, fn, *args, name=None, **kwargs):
    return pool.submit(bind(stage, fn, name=name), *args, **kwargs)


def timed(stage, name, fn, *args, **kwargs):
    if _current.get() is None:
        return fn(*args, **kwargs)
    with span(stage, name):
        return fn(*args, **kwargs)


def read_local_jpeg(path):
    import cv2
    import numpy as np

    try:
        with span("file_read"):
            with open(path, "rb") as image_file:
                data = image_file.read()
        with span("image_decode"):
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is not None:
            return image
    except (OSError, cv2.error):
        pass
    # Preserve the original reader for unusual inputs and failures.
    return cv2.imread(path)
