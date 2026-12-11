import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from api.infer.Triton_model.yolov11det import yolov11_detector as detector
from api.infer.Triton_model.yolov11det.utils import processing


class SmokingPostprocessTests(unittest.TestCase):
    def predict(self, rows, rules):
        name = "yolov11det_smoking"
        config = {name: {
            "input": [{"name": "input", "dims": [1, 3, 64, 64], "data_type": "TYPE_FP32"}],
            "output": [{"name": "output"}],
            "model_version": "1", "label_names": ["smoke"],
            "conf_thres": .85, "iou_thres": .2,
        }}
        output = np.asarray(rows, dtype=np.float32).T[None]
        reads = []

        def read(key):
            reads.append(key)
            return output

        client = SimpleNamespace(is_model_ready=lambda *_: True,
                                 infer=lambda **_: SimpleNamespace(as_numpy=read))
        boxes, _ = detector.yolov11det(client, name, config, np.zeros((64, 80, 3), np.uint8), rules, None)
        return boxes, reads

    def test_reads_output_once_and_skips_low_scoring_nms_candidates(self):
        rows = [[15, 16, 8, 8, .9], [46, 40, 8, 8, .1]]
        with patch.object(detector, "postprocess", wraps=processing.postprocess) as postprocess:
            boxes, reads = self.predict(rows, {"smoke": {"conf": .85}})
        self.assertEqual(2, len(boxes))
        self.assertEqual(["output"], reads)
        self.assertGreater(postprocess.call_args.kwargs.get("output_conf", 0), .8)

    def test_preserves_coordinates_threshold_rounding_ties_and_order(self):
        rng = np.random.default_rng(731)
        rows = np.column_stack((rng.integers(-4, 68, (140, 2)),
                                rng.integers(1, 40, (140, 2)),
                                rng.choice([0, .02, .5999, .6049, .6051, .86, .95], 140))).astype(np.float32)
        output = rows.T[None]
        baseline = processing.postprocess(output, 80, 64, [64, 64], 0.0, .2, ["smoke"])
        for threshold in (0.0, .599, .6049, .85, .99):
            for rules in ({}, {"smoke": {"conf": threshold}}, {"other": {"conf": threshold}}):
                with self.subTest(threshold=threshold, rules=rules):
                    expected = [vars(box) for box in baseline
                                if (not rules or box.classname in rules)
                                and box.confidence > (threshold if rules else .85)
                                for _ in range(2 if rules else 1)]
                    actual, _ = self.predict(rows, rules)
                    self.assertEqual(expected, [vars(box) for box in actual])
