import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from api.infer.Triton_model.yolov5 import yolov5_detector as detector
from api.infer.Triton_model.yolov5.utils import processing


class PersondogPostprocessTest(unittest.TestCase):
    classes = ["personnew", "dognew", "catnew"]
    model = "yolov5_persondog"

    def predict(self, rows, rules):
        output = np.asarray(rows, dtype=np.float32)[None]
        reads = []

        def read(name):
            reads.append(name)
            return output

        client = SimpleNamespace(is_model_ready=lambda *_: True,
                                 infer=lambda **_: SimpleNamespace(as_numpy=read))
        config = {self.model: {
            "input": [{"name": "input", "dims": [1, 3, 64, 64], "data_type": "TYPE_FP32"}],
            "output": [{"name": "output"}], "model_version": "1",
            "label_names": self.classes, "conf_thres": .25, "iou_thres": .2,
        }}
        boxes, _ = detector.yolov5(client, self.model, config, np.zeros((64, 80, 3), np.uint8), rules, None)
        return [vars(b) for b in boxes], reads

    def test_reads_output_once_and_prunes_only_low_score_tail(self):
        rows = [[10, 10, 8, 8, .9, .9, .1, .1], [30, 30, 8, 8, .1, .9, .1, .1]]
        with patch.object(processing, "xywh2xyxy", wraps=processing.xywh2xyxy) as scale:
            boxes, reads = self.predict(rows, {"personnew": {"conf": .8}})
        self.assertEqual(1, len(boxes))
        self.assertEqual(["output"], reads)
        self.assertEqual(1, len(scale.call_args.args[0]))

    def test_preserves_full_results_across_thresholds_and_cross_class_suppression(self):
        rng = np.random.default_rng(731)
        rows = np.column_stack((rng.integers(-4, 68, (220, 2)),
                                rng.integers(1, 40, (220, 2)),
                                rng.choice([0, .02, .5999, .6049, .6051, .86, .95], 220),
                                np.eye(3)[rng.integers(0, 3, 220)])).astype(np.float32)
        # An unrequested cat still suppresses the overlapping person.
        rows = np.vstack(([[4, 4, 7, 7, .99, 0, 0, 1], [4, 4, 7, 7, .98, 1, 0, 0]], rows))
        baseline = processing.postprocess(rows.astype(np.float32)[None], 80, 64, [64, 64], 0.0, .2, self.classes)
        for rules in ({}, {"personnew": {"conf": .6}},
                      {"personnew": {"conf": .599}, "dognew": {"conf": .86}},
                      {"personnew": {"conf": .0}}, {"personnew": {"conf": .99}}):
            with self.subTest(rules=rules):
                expected = [vars(b) for b in baseline
                            if b.classname in rules and b.confidence > rules[b.classname]["conf"]]
                self.assertEqual(expected, self.predict(rows, rules)[0])
