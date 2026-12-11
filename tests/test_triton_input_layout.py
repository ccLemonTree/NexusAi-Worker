import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tritonclient.grpc as grpc

from api.infer.Triton_model.rfdetr import rfdetr_detector
from api.infer.Triton_model.yolov5 import yolov5_detector
from api.infer.Triton_model.yolov11det import yolov11_detector


class TritonInputLayoutTest(unittest.TestCase):
    def test_detector_inputs_keep_identical_bytes_and_skip_unneeded_copy(self):
        img = np.random.default_rng(39).integers(0, 256, (67, 41, 3), dtype=np.uint8)
        for module, name, model, batched in (
            (yolov5_detector, "yolov5", "yolov5_persondog", False),
            (yolov11_detector, "yolov11det", "yolov11det_smoking", False),
            (rfdetr_detector, "rfdetr", "rfdetr_2xlargemd", True),
        ):
            with self.subTest(model=model):
                preprocessed = module.preprocess(img, (64, 64))
                legacy = preprocessed if batched else preprocessed[None]
                expected_bytes = legacy.astype(np.float32).tobytes()
                tensors = []

                class RecordingInput(grpc.InferInput):
                    def set_data_from_numpy(self, tensor):
                        tensors.append((tensor, self))
                        return super().set_data_from_numpy(tensor)

                config = {model: {
                    "input": [{"name": "input", "dims": [1, 3, 64, 64], "data_type": "TYPE_FP32"}],
                    "output": [], "model_version": "1", "conf_thres": .5, "label_names": [],
                }}
                client = SimpleNamespace(is_model_ready=lambda *_: False)
                with patch.object(module, "preprocess", return_value=preprocessed), patch.object(
                    module.grpcclient, "InferInput", RecordingInput
                ):
                    getattr(module, name)(client, model, config, img, {}, None)

                self.assertEqual(len(tensors), 1)
                tensor, builder = tensors[0]
                self.assertEqual(builder._get_content(), expected_bytes)
                self.assertTrue(tensor.flags.c_contiguous)
                if legacy.flags.c_contiguous:
                    self.assertTrue(np.shares_memory(tensor, preprocessed))
