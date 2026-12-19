"""Find people and gear in a picture with the ONNX model. Runs on this machine only."""
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from rules import Detection
from tracker import overlap

MODEL = Path(__file__).parent / "models" / "ppe.onnx"
THRESHOLDS = MODEL.with_name("thresholds.json")  # chosen on the validation photos by evaluate.py
NAMES = ["person", "helmet", "vest", "no_helmet", "no_vest", "forklift"]


def letterbox(image, size):
    """Shrink the picture to fit size x size and fill the rest with grey."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_w, new_h = round(width * scale), round(height * scale)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + new_h, left:left + new_w] = cv2.resize(image, (new_w, new_h))
    return canvas, scale, left, top


def remove_doubles(found):
    """The model sometimes draws two boxes on one object. Keep only the surer one."""
    kept = []
    for d in sorted(found, key=lambda d: -d.score):
        if not any(k.label == d.label and overlap(k.box, d.box) > 0.8 for k in kept):
            kept.append(d)
    return kept


class Detector:
    def __init__(self, thresholds, model=MODEL, gpu=False, threads=0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0 = let the computer choose
        options.enable_cpu_mem_arena = False  # uses less memory, which matters on a free server
        provider = "CUDAExecutionProvider" if gpu else "CPUExecutionProvider"
        self.session = ort.InferenceSession(str(model), options, providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"{provider} is not available")
        self.input = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]  # the model looks at a square picture of this size
        self.thresholds = thresholds  # one lowest accepted score per class name

    def detect(self, image):
        """image: BGR picture. Returns (list of Detection, milliseconds used by the model)."""
        canvas, scale, left, top = letterbox(image, self.size)
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        start = time.perf_counter()
        rows = self.session.run(None, {self.input: tensor})[0][0]  # x1, y1, x2, y2, score, class
        model_ms = (time.perf_counter() - start) * 1000

        height, width = image.shape[:2]
        found = []
        for x1, y1, x2, y2, score, number in rows.tolist():
            label = NAMES[int(number)]
            if score < self.thresholds[label]:
                continue
            box = (max((x1 - left) / scale, 0), max((y1 - top) / scale, 0),
                   min((x2 - left) / scale, width), min((y2 - top) / scale, height))
            found.append(Detection(label, score, box))
        return remove_doubles(found), model_ms
