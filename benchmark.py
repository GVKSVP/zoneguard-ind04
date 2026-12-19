"""Measure speed for each step. Close other programs first. Run: python benchmark.py [--gpu]"""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from detector import THRESHOLDS, Detector
from monitor import draw
from rules import Zone, check_scene

ZONES = [Zone("Whole floor", [(0, 0.3), (1, 0.3), (1, 1), (0, 1)], ("helmet", "vest"))]


def hardware(gpu):
    command = "nvidia-smi --query-gpu=name --format=csv,noheader" if gpu else \
        'powershell -c "(Get-CimInstance Win32_Processor).Name"'
    return subprocess.run(command, capture_output=True, text=True, shell=True).stdout.strip()


def measure(model, gpu, threads=0, images=100):
    files = sorted(Path("data/ppe/images/val").glob("*.jpg"))[:images]
    detector = Detector(json.loads(THRESHOLDS.read_text()), model, gpu, threads)
    first = cv2.imread(str(files[0]))
    for _ in range(20):  # warm up
        detector.detect(first)
    times = {"loading": [], "detection": [], "rules": [], "drawing": [], "total": []}
    for file in files:
        marks = [time.perf_counter()]
        image = cv2.imread(str(file))
        marks.append(time.perf_counter())
        found, _ = detector.detect(image)
        marks.append(time.perf_counter())
        people = check_scene(found, ZONES, (image.shape[1], image.shape[0]), True)
        marks.append(time.perf_counter())
        draw(image, people, ZONES, True)
        marks.append(time.perf_counter())
        steps = np.diff(marks) * 1000
        for name, value in zip(times, [*steps, sum(steps)]):
            times[name].append(value)
    return {name: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))} for name, v in times.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.gpu:
        ort.preload_dlls()  # finds the CUDA files that come with PyTorch
    output = {"hardware": hardware(args.gpu), "system": platform.platform(), "onnxruntime": ort.__version__,
              "images": 100, "note": "Laptop measurement used for a simulation. This is not the speed of a small edge device."}
    for model in sorted(Path("models").glob("*.onnx")):
        output[model.stem] = measure(model, args.gpu)
        if not args.gpu:
            output[model.stem + "_2_threads"] = measure(model, False, threads=2)
    Path(f"results/latency_{'gpu' if args.gpu else 'cpu'}.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))
