"""Fine-tune a small pretrained YOLO model on the PPE photos.

Trial run:  python train.py --epochs 2 --name trial
Full run:   python train.py
Continue:   python train.py --resume
Export:     python train.py --export      (saves models/<name>.onnx)
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--size", type=int, default=640, help="picture size the model looks at")
    parser.add_argument("--name", default="ppe")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    if args.export:
        model = YOLO(f"runs/{args.name}/weights/best.pt")
        # end2end: the model itself removes double boxes, so the app needs no extra step
        exported = model.export(format="onnx", imgsz=args.size, device="cpu", end2end=True)
        Path("models").mkdir(exist_ok=True)
        shutil.copy(exported, f"models/{args.name}.onnx")
    elif args.resume:
        YOLO(f"runs/{args.name}/weights/last.pt").train(resume=True)
    else:
        YOLO(args.model).train(
            data="data/ppe/data.yaml", epochs=args.epochs, batch=args.batch, imgsz=args.size,
            patience=25, workers=2, seed=0, project=str(Path("runs").resolve()), name=args.name, exist_ok=True,
        )
