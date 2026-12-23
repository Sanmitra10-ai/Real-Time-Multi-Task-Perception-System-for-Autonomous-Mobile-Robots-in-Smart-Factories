#!/usr/bin/env python3
"""Fine-tune YOLO nano on LOCO pallets and forklifts. Defaults fit a 4 GB GPU."""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/ws/data/loco_yolo/loco.yaml')
    ap.add_argument('--weights', default='/ws/weights/yolo11n.pt')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--fraction', type=float, default=1.0, help='share of the training images to use')
    ap.add_argument('--device', default='0')
    ap.add_argument('--project', default='/ws/runs')
    ap.add_argument('--name', default='loco')
    ap.add_argument('--resume', action='store_true', help='continue a run that was interrupted')
    a = ap.parse_args()

    last = Path(a.project) / a.name / 'weights' / 'last.pt'
    if a.resume:
        YOLO(str(last)).train(resume=True)
        return
    YOLO(a.weights).train(
        data=a.data, epochs=a.epochs, patience=12, batch=a.batch, imgsz=640, fraction=a.fraction,
        workers=4, device=a.device, project=a.project, name=a.name, exist_ok=True, seed=0)


if __name__ == '__main__':
    main()
