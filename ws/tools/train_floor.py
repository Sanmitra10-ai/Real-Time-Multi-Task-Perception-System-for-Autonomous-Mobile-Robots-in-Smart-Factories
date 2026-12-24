#!/usr/bin/env python3
"""Train the floor segmentation model, then measure it on the real factory layout."""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def evaluate(model, data, split, device):
    """Pixel scores against Gazebo's exact floor masks."""
    ious, inter, pred_px, true_px = [], 0, 0, 0
    for path in sorted((data / 'images' / split).glob('*.jpg')):
        truth = cv2.imread(str(data / 'masks' / split / f'{path.stem}.png'), cv2.IMREAD_GRAYSCALE) > 0
        r = model.predict(str(path), conf=0.4, retina_masks=True, device=device, verbose=False)[0]
        pred = np.zeros_like(truth) if r.masks is None else r.masks.data.cpu().numpy().any(axis=0)
        both = (pred & truth).sum()
        ious.append(both / max((pred | truth).sum(), 1))
        inter, pred_px, true_px = inter + both, pred_px + pred.sum(), true_px + truth.sum()
    print(f'{split:>5}: mean IoU {np.mean(ious):.3f}, worst image {np.min(ious):.3f}, '
          f'{100 * inter / max(pred_px, 1):.1f}% of predicted floor really is floor, '
          f'{100 * inter / true_px:.1f}% of the floor was found')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default='/ws/data/floor')
    ap.add_argument('--weights-dir', type=Path, default='/ws/weights')
    ap.add_argument('--project', type=Path, default='/ws/runs')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='0')
    a = ap.parse_args()

    YOLO(str(a.weights_dir / 'yolo11n-seg.pt')).train(
        data=str(a.data / 'floor.yaml'), epochs=a.epochs, patience=10, batch=a.batch, imgsz=640,
        workers=4, device=a.device, project=str(a.project), name='floor', exist_ok=True, seed=0,
        mosaic=0.5, close_mosaic=5,
        # The automatic learning rate ruins the pretrained masks on a dataset this small,
        # so keep the backbone fixed and train the rest gently
        optimizer='AdamW', lr0=2e-4, warmup_bias_lr=0.0, freeze=10)
    out = a.weights_dir / 'floor_yolo11n-seg.pt'
    shutil.copy(a.project / 'floor' / 'weights' / 'best.pt', out)
    model = YOLO(str(out))
    print('\nval = shuffled layout never used in training, test = the actual factory')
    for split in ('val', 'test'):
        evaluate(model, a.data, split, a.device)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
