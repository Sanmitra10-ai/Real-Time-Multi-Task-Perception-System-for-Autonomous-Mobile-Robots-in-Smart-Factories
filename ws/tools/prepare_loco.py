#!/usr/bin/env python3
"""Turn the LOCO warehouse dataset into YOLO format with two classes: pallet, forklift.

Uses LOCO's own split, so the validation warehouses are never seen in training:
train = subsets 2, 3, 5    val = subsets 1, 4
"""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

CLASSES = ['pallet', 'forklift']
SPLIT = {'train': ['sub2-v1-train', 'sub3-v1-train', 'sub5-v1-train'],
         'val': ['sub1-v1-val', 'sub4-v1-val']}
MAX_SIDE = 960        # smaller copies load much faster; training runs at 640
MIN_TRAIN_PX = 6      # skip training boxes too small to see at 640 (val keeps them all)


def convert(job):
    src, image, anns, split, out = job
    w, h = image['width'], image['height']
    lines, counts = [], Counter()
    for cls, (x, y, bw, bh) in anns:
        x2, y2 = min(x + bw, w), min(y + bh, h)
        x, y = max(x, 0), max(y, 0)
        bw, bh = x2 - x, y2 - y
        if bw <= 0 or bh <= 0:
            continue
        if split == 'train' and min(bw, bh) * 640 / max(w, h) < MIN_TRAIN_PX:
            continue
        lines.append(f'{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}')
        counts[CLASSES[cls]] += 1
    # Orientation tags are ignored so that the picture matches its boxes
    img = cv2.imread(str(src), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        return None
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    name = f"loco_{image['id']}"
    cv2.imwrite(str(out / 'images' / split / f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines))
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', type=Path, default='/ws/data/loco_raw', help='unzipped LOCO images')
    ap.add_argument('--annotations', type=Path, default='/ws/data/loco/rgb')
    ap.add_argument('--out', type=Path, default='/ws/data/loco_yolo')
    a = ap.parse_args()

    files = {p.name: p for p in a.images.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
    print(f'Found {len(files)} image files under {a.images}')
    for split, parts in SPLIT.items():
        (a.out / 'images' / split).mkdir(parents=True, exist_ok=True)
        (a.out / 'labels' / split).mkdir(parents=True, exist_ok=True)
        jobs, missing = [], 0
        for part in parts:
            data = json.loads((a.annotations / f'loco-{part}.json').read_text())
            ids = {c['id']: CLASSES.index(c['name']) for c in data['categories'] if c['name'] in CLASSES}
            anns = defaultdict(list)
            for ann in data['annotations']:
                if ann['category_id'] in ids:
                    anns[ann['image_id']].append((ids[ann['category_id']], ann['bbox']))
            for image in data['images']:
                src = files.get(image['file_name'])
                if src is None:
                    missing += 1
                else:
                    jobs.append((src, image, anns[image['id']], split, a.out))
        if not jobs:
            raise SystemExit(f'No {split} images matched. Is LOCO unzipped inside {a.images}?')
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(convert, jobs))
        total = sum((r for r in results if r), Counter())
        print(f'{split}: {len(jobs) - results.count(None)} images, {dict(total)}, '
              f'{missing} not found, {results.count(None)} unreadable')

    (a.out / 'loco.yaml').write_text(
        f'path: {a.out.resolve()}\ntrain: images/train\nval: images/val\n'
        'names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    print(f"Ready: {a.out / 'loco.yaml'}")


if __name__ == '__main__':
    main()
