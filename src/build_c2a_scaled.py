"""Варіант C: C2A під масштаб SARD.

Шматок довкола випадкової людини збільшується так, щоб вона мала 30–80 px, і зберігається з довшою
стороною 640 (Ultralytics більше не збільшує). Розмиття, шум і JPEG — на весь шматок, тож фон
розмитий так само, як люди.
  python src/build_c2a_scaled.py
Вихід: data/processed/c2a_scaled/{images,labels}/{train,val}, c2a_scaled.yaml, stats.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/processed/c2a"
OUT = ROOT / "data/processed/c2a_scaled"
SIDE = 640
MAX_SCALE = 6.0     # сильніше збільшення дає кашу
MIN_ANCHOR = 8.0    # опорна людина, px


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.5:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 8), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.8:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 95)])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def crops_for(im: dict, anns: list[dict], k: int, lo: float, hi: float, rng: random.Random):
    W, H = im["width"], im["height"]
    big = [a for a in anns if np.sqrt(a["bbox"][2] * a["bbox"][3]) >= MIN_ANCHOR] or anns
    for anchor in rng.sample(big, min(k, len(big))):
        x, y, w, h = anchor["bbox"]
        side = max(np.sqrt(w * h), 1.0)
        win = max(side * SIDE / rng.uniform(lo, hi), SIDE / MAX_SCALE)   # вікно в пікселях оригіналу
        cw, ch = min(win, W), min(win, H)
        cx, cy = x + w / 2, y + h / 2
        x0 = int(np.clip(cx - rng.uniform(0.15, 0.85) * cw, 0, W - cw))
        y0 = int(np.clip(cy - rng.uniform(0.15, 0.85) * ch, 0, H - ch))
        cw, ch = int(round(cw)), int(round(ch))
        s = SIDE / max(cw, ch)
        boxes = []
        for a in anns:
            bx, by, bw, bh = a["bbox"]
            ix0, iy0 = max(bx, x0), max(by, y0)
            ix1, iy1 = min(bx + bw, x0 + cw), min(by + bh, y0 + ch)
            if ix1 <= ix0 or iy1 <= iy0 or (ix1 - ix0) * (iy1 - iy0) < 0.6 * bw * bh:
                continue
            boxes.append(((ix0 - x0) * s, (iy0 - y0) * s, (ix1 - ix0) * s, (iy1 - iy0) * s))
        yield (x0, y0, cw, ch), s, boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image", type=int, default=2)
    ap.add_argument("--lo", type=float, default=30)
    ap.add_argument("--hi", type=float, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    stats = {"per_image": a.per_image, "target_px": [a.lo, a.hi], "seed": a.seed}
    for split in ("train", "val"):
        coco = json.loads((SRC / f"{split}.json").read_text(encoding="utf-8"))
        by_img: dict[int, list] = {}
        for x in coco["annotations"]:
            by_img.setdefault(x["image_id"], []).append(x)
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        sizes, scales, n = [], [], 0
        for im in coco["images"]:
            anns = by_img.get(im["id"], [])
            if not anns:
                continue
            img = cv2.imread(str(SRC / "images" / im["file_name"]))
            for j, ((x0, y0, cw, ch), s, boxes) in enumerate(crops_for(im, anns, a.per_image, a.lo, a.hi, rng)):
                crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (round(cw * s), round(ch * s)),
                                  interpolation=cv2.INTER_LINEAR)
                crop = degrade(crop, rng)
                Hc, Wc = crop.shape[:2]
                stem = f"{Path(im['file_name']).stem}_c{j}"
                cv2.imwrite(str(OUT / "images" / split / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                lines = [f"0 {(bx + bw / 2) / Wc:.6f} {(by + bh / 2) / Hc:.6f} {bw / Wc:.6f} {bh / Hc:.6f}"
                         for bx, by, bw, bh in boxes]
                (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
                sizes += [float(np.sqrt(bw * bh)) for _, _, bw, bh in boxes]
                scales.append(s)
                n += 1
        q = np.percentile(sizes, [10, 50, 90]).round(1).tolist()
        stats[split] = {"crops": n, "people": len(sizes), "side_px_p10_p50_p90": q,
                        "share_30_80": round(float(np.mean([(30 <= v <= 80) for v in sizes])), 3),
                        "scale_p10_p50_p90": np.percentile(scales, [10, 50, 90]).round(2).tolist()}
        print(split, stats[split], flush=True)
    (OUT / "c2a_scaled.yaml").write_text(
        f"names:\n  0: person\npath: {OUT}\ntrain: images/train\nval: images/val\n", encoding="utf-8")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
