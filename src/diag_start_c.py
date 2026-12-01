"""Діагностика старту C без донавчання: скільки і яких рамок він ставить на валідації SARD.

  python src/diag_start_c.py
Вихід: reports/tables/start_c_diag.csv, reports/figures/start_c_diag.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SARD = ROOT / "data/processed/sard"
MODELS = {"A – COCO": ("yolo11n.pt", [0]), "C – C2A під масштаб": ("models/yolo11n_c2a_scaled.pt", None)}


def iou(a, b) -> float:
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def main() -> None:
    d = json.loads((SARD / "val.json").read_text(encoding="utf-8"))
    gt: dict[int, list] = {}
    for a in d["annotations"]:
        gt.setdefault(a["image_id"], []).append(a["bbox"])
    rows, keep = [], {}
    for name, (w, cls) in MODELS.items():
        m = YOLO(str(ROOT / w))
        pos, neg, sides, best = [], [], [], []
        for im in d["images"]:
            r = m.predict(str(SARD / "images" / im["file_name"]), conf=0.25, imgsz=640, device="cpu", classes=cls, verbose=False)[0]
            bx = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in r.boxes.xyxy.tolist()]
            keep[(name, im["id"])] = bx
            (pos if im["id"] in gt else neg).append(len(bx))
            sides += [np.sqrt(b[2] * b[3]) for b in bx]
            best += [max([iou(g, b) for b in bx], default=0) for g in gt.get(im["id"], [])]
        best = np.array(best)
        rows.append({"model": name, "boxes_per_tile_people": round(np.mean(pos), 2), "boxes_per_tile_empty": round(np.mean(neg), 2),
                     "pred_side_px_median": round(float(np.median(sides)), 1) if sides else None,
                     "gt_hit_iou05": round(float(np.mean(best >= 0.5)), 3), "gt_hit_iou01": round(float(np.mean(best >= 0.1)), 3)})
        print(rows[-1], flush=True)
    gs = [np.sqrt(b[2] * b[3]) for v in gt.values() for b in v]
    rows.append({"model": "розмітка SARD", "pred_side_px_median": round(float(np.median(gs)), 1)})
    pd.DataFrame(rows).to_csv(ROOT / "reports/tables/start_c_diag.csv", index=False)

    # два тайли з людьми і два порожні; зелене – розмітка, червоне – C
    rng = np.random.default_rng(0)
    ids_p = [i for i in d["images"] if i["id"] in gt]
    ids_n = [i for i in d["images"] if i["id"] not in gt]
    pick = [ids_p[k] for k in rng.choice(len(ids_p), 2, replace=False)] + [ids_n[k] for k in rng.choice(len(ids_n), 2, replace=False)]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for a, im in zip(ax, pick):
        a.imshow(Image.open(SARD / "images" / im["file_name"]))
        for x, y, w, h in gt.get(im["id"], []):
            a.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="#1a9850", lw=2))
        for x, y, w, h in keep[("C – C2A під масштаб", im["id"])]:
            a.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="#d73027", lw=1.5))
        a.set_title("з людьми" if im["id"] in gt else "без людей", fontsize=12)
        a.axis("off")
    fig.suptitle("Старт C без донавчання на валідації SARD: зелене – розмітка, червоне – передбачення C (conf 0,25)", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/start_c_diag.png", dpi=130)


if __name__ == "__main__":
    main()
