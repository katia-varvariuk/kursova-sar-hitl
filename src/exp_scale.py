"""Масштаб чи артефакти вклеювання? Тайли тесту SARD зменшуються і складаються мозаїкою в кадр 640x640,
щоб люди стали розміру C2A. Якщо модель після C2A на зменшених людях знаходить їх краще — причина в масштабі.

  python src/exp_scale.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from exp_sahi import CONF_LOW, IOU_NMS, evaluate

ROOT = Path(__file__).resolve().parents[1]
TEST, IMAGES = ROOT / "data/processed/sard/test.json", ROOT / "data/processed/sard/images"
OUT = ROOT / "data/work/scale"
MODELS = {"COCO": "yolo11n.pt", "після C2A": str(ROOT / "models/yolo11n_c2a.pt"),
          "після АМН на SARD": str(ROOT / "models/yolo11n_sard.pt")}
GRIDS = (1, 2, 3, 4, 5)  # n x n тайлів у кадрі 640 -> масштаб 1/n


def build(n: int, coco: dict) -> tuple[dict, dict[int, Path]]:
    # мозаїка з n*n зменшених тайлів (лише тайли з людьми, порядок фіксований)
    anns: dict[int, list] = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a["bbox"])
    ims = [im for im in sorted(coco["images"], key=lambda x: x["id"]) if im["id"] in anns]
    cell = 640 // n
    d = OUT / f"grid{n}"
    d.mkdir(parents=True, exist_ok=True)
    images, out_anns, paths = [], [], {}
    for k in range(0, len(ims) - n * n + 1, n * n):
        cid = len(images) + 1
        canvas = Image.new("RGB", (640, 640))
        for t, im in enumerate(ims[k:k + n * n]):
            ox, oy = (t % n) * cell, (t // n) * cell
            sx, sy = cell / im["width"], cell / im["height"]
            canvas.paste(Image.open(IMAGES / im["file_name"]).convert("RGB").resize((cell, cell), Image.BILINEAR),
                         (ox, oy))
            for x, y, w, h in anns[im["id"]]:
                out_anns.append({"id": len(out_anns) + 1, "image_id": cid, "category_id": 1,
                                 "bbox": [ox + x * sx, oy + y * sy, w * sx, h * sy],
                                 "area": w * sx * h * sy, "iscrowd": 0})
        p = d / f"{cid:05d}.jpg"
        if not p.exists():
            canvas.save(p, quality=95)
        images.append({"id": cid, "file_name": p.name, "width": 640, "height": 640})
        paths[cid] = p
    return {"images": images, "annotations": out_anns, "categories": [{"id": 1, "name": "person"}]}, paths


def predict(model, paths: dict[int, Path], coco80: bool) -> list[dict]:
    out, ids = [], sorted(paths)
    for k in range(0, len(ids), 32):
        part = ids[k:k + 32]
        kw = {"classes": [0]} if coco80 else {}
        for i, r in zip(part, model.predict([str(paths[i]) for i in part], conf=CONF_LOW, iou=IOU_NMS,
                                            max_det=300, imgsz=640, verbose=False, **kw)):
            for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                out.append({"image_id": i, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    return out


def main() -> None:
    from ultralytics import YOLO
    coco = json.loads(TEST.read_text(encoding="utf-8"))
    models = {k: YOLO(w) for k, w in MODELS.items()}
    rows = []
    for n in GRIDS:
        sub, paths = build(n, coco)
        gt = OUT / f"grid{n}.json"
        gt.write_text(json.dumps(sub))
        side = np.median([np.sqrt(a["bbox"][2] * a["bbox"][3]) for a in sub["annotations"]])
        for name, m in models.items():
            res = evaluate(sub, gt, predict(m, paths, coco80=len(m.names) > 1))
            rows.append({"scale": f"1/{n}", "person_px_median": round(float(side), 1), "model": name,
                         "n_persons": len(sub["annotations"]),
                         **{k: res[k] for k in ("AP50", "recall", "precision")}})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "reports/tables/scale_test.csv"
    df.to_csv(out, index=False)
    print(df.pivot(index=["scale", "person_px_median"], columns="model", values="AP50").round(3))
    print("->", out)


if __name__ == "__main__":
    main()
