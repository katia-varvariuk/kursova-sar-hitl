"""Зовнішній пре-анотатор: готові детектори, яких ми не донавчали (третій незалежний сигнал маршрутизації).

  python src/external_detector.py --select           # порівняти кандидатів на підвибірці пулу SARD
  python src/external_detector.py --model yolo11x_coco --split test
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SARD = ROOT / "data/processed/sard"
CACHE = ROOT / "data/work/external"
CONF_LOW = 0.05
# назва -> (ваги, текстовий клас для open-vocabulary або None для COCO class 0)
MODELS = {
    "yolo11x_coco": ("yolo11x.pt", None),
    "yoloworld_l": ("yolov8l-worldv2.pt", "person"),
}


def load_model(name: str):
    from ultralytics import YOLO, YOLOWorld
    weights, text = MODELS[name]
    if text is None:
        return YOLO(weights), {"classes": [0]}
    m = YOLOWorld(weights)
    m.set_classes([text])
    return m, {}


_loaded: dict = {}


def detect(name: str, paths: list[Path], conf: float = CONF_LOW) -> list[np.ndarray]:
    # для оркестратора: модель вантажиться один раз
    if name not in _loaded:
        _loaded[name] = load_model(name)
    model, kw = _loaded[name]
    out = []
    for p in paths:
        r = model.predict(str(p), conf=conf, iou=0.6, max_det=300, imgsz=640, verbose=False, **kw)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        c = r.boxes.conf.cpu().numpy()[:, None]
        out.append(np.hstack([xyxy, c]) if len(c) else np.zeros((0, 5)))
    return out


def predict(name: str, coco: dict, img_dir: Path) -> tuple[dict[int, list], float]:
    model, kw = load_model(name)
    out, t0 = {}, time.perf_counter()
    for im in coco["images"]:
        r = model.predict(str(img_dir / im["file_name"]), conf=CONF_LOW, iou=0.6, max_det=300,
                          imgsz=640, verbose=False, **kw)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        c = r.boxes.conf.cpu().numpy()[:, None]
        out[im["id"]] = (np.hstack([xyxy, c]) if len(c) else np.zeros((0, 5))).tolist()
    return out, (time.perf_counter() - t0) / max(len(coco["images"]), 1)


def cached(name: str, split: str) -> dict[int, np.ndarray]:
    path = CACHE / f"{name}_sard_{split}.json"
    if not path.exists():
        coco = json.loads((SARD / f"{split}.json").read_text(encoding="utf-8"))
        preds, sec = predict(name, coco, SARD / "images")
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": name, "sec_per_image": sec,
                                    "preds": {str(k): v for k, v in preds.items()}}))
    raw = json.loads(path.read_text())["preds"]
    return {int(k): np.array(v, dtype=float).reshape(-1, 5) for k, v in raw.items()}


def select(n: int, seed: int) -> None:
    # вибір моделі на пулі, щоб не торкатися тесту
    from exp_sahi import evaluate
    pool = json.loads((SARD / "pool.json").read_text(encoding="utf-8"))
    ids = sorted(im["id"] for im in pool["images"])
    random.Random(seed).shuffle(ids)
    keep = set(ids[:n])
    sub = {**pool, "images": [im for im in pool["images"] if im["id"] in keep],
           "annotations": [a for a in pool["annotations"] if a["image_id"] in keep]}
    CACHE.mkdir(parents=True, exist_ok=True)
    gt_path = CACHE / f"select_pool_{n}_seed{seed}.json"
    gt_path.write_text(json.dumps(sub))
    rows = []
    for name in MODELS:
        preds, sec = predict(name, sub, SARD / "images")
        dets = [{"image_id": i, "category_id": 1, "score": float(p[4]),
                 "bbox": [float(p[0]), float(p[1]), float(p[2] - p[0]), float(p[3] - p[1])]}
                for i, ps in preds.items() for p in ps]
        m = evaluate(sub, gt_path, dets)
        rows.append({"model": name, **{k: m[k] for k in ("AP50", "recall", "precision")},
                     "sec_per_image": sec})
        print(rows[-1])
    out = ROOT / "reports/tables/external_selection.csv"
    import pandas as pd
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    if a.select:
        select(a.n, a.seed)
    else:
        p = cached(a.model, a.split)
        print(a.model, a.split, len(p), "зображень")


if __name__ == "__main__":
    main()
