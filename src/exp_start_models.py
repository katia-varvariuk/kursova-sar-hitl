"""Стартові моделі без донавчання на валідаційній частині SARD (recall@0.25, AP50).

  python src/exp_start_models.py               # A, B і C, якщо C вже навчено
Результат: reports/tables/start_models_val.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from al_loop import eval_fixed, load_split

ROOT = Path(__file__).resolve().parents[1]
SARD = ROOT / "data/processed/sard"
VARIANTS = {
    "A_coco": ROOT / "yolo11n.pt",
    "B_c2a": ROOT / "models/yolo11n_c2a.pt",
    "C_c2a_scaled": ROOT / "models/yolo11n_c2a_scaled.pt",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    coco, paths = load_split(SARD / f"{a.split}.json", SARD / "images")
    rows = []
    for name, w in VARIANTS.items():
        if not w.exists():
            print(name, "ще немає ваг — пропускаю")
            continue
        m = eval_fixed(YOLO(str(w)), coco, SARD / f"{a.split}.json", paths, 640)
        rows.append({"variant": name, "weights": w.name, **{k.replace("test_", ""): round(v, 4) for k, v in m.items()}})
        print(rows[-1], flush=True)
    out = ROOT / f"reports/tables/start_models_{a.split}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
