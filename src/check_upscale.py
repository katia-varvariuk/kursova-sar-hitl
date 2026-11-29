"""Чи Ultralytics справді збільшує малі знімки C2A до 640 (і тому медіана людини 12 -> 16 px на вході моделі).

  python src/check_upscale.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C2A = ROOT / "data/processed/c2a"
IMGSZ = 640


def main() -> None:
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import check_det_dataset
    from PIL import Image

    coco = json.loads((C2A / "train.json").read_text(encoding="utf-8"))
    long = np.array([max(im["width"], im["height"]) for im in coco["images"]])
    print(f"1) знімків train: {len(long)}; довша сторона < 640: {(long < IMGSZ).sum()} ({(long < IMGSZ).mean():.1%}), "
          f"= 640: {(long == IMGSZ).sum()}, > 640: {(long > IMGSZ).sum()}; медіана {np.median(long):.0f} px")

    # 2) формула вручну: сторона * 640 / довша сторона знімка
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    ims = sorted(coco["images"], key=lambda im: max(im["width"], im["height"]))
    picks = [ims[10], ims[len(ims) // 4], ims[3 * len(ims) // 4], ims[-10]]
    rows = []
    for im in picks:
        a = by_img[im["id"]][0]
        side = float(np.sqrt(a["bbox"][2] * a["bbox"][3]))
        L = max(im["width"], im["height"])
        rows.append({"file": Path(im["file_name"]).name, "W": im["width"], "H": im["height"],
                     "side_px": round(side, 2), "x640/L": round(IMGSZ / L, 3),
                     "side_at_input": round(side * IMGSZ / L, 2)})
    print("2) вручну:\n" + pd.DataFrame(rows).to_string(index=False))

    # 3a) навчання: так знімок вантажить датасет Ultralytics (до мозаїки й аугментацій)
    cfg = get_cfg(overrides={"imgsz": IMGSZ, "batch": 1, "workers": 0, "cache": False})
    data = check_det_dataset(str(C2A / "c2a.yaml"))
    out = []
    for aug in (False, True):
        ds = build_yolo_dataset(cfg, str(C2A / "images/train"), 1, data, mode="train" if aug else "val",
                                rect=False, stride=32)
        idx = {Path(f).name: k for k, f in enumerate(ds.im_files)}
        for r in rows:
            k = idx[r["file"]]
            _, hw0, hw = ds.load_image(k)
            out.append({"mode": "train(augment)" if aug else "val", "file": r["file"],
                        "orig_hw": hw0, "loaded_hw": hw, "scale": round(hw[0] / hw0[0], 3)})
    print("3a) датасет Ultralytics, load_image:\n" + pd.DataFrame(out).to_string(index=False))

    # 3b) передбачення: LetterBox, як у predictor (scaleup=True за замовчуванням)
    lb = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=False, stride=32)
    for r in rows:
        img = np.asarray(Image.open(C2A / "images/train" / r["file"]).convert("RGB"))
        res = lb(image=img)
        print(f"3b) predict {r['file']}: {img.shape[:2]} -> {res.shape[:2]}")


if __name__ == "__main__":
    main()
