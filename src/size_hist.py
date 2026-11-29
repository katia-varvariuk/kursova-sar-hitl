"""Розмір людей у C2A і SARD: сторона рамки sqrt(w*h) у пікселях знімка і на вході моделі (imgsz 640).

  python src/size_hist.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exp_sahi import SIZE_BINS

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"C2A": ("c2a", ("train", "val")), "SARD": ("sard", ("pool", "test"))}
IMGSZ = 640


def sides(ds: str, splits: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    raw, model = [], []
    for s in splits:
        coco = json.loads((ROOT / "data/processed" / ds / f"{s}.json").read_text(encoding="utf-8"))
        scale = {im["id"]: IMGSZ / max(im["width"], im["height"]) for im in coco["images"]}
        for a in coco["annotations"]:
            v = float(np.sqrt(a["bbox"][2] * a["bbox"][3]))
            raw.append(v)
            model.append(v * scale[a["image_id"]])  # Ultralytics масштабує довшу сторону до imgsz
    return np.array(raw), np.array(model)


def c2a_spike() -> None:
    # пік ~22 px у C2A: чи задано розмір людей при вклеюванні (а не геометрією сцени)
    rows = []
    for s in ("train", "val"):
        coco = json.loads((ROOT / "data/processed/c2a" / f"{s}.json").read_text(encoding="utf-8"))
        long = {im["id"]: max(im["width"], im["height"]) for im in coco["images"]}
        rows += [(a["bbox"][2], a["bbox"][3], long[a["image_id"]], a["image_id"]) for a in coco["annotations"]]
    w, h, L, iid = (np.array(c, float) for c in zip(*rows))
    side, area = np.sqrt(w * h), w * h
    spike = (side >= 21) & (side < 24)
    imgs_with = len(set(iid[spike]))
    res = {"share_in_spike": spike.mean(), "spike_area_p5": np.percentile(area[spike], 5),
           "spike_area_median": np.median(area[spike]), "spike_area_p95": np.percentile(area[spike], 95),
           "images_with_spike_share": imgs_with / len(set(iid)),
           "corr_side_vs_image_size": np.corrcoef(side, L)[0, 1]}
    for lo, hi in ((0, 300), (300, 500), (500, 800), (800, 4000)):
        m = (L >= lo) & (L < hi)
        res[f"spike_share_img_{lo}_{hi}"] = spike[m].mean()
        res[f"median_side_img_{lo}_{hi}"] = np.median(side[m])
    pd.Series(res).to_csv(ROOT / "reports/tables/c2a_size_spike.csv", header=["value"])
    print(pd.Series(res).round(3).to_string())


def main() -> None:
    c2a_spike()
    data = {k: sides(*v) for k, v in SOURCES.items()}
    rows = []
    for name, (raw, model) in data.items():
        for kind, v in (("знімок", raw), ("вхід моделі 640", model)):
            r = {"dataset": name, "pixels": kind, "n": len(v), "p10": np.percentile(v, 10),
                 "median": np.median(v), "p90": np.percentile(v, 90)}
            for b, lo, hi in SIZE_BINS:
                r[f"share_{b}"] = float(((v >= lo) & (v < hi)).mean())
            rows.append(r)
    df = pd.DataFrame(rows)
    out = ROOT / "reports/tables/person_size.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    bins = np.logspace(np.log10(2), np.log10(400), 50)
    colors = {"C2A": "#eb6834", "SARD": "#2a78d6"}
    for ax, k, title in ((axes[0], 0, "у пікселях знімка"), (axes[1], 1, "на вході моделі (640)")):
        for name, v in data.items():
            ax.hist(v[k], bins=bins, weights=np.full(len(v[k]), 100 / len(v[k])), alpha=0.6,
                    color=colors[name], label=f"{name} (медіана {np.median(v[k]):.0f} px)")
        for _, lo, _ in SIZE_BINS[1:]:
            ax.axvline(lo, color="#888", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("сторона рамки людини, px (лог. шкала)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("% людей")
    fig.suptitle("Розмір людей: C2A проти SARD (пунктир — межі 16 і 32 px з exp_sahi)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(ROOT / "reports/figures" / f"person_size.{ext}", dpi=150)
    print("->", out)


if __name__ == "__main__":
    main()
