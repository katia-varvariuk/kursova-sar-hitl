"""Кластерний бутстреп-ДІ на тесті SARD: тайли одного кадру й сусідні кадри залежні,
тож перевибираємо не тайли, а кадри або блоки кадрів (scene, 50 кадрів).

Без GPU: бере кешовані передбачення baselines.py і пер-тайлові числа explain.py --compare.
  python src/cluster_ci.py
Вихід: reports/tables/ci_clustered.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import LADDER, TEST, per_image_counts

ROOT = Path(__file__).resolve().parents[1]
UNITS = {"тайл": "id", "кадр": "frame_id", "блок": "scene"}


def cluster_boot(c: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0) -> np.ndarray:
    """Суми стовпців c за n перевибірками кластерів (з поверненням). Вихід: (n, k)."""
    _, inv = np.unique(groups, return_inverse=True)
    sums = np.zeros((inv.max() + 1, c.shape[1]))
    np.add.at(sums, inv, c)
    idx = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    return sums[idx].sum(1)


def ci(b: np.ndarray) -> str:
    lo, hi = np.percentile(b, [2.5, 97.5])
    return f"[{lo:.3f}; {hi:.3f}]"


def main() -> None:
    coco = json.loads(TEST.read_text(encoding="utf-8"))
    meta = pd.DataFrame(coco["images"]).set_index("id")[["frame_id", "scene"]]
    meta["id"] = meta.index
    rows, boots = [], {}
    # драбина базових рішень: recall і precision = відношення сум
    for step, name, _ in LADDER:
        f = ROOT / f"logs/baselines/preds_step{step.replace(chr(39), 'p')}.json"
        preds = json.loads(f.read_text(encoding="utf-8"))["preds"] if f.exists() else []
        if not preds:
            continue
        c = per_image_counts(coco, preds)            # [tp, n_gt, n_pred] у порядку coco["images"]
        g = meta.loc[[im["id"] for im in coco["images"]]]
        for metric, num, den in (("recall", 0, 1), ("precision", 0, 2)):
            r = {"source": "baselines", "model": name, "metric": metric,
                 "value": round(c[:, num].sum() / max(c[:, den].sum(), 1), 4)}
            for u, col in UNITS.items():
                b = cluster_boot(c, g[col].to_numpy())
                r[f"ci95_{u}"] = ci(b[:, num] / np.maximum(b[:, den], 1))
                boots[(step, metric, u)] = b[:, num] / np.maximum(b[:, den], 1)
            rows.append(r)
    # парні різниці: ті самі перевибрані кластери для обох моделей (однаковий seed)
    names = {s: n for s, n, _ in LADDER}
    for a_, b_ in (("1", "2"), ("3", "1")):
        if ("1", "recall", "блок") not in boots:
            break
        for metric in ("recall", "precision"):
            r = {"source": "різниця", "model": f"{names[a_]} − {names[b_]}", "metric": metric,
                 "value": round(float(np.median(boots[(a_, metric, "тайл")] - boots[(b_, metric, "тайл")])), 4)}
            for u in UNITS:
                d = boots[(a_, metric, u)] - boots[(b_, metric, u)]
                r[f"ci95_{u}"] = ci(d)
            rows.append(r)
    # теплові карти: середнє за тайлами з людьми
    f = ROOT / "reports/tables/explain_compare_per_image.csv"
    if f.exists():
        df = pd.read_csv(f).join(meta, on="image_id", rsuffix="_m")
        for model, g in df.groupby("model", sort=False):
            for metric in ("heat_in_boxes", "peak_in_box"):
                v = g[metric].astype(float).to_numpy()
                c = np.stack([v, np.ones_like(v)], 1)
                r = {"source": "explain", "model": model, "metric": metric, "value": round(v.mean(), 4)}
                for u, col in UNITS.items():
                    b = cluster_boot(c, g[col].to_numpy())
                    r[f"ci95_{u}"] = ci(b[:, 0] / b[:, 1])
                rows.append(r)
    out = pd.DataFrame(rows)
    n = {u: meta[col].nunique() for u, col in UNITS.items()}
    print("кластерів у тесті:", n)
    out.to_csv(ROOT / "reports/tables/ci_clustered.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
