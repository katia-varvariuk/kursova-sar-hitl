"""Експеримент: кілька анотаторів — узгодженість і обробка розбіжностей.

Три симульовані анотатори (careful / average / sloppy, див. annotators.py) незалежно розмічають
тестову вибірку. Рахуємо узгодженість (F1, IoU, α Кріппендорфа, κ Фляйса/Коена для пози) і
порівнюємо способи отримати фінальну розмітку: один анотатор, об'єднання, більшість,
Давід–Скін, а також передачу спірних рамок експерту з різною шириною «спірної» смуги.

  python src/exp_multi_annotator.py --dataset sard c2a --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from agreement import agreement_report, cluster_all
from annotators import default_panel, simulate_panel
from consensus import evaluate_final, resolve, single_annotator_final

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"sard": ROOT / "data/processed/sard/test.json",
          "c2a": ROOT / "data/processed/c2a/val.json"}
# (назва, метод, смуга для експерта)
CONFIGS = [("union", "union", None), ("majority", "majority", None),
           ("dawid_skene", "dawid_skene", None),
           ("majority+expert", "majority", (0.01, 0.99)),       # усі неодностайні -> експерт
           *[(f"ds+expert[{lo:.2f},{1 - lo:.2f}]", "dawid_skene", (lo, 1 - lo))
             for lo in (0.4, 0.3, 0.2, 0.1, 0.05)]]


def run_one(dataset: str, seed: int) -> dict:
    truth = json.loads(SPLITS[dataset].read_text(encoding="utf-8"))
    panel = default_panel()
    ann = simulate_panel(truth, panel, seed)
    names = list(ann)
    cocos = [ann[n] for n in names]
    clusters = cluster_all(cocos)
    rep = agreement_report(names, cocos, clusters)
    n_img = len(truth["images"])
    rows = []
    for n in names:
        rows.append({"config": f"single:{n}", "n_expert": 0,
                     **evaluate_final(single_annotator_final(ann[n]), truth)})
    models = {}
    for name, method, band in CONFIGS:
        r = resolve(clusters, len(names), method, band, truth)
        if r["model"] is not None:
            models[name] = r["model"]
        rows.append({"config": name, "n_expert": r["n_expert"], **evaluate_final(r["final"], truth)})
    for row in rows:
        row["expert_per_100_boxes"] = 100 * row["n_expert"] / len(truth["annotations"])
        row["expert_share_clusters"] = row["n_expert"] / max(len(clusters), 1)
    return {"dataset": dataset, "seed": seed, "n_images": n_img,
            "n_true_boxes": len(truth["annotations"]),
            "panel": [asdict(p) for p in panel], "agreement": rep,
            "ds_reliability": {n: a for n, a in zip(names, models.get("dawid_skene", {}).get("acc", []))},
            "results": rows}


def summarize(runs: list[dict]) -> list[dict]:
    out = []
    keys = ["precision", "recall", "f1", "mean_iou", "pose_acc", "expert_per_100_boxes",
            "expert_share_clusters"]
    by: dict[tuple, list[dict]] = {}
    for r in runs:
        for row in r["results"]:
            by.setdefault((r["dataset"], row["config"]), []).append(row)
    for (ds, cfg), rows in by.items():
        rec = {"dataset": ds, "config": cfg, "n_seeds": len(rows)}
        for k in keys:
            v = np.array([x[k] for x in rows], dtype=float)
            rec[k] = float(np.nanmean(v)) if not np.isnan(v).all() else float("nan")
            rec[f"{k}_std"] = float(np.nanstd(v)) if not np.isnan(v).all() else float("nan")
        out.append(rec)
    return out


def agreement_summary(runs: list[dict]) -> list[dict]:
    keys = ["mean_pairwise_f1", "mean_pairwise_iou", "alpha_box_presence",
            "share_clusters_unanimous", "alpha_pose", "fleiss_kappa_pose"]
    out = []
    for ds in sorted({r["dataset"] for r in runs}):
        rs = [r["agreement"] for r in runs if r["dataset"] == ds]
        rec = {"dataset": ds, "n_seeds": len(rs)}
        for k in keys:
            v = [x[k] for x in rs if k in x]
            rec[k] = float(np.mean(v)) if v else float("nan")
            rec[f"{k}_std"] = float(np.std(v)) if v else float("nan")
        for name in rs[0]["pairwise"]:
            rec[f"f1[{name}]"] = float(np.mean([x["pairwise"][name]["f1"] for x in rs]))
        for name in rs[0].get("cohen_kappa_pose", {}):
            rec[f"kappa_pose[{name}]"] = float(np.mean([x["cohen_kappa_pose"][name] for x in rs]))
        rel = [r["ds_reliability"] for r in runs if r["dataset"] == ds]
        for name in rel[0]:
            rec[f"ds_acc[{name}]"] = float(np.mean([x[name] for x in rel]))
        out.append(rec)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def plot(summary: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dss = sorted({r["dataset"] for r in summary})
    fig, axes = plt.subplots(1, len(dss), figsize=(6 * len(dss), 4.5), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        rows = [r for r in summary if r["dataset"] == ds]
        for r in rows:
            single = r["config"].startswith("single:")
            ax.errorbar(r["expert_per_100_boxes"], r["f1"], yerr=r["f1_std"],
                        fmt="s" if single else "o", color="0.5" if single else "C0", ms=5)
            cfg = r["config"]
            if cfg.startswith("ds+expert["):   # підписуємо лише нижню межу смуги, щоб не злипалось
                if cfg.split("[")[1].split(",")[0] not in ("0.40", "0.10", "0.05"):
                    continue
                label, off = "DS " + cfg.split("[")[1].rstrip("]").replace(",", "–"), (2, -11)
            else:
                label, off = cfg.replace("single:", ""), (4, 3)
            ax.annotate(label, (r["expert_per_100_boxes"], r["f1"]), fontsize=7, xytext=off,
                        textcoords="offset points")
        ds_rows = sorted([r for r in rows if r["config"].startswith("ds+expert")
                          or r["config"] == "dawid_skene"], key=lambda r: r["expert_per_100_boxes"])
        ax.plot([r["expert_per_100_boxes"] for r in ds_rows], [r["f1"] for r in ds_rows], "C0-", lw=1)
        ax.set_xlabel("рамок до експерта на 100 справжніх рамок")
        ax.set_ylabel("F1 фінальної розмітки")
        ax.set_title(ds.upper())
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["sard", "c2a"], choices=list(SPLITS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--mlflow", action="store_true", help="журналювати в MLflow")
    a = ap.parse_args()
    out = ROOT / "logs/multi_annotator"
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for ds in a.dataset:
        for s in a.seeds:
            r = run_one(ds, s)
            (out / f"{a.tag}_{ds}_seed{s}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
            runs.append(r)
            ag = r["agreement"]
            print(f"{ds} seed{s}: F1={ag['mean_pairwise_f1']:.3f} alpha_box={ag['alpha_box_presence']:.3f}"
                  + (f" kappa_pose={ag['fleiss_kappa_pose']:.3f}" if "fleiss_kappa_pose" in ag else ""))
            if a.mlflow:
                import mlflow
                import tracking
                tracking.setup("multi_annotator")
                with mlflow.start_run(run_name=f"{a.tag}_{ds}_seed{s}"):
                    mlflow.log_params({"dataset": ds, "seed": s, "git_commit": tracking.git_commit()})
                    mlflow.log_metrics({k: v for k, v in ag.items() if isinstance(v, float)})
                    for row in r["results"]:
                        key = row["config"].replace(":", "_").replace("+", "_").replace("[", "_") \
                            .replace("]", "").replace(",", "_")
                        mlflow.log_metrics({f"{key}.f1": row["f1"], f"{key}.n_expert": row["n_expert"]})
    summary = summarize(runs)
    write_csv(out / f"{a.tag}_summary.csv", summary)
    write_csv(out / f"{a.tag}_agreement.csv", agreement_summary(runs))
    plot(summary, out / f"{a.tag}_expert_tradeoff.png")
    for r in summary:
        print(f"{r['dataset']:5s} {r['config']:28s} P={r['precision']:.3f} R={r['recall']:.3f} "
              f"F1={r['f1']:.3f}+-{r['f1_std']:.3f} IoU={r['mean_iou']:.3f} pose={r['pose_acc']:.3f} "
              f"expert/100box={r['expert_per_100_boxes']:.1f}")


if __name__ == "__main__":
    main()
