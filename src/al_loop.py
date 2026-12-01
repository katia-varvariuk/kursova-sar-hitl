"""Цикл активного навчання (питання 2): відбір (strategies.py), оракул, донавчання YOLO.

  python src/al_loop.py --strategy random uncertainty hybrid --seeds 0 1 2
  python src/al_loop.py --preset balanced --seeds 0
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import yaml
from ultralytics import YOLO

import tracking
from exp_sahi import evaluate
from al_labels import MODES, Labeler
from oracle import Oracle, iou_xywh
from strategies import STRATEGIES, ResourceMonitor, predict, select

ROOT = Path(__file__).resolve().parents[1]
PRESETS = yaml.safe_load((ROOT / "configs/al_presets.yaml").read_text(encoding="utf-8"))["presets"]
PREANN_CONF = 0.25
MATCH_IOU = 0.5
EVAL_CONF_LOW = 0.05  # для AP50; recall/precision — на робочому порозі 0.25 з exp_sahi


def eval_fixed(det: YOLO, coco: dict, gt_path: Path, paths: dict[int, Path], imgsz: int) -> dict:
    # одна оцінка для всіх моделей: фіксований поріг, а не поріг з максимумом F1 на тесті
    preds, ids = [], sorted(paths)
    for k in range(0, len(ids), 32):
        part = ids[k:k + 32]
        for i, r in zip(part, det.predict([str(paths[i]) for i in part], conf=EVAL_CONF_LOW, iou=0.6,
                                          max_det=300, imgsz=imgsz, verbose=False)):
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                preds.append({"image_id": i, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": c})
    m = evaluate(coco, gt_path, preds)
    return {"test_recall_c025": m["recall"], "test_precision_c025": m["precision"],
            "test_AP50_coco": m["AP50"], "test_AP50_95_coco": m["AP50_95"]}


def train_schedule(n_labeled: int, a) -> dict:
    # однакова кількість ітерацій у кожному раунді (а не однакові епохи)
    if not a.iters:
        return {"epochs": a.epochs}
    epochs = max(1, math.ceil(a.iters / math.ceil(n_labeled / a.train_batch)))
    out = {"epochs": epochs}
    if a.close_mosaic_frac >= 0:
        out["close_mosaic"] = round(a.close_mosaic_frac * epochs)
    return out


def load_split(coco_path: Path, images_root: Path) -> tuple[dict, dict[int, Path]]:
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    paths = {im["id"]: images_root / im["file_name"] for im in coco["images"]}
    return coco, paths


def preann_stats(pred: np.ndarray, truth_xywh: np.ndarray) -> dict:
    """Скільки рамок пре-анотатора правильні / зайві і скільки людей він пропустив."""
    p = pred[pred[:, 4] >= PREANN_CONF] if len(pred) else np.zeros((0, 5))
    pw = p[:, :4].copy()
    if len(pw):
        pw[:, 2:] -= pw[:, :2]
    iou = iou_xywh(pw, truth_xywh) if len(pw) and len(truth_xywh) else np.zeros((len(pw), len(truth_xywh)))
    tp = 0
    while iou.size and iou.max() >= MATCH_IOU:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        tp += 1
        iou[i, :] = -1
        iou[:, j] = -1
    return {"n_pred": int(len(pw)), "n_pred_correct": tp,
            "n_pred_spurious": int(len(pw) - tp), "n_missed_by_pred": int(len(truth_xywh) - tp)}


def apply_preset(a, name: str) -> str:
    """Переносить параметри пресету в аргументи; повертає стратегію."""
    p = PRESETS[name]
    for key in ("epochs", "imgsz", "candidates", "hybrid_factor"):
        if key in p:
            setattr(a, key, p[key])
    return p["strategy"]


def _read_jsonl(path: Path) -> list[dict]:
    """Рядки JSONL; обірваний останній рядок (процес зупинили під час запису) пропускається."""
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def resume_state(a, oracle_log: Path, rounds_log: Path, preann_log: Path):
    """Стан перерваного прогону: "done", (розмічені id, раунд для продовження) або None (з нуля).
    Журнали обрізаються до останнього завершеного раунду."""
    rows = _read_jsonl(rounds_log)
    done = [r for r in rows if isinstance(r.get("round"), int)]
    if not done:
        return None
    last = done[-1]["round"]
    if last >= a.rounds:
        return "done"
    n_lab = a.n0 + a.batch_size * (last + 1)     # після відбору в раунді last
    oracle = _read_jsonl(oracle_log)
    if len(oracle) < n_lab:
        return None
    _write_jsonl(oracle_log, oracle[:n_lab])
    _write_jsonl(rounds_log, [r for r in rows if r.get("round") == "init"] + done)
    _write_jsonl(preann_log, [r for r in _read_jsonl(preann_log) if r["round"] <= last + 1])
    return [r["image_id"] for r in oracle[:n_lab]], last + 1


def run(strategy: str, seed: int, a) -> None:
    pool_coco, pool_paths = load_split(a.pool_json, a.pool_images)
    test_coco, test_paths = load_split(a.test_json, a.test_images)
    frames = {im["id"]: im["frame_id"] for im in pool_coco["images"] if im.get("frame_id") is not None}
    truth_by_img: dict[int, np.ndarray] = {}
    for x in pool_coco["annotations"]:
        truth_by_img.setdefault(x["image_id"], []).append(x["bbox"])
    truth_by_img = {k: np.array(v, dtype=float) for k, v in truth_by_img.items()}

    pool_ids = sorted(pool_paths)
    rng = random.Random(seed)
    if a.pool_limit:
        pool_ids = sorted(rng.sample(pool_ids, a.pool_limit))
    labeled = rng.sample(pool_ids, a.n0)          # однаковий стартовий набір для обох стратегій
    unlabeled = [i for i in pool_ids if i not in set(labeled)]
    sel_rng = random.Random(1000 + seed)

    tag = f"{a.tag}_{strategy}_seed{seed}"
    work = ROOT / "data/work/al" / tag
    work.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "logs/al"
    oracle_log = log_dir / f"oracle_{tag}.jsonl"
    rounds_log = log_dir / f"rounds_{tag}.jsonl"
    preann_log = log_dir / f"preann_{tag}.jsonl"
    state = resume_state(a, oracle_log, rounds_log, preann_log) if a.resume else None
    if state == "done":
        print(tag, "уже завершено — пропускаю")
        return
    start = 0
    if state:
        labeled, start = state
        unlabeled = [i for i in pool_ids if i not in set(labeled)]
        oracle = Oracle(pool_coco, [], oracle_log, tag)
        oracle.n_queries = len(labeled)
        print(tag, f"продовжую з раунду {start}, розмічено {len(labeled)}")
    else:
        for f in (oracle_log, rounds_log, preann_log):
            if f.exists():
                f.unlink()
        oracle = Oracle(pool_coco, [], oracle_log, tag)
        for i in labeled:  # стартовий набір теж розмічає оракул (і теж рахується в бюджеті)
            oracle.audit(i, f"{strategy}:init")

    labeler = None
    if a.labels != "oracle":                      # розмітка від симульованих анотаторів
        labeler = Labeler(a.labels, pool_coco, seed, work, pool_paths)
        todo = [i for i in labeled if i not in labeler.labels]
        if todo:
            init_det = YOLO(str(a.init_weights))
            labeler.label(todo, dict(zip(todo, predict(init_det, [pool_paths[i] for i in todo], a.imgsz, 0.05))))
    train_path = (lambda i: labeler.path(i)) if labeler else (lambda i: pool_paths[i])

    (work / "test.txt").write_text("\n".join(str(test_paths[i]) for i in sorted(test_paths)))
    with mlflow.start_run(run_name=tag):
        mlflow.log_params({"strategy": strategy, "seed": seed, "n0": a.n0,
                           "batch_size": a.batch_size, "rounds": a.rounds, "epochs": a.epochs,
                           "init_weights": str(a.init_weights), "pool": str(a.pool_json),
                           "test": str(a.test_json), "pool_size": len(pool_ids),
                           "preset": a.preset, "candidates": a.candidates,
                           "hybrid_factor": a.hybrid_factor, "nbs": a.nbs, "iters": a.iters,
                           "close_mosaic_frac": a.close_mosaic_frac, "frame_gap": a.frame_gap,
                           "labels": a.labels, "git_commit": tracking.git_commit(), "tag": a.tag})
        if a.eval_init and not state:
            init_yaml = work / "data_init.yaml"
            init_yaml.write_text(yaml.safe_dump({"path": str(work), "train": str(work / "test.txt"),
                                                 "val": str(work / "test.txt"), "names": {0: "person"}}))
            m0 = YOLO(str(a.init_weights)).val(data=str(init_yaml), split="val", imgsz=a.imgsz,
                                               batch=a.train_batch, max_det=300, plots=False, workers=a.workers,
                                               verbose=False, project=str(work / "runs"),
                                               name="init_val", exist_ok=True)
            init_metrics = {"init_test_precision": float(m0.box.mp), "init_test_recall": float(m0.box.mr),
                            "init_test_mAP50": float(m0.box.map50), "init_test_mAP50_95": float(m0.box.map)}
            mlflow.log_metrics(init_metrics)
            with open(rounds_log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"round": "init", **init_metrics}) + "\n")
            print(tag, init_metrics)
        for r in range(start, a.rounds + 1):
            t0 = time.time()
            (work / f"train_r{r}.txt").write_text("\n".join(str(train_path(i)) for i in sorted(labeled)))
            data_yaml = work / f"data_r{r}.yaml"
            data_yaml.write_text(yaml.safe_dump({
                "path": str(work), "train": str(work / f"train_r{r}.txt"),
                "val": str(work / "test.txt"), "names": {0: "person"}}))
            model = YOLO(str(a.init_weights))
            sched = train_schedule(len(labeled), a)
            with ResourceMonitor() as train_mon:
                model.train(data=str(data_yaml), **sched, nbs=a.nbs, imgsz=a.imgsz, batch=a.train_batch,
                            workers=a.workers, seed=seed, deterministic=True, val=False, plots=False,
                            verbose=False, project=str(work / "runs"), name=f"r{r}", exist_ok=True)
            det = YOLO(Path(model.trainer.save_dir) / "weights" / "last.pt")
            m = det.val(data=str(data_yaml), split="val", imgsz=a.imgsz, batch=a.train_batch, workers=a.workers,
                        max_det=300, plots=False, verbose=False,
                        project=str(work / "runs"), name=f"r{r}_val", exist_ok=True)
            metrics = {"test_precision": float(m.box.mp), "test_recall": float(m.box.mr),
                       "test_mAP50": float(m.box.map50), "test_mAP50_95": float(m.box.map),
                       "n_labeled": len(labeled), "n_queries": oracle.n_queries,
                       **{f"train_{k}": v for k, v in sched.items()}}
            if a.eval_fixed:
                metrics.update(eval_fixed(det, test_coco, a.test_json, test_paths, a.imgsz))
            rec = {"round": r, **metrics, "train_eval_s": time.time() - t0,
                   **{f"train_{k}": v for k, v in train_mon.stats.items()}}
            if labeler:
                rec.update(labeler.stats(labeled))

            if r < a.rounds and unlabeled:
                sel = select(strategy, det, unlabeled, labeled, pool_paths, a.batch_size, a.imgsz,
                             rng=sel_rng, hybrid_factor=a.hybrid_factor, candidates=a.candidates,
                             frames=frames, frame_gap=a.frame_gap)
                chosen, chosen_set, unc, pred_by_id = sel.chosen, set(sel.chosen), sel.unc, sel.preds
                rec.update({"selected_unc_mean": float(np.mean([unc[i] for i in chosen])),
                            **{k: v for k, v in sel.info.items() if k != "strategy"}})
                for i in chosen:
                    oracle.audit(i, strategy, unc[i])
                    st = preann_stats(pred_by_id[i], truth_by_img.get(i, np.zeros((0, 4))))
                    with open(preann_log, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"round": r + 1, "image_id": i, "uncertainty": unc[i],
                                            "n_true": int(len(truth_by_img.get(i, []))), **st}) + "\n")
                if labeler:
                    labeler.label(chosen, pred_by_id)
                labeled = labeled + chosen
                unlabeled = [i for i in unlabeled if i not in chosen_set]

            with open(rounds_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            mlflow.log_metrics({k: v for k, v in rec.items()
                                if isinstance(v, (int, float)) and k != "round"}, step=r)
            print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})
        for f in log_dir.glob(f"*_{tag}.jsonl"):
            mlflow.log_artifact(str(f), "logs")


def main() -> None:
    c2a = ROOT / "data/processed/c2a"
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", nargs="+", default=["random", "uncertainty"], choices=STRATEGIES)
    ap.add_argument("--preset", choices=list(PRESETS), default=None,
                    help="готовий режим (configs/al_presets.yaml): задає стратегію і параметри навчання")
    ap.add_argument("--candidates", type=int, default=0,
                    help="оцінювати лише випадкову підвибірку пулу такого розміру (0 — увесь)")
    ap.add_argument("--hybrid-factor", type=int, default=3)
    ap.add_argument("--resume", action="store_true",
                    help="продовжити перерваний прогін з останнього завершеного раунду")
    ap.add_argument("--workers", type=int, default=2,
                    help="процеси завантаження даних; 0 — без них (якщо Windows бракує файлу підкачки)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pool-json", type=Path, default=c2a / "train.json")
    ap.add_argument("--pool-images", type=Path, default=c2a / "images")
    ap.add_argument("--test-json", type=Path, default=c2a / "val.json")
    ap.add_argument("--test-images", type=Path, default=c2a / "images")
    ap.add_argument("--init-weights", type=Path, default=Path("yolo11n.pt"))
    ap.add_argument("--n0", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=50, help="зображень на раунд (бюджет запитів)")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--train-batch", type=int, default=8)
    ap.add_argument("--nbs", type=int, default=64,
                    help="номінальний батч Ultralytics; 8 при --train-batch 8 — крок оптимізатора на кожному батчі")
    ap.add_argument("--iters", type=int, default=0,
                    help="однакова кількість ітерацій (батчів) на раунд замість --epochs; 0 — як раніше")
    ap.add_argument("--close-mosaic-frac", type=float, default=0.1,
                    help="частка останніх епох без мозаїки (лише з --iters); <0 — за замовчуванням Ultralytics")
    ap.add_argument("--frame-gap", type=int, default=0,
                    help="у раунд не брати кадри відео ближче ніж на стільки frame_id один до одного")
    ap.add_argument("--eval-fixed", action="store_true",
                    help="додатково recall/precision за conf 0.25 і AP50 (COCOeval) на тесті")
    ap.add_argument("--pool-limit", type=int, default=0)
    ap.add_argument("--eval-init", action="store_true",
                    help="оцінити стартові ваги на тесті до будь-якого донавчання")
    ap.add_argument("--labels", choices=MODES, default="oracle",
                    help="хто розмічає: оракул або симульовані анотатори (src/al_labels.py)")
    ap.add_argument("--tag", default="c2a")
    ap.add_argument("--experiment", default="al_loop")
    a = ap.parse_args()
    if a.preset:
        a.strategy = [apply_preset(a, a.preset)]
    tracking.setup(a.experiment)
    for seed in a.seeds:
        for s in a.strategy:
            run(s, seed, a)


if __name__ == "__main__":
    main()
