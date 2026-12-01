"""Розмітка для циклу АМН від симульованих анотаторів (замість ідеального оракула).

Режими:
  oracle    — справжні мітки (як раніше);
  single    — один анотатор (average), без перевірки;
  majority  — 3 анотатори, рамка є, якщо її поставили ≥ 2;
  ds_expert — 3 анотатори, Давід–Скін + експерт. До експерта йдуть: спірні рамки (p у смузі),
              неодностайні прийняті рамки, яких не бачить модель, відкинуті рамки, які модель бачить,
              і впевнені рамки моделі, яких не поставив ніхто
              (маршрутизація через модель поточного раунду).
Розмітка зображення фіксується в момент запиту і далі не змінюється (зберігається в work/labels.json).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from agreement import Cluster, boxes_by_image, cluster_image, greedy_match
from annotators import default_panel, simulate_panel
from consensus import dawid_skene_binary
from oracle import iou_xywh

MODES = ("oracle", "single", "majority", "ds_expert")
BAND = (0.1, 0.9)        # спірна смуга p(об'єкт існує)
MODEL_SEEN = 0.25        # модель «бачить» рамку
MODEL_SURE = 0.5         # впевнена рамка моделі, якої немає в розмітці -> експерт
EMPTY = np.zeros((0, 4))


def _xywh(pred: np.ndarray | None, conf: float) -> np.ndarray:
    if pred is None or not len(pred):
        return EMPTY
    p = pred[pred[:, 4] >= conf][:, :4].astype(float).copy()
    p[:, 2:] -= p[:, :2]
    return p


def _hit(box: np.ndarray, others: np.ndarray, thr: float = 0.5) -> int:
    if not len(others):
        return -1
    iou = iou_xywh(box[None], others)[0]
    j = int(iou.argmax())
    return j if iou[j] >= thr else -1


class Labeler:
    def __init__(self, mode: str, pool: dict, seed: int, work: Path, image_paths: dict[int, Path]):
        self.mode, self.work, self.src = mode, Path(work), image_paths
        self.truth = boxes_by_image(pool)
        self.size = {im["id"]: (im["width"], im["height"]) for im in pool["images"]}
        self.per: list[dict] = []
        if mode != "oracle":
            panel = simulate_panel(pool, default_panel(), seed)
            names = ["average"] if mode == "single" else list(panel)
            self.per = [boxes_by_image(panel[n]) for n in names]
        self.file = self.work / "labels.json"
        st = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else {}
        self.labels = {int(k): np.array(v, float).reshape(-1, 4) for k, v in st.get("labels", {}).items()}
        self.clusters: list[Cluster] = []          # усі кластери розмічених знімків (для Давіда–Скіна)
        if mode == "ds_expert":
            for i in self.labels:
                self.clusters.extend(cluster_image(i, [p.get(i, (EMPTY, [])) for p in self.per]))
        self.cost = st.get("cost", {"annotator_boxes": 0, "expert_items": 0, "expert_band": 0,
                                    "expert_model_missing": 0, "expert_model_rescue": 0, "expert_model_extra": 0})
        (self.work / "ds/images").mkdir(parents=True, exist_ok=True)
        (self.work / "ds/labels").mkdir(parents=True, exist_ok=True)

    # ---------- одне зображення ----------
    def _expert(self, i: int, box: np.ndarray, used: set) -> np.ndarray | None:
        """Експерт дивиться на місце рамки: є людина — ставить точну рамку, немає — відкидає."""
        tb = self.truth.get(i, (EMPTY, []))[0]
        if not len(tb):
            return None
        iou = iou_xywh(box[None], tb)[0]
        iou[list(used)] = -1
        j = int(iou.argmax())
        if iou[j] < 0.5:
            return None
        used.add(j)
        return tb[j]

    def _merge(self, i: int, pred: np.ndarray | None, acc: np.ndarray | None) -> np.ndarray:
        if self.mode == "oracle":
            return self.truth.get(i, (EMPTY, []))[0]
        boxes_each = [p.get(i, (EMPTY, [])) for p in self.per]
        self.cost["annotator_boxes"] += sum(len(b) for b, _ in boxes_each)
        if self.mode == "single":
            return boxes_each[0][0]
        cl = cluster_image(i, boxes_each)
        if self.mode == "majority":
            return np.array([c.mean_box() for c in cl if len(c.members) >= 2]).reshape(-1, 4)
        # ds_expert
        n = len(self.per)
        x = np.array([[1.0 if j in c.members else 0.0 for j in range(n)] for c in cl]).reshape(-1, n)
        a = np.clip(acc, 1e-3, 1 - 1e-3)
        prior = 0.5
        l1 = np.log(prior) + (x * np.log(a) + (1 - x) * np.log(1 - a)).sum(1)
        l0 = np.log(1 - prior) + ((1 - x) * np.log(a) + x * np.log(1 - a)).sum(1)
        p = 1 / (1 + np.exp(np.clip(l0 - l1, -50, 50)))
        w = {j: float(np.log(a[j] / (1 - a[j])).clip(1e-3)) for j in range(n)}
        seen, sure = _xywh(pred, MODEL_SEEN), _xywh(pred, MODEL_SURE)
        out, used, accepted = [], set(), []
        for k, c in enumerate(cl):
            b = c.mean_box(w)
            votes, model_sees = len(c.members), _hit(b, seen) >= 0
            if BAND[0] <= p[k] <= BAND[1]:
                why = "expert_band"
            elif p[k] > 0.5 and votes < n and not model_sees:
                why = "expert_model_missing"       # не всі анотатори і не модель
            elif p[k] <= 0.5 and model_sees:
                why = "expert_model_rescue"        # майже ніхто не поставив, але модель бачить
            else:
                if p[k] > 0.5:
                    out.append(b); accepted.append(b)
                continue
            self.cost[why] += 1
            self.cost["expert_items"] += 1
            e = self._expert(i, b, used)
            if e is not None:
                out.append(e); accepted.append(e)
        acc_arr = np.array(accepted).reshape(-1, 4)
        for b in sure:                              # модель впевнена, а в розмітці нічого
            if _hit(b, acc_arr) < 0:
                self.cost["expert_model_extra"] += 1
                self.cost["expert_items"] += 1
                e = self._expert(i, b, used)
                if e is not None:
                    out.append(e)
                    acc_arr = np.vstack([acc_arr, e[None]])
        return np.array(out).reshape(-1, 4)

    # ---------- раунд ----------
    def label(self, ids: list[int], preds: dict[int, np.ndarray]) -> None:
        new = [i for i in ids if i not in self.labels]
        acc = None
        if self.mode == "ds_expert" and new:
            for i in new:
                self.clusters.extend(cluster_image(i, [p.get(i, (EMPTY, [])) for p in self.per]))
            acc = np.array(dawid_skene_binary(self.clusters, len(self.per))[1]["acc"])
        for i in new:
            self.labels[i] = self._merge(i, preds.get(i), acc)
            self._write(i)
        self.file.write_text(json.dumps({"labels": {str(k): v.tolist() for k, v in self.labels.items()},
                                         "cost": self.cost}), encoding="utf-8")

    def _write(self, i: int) -> None:
        src = self.src[i]
        dst = self.work / "ds/images" / f"{i}{src.suffix}"
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        W, H = self.size[i]
        lines = [f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"
                 for x, y, w, h in self.labels[i] if w > 1 and h > 1]
        (self.work / "ds/labels" / f"{i}.txt").write_text("\n".join(lines), encoding="utf-8")

    def path(self, i: int) -> Path:
        return self.work / "ds/images" / f"{i}{self.src[i].suffix}"

    def stats(self, ids: list[int]) -> dict:
        """Якість навчальної розмітки відносно еталону + ціна людської праці."""
        tp = n_pred = n_true = 0
        for i in ids:
            t = self.truth.get(i, (EMPTY, []))[0]
            lab = self.labels.get(i, EMPTY)
            tp += len(greedy_match(lab, t, 0.5))
            n_pred += len(lab); n_true += len(t)
        prec = tp / n_pred if n_pred else 1.0
        rec = tp / n_true if n_true else 1.0
        return {"label_precision": prec, "label_recall": rec,
                "label_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                **{f"cost_{k}": v for k, v in self.cost.items()}}


__all__ = ["MODES", "Labeler"]
