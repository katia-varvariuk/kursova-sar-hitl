"""Стратегії відбору зображень для активного навчання детектора.

  random       — випадковий відбір (базова лінія);
  uncertainty  — середня ентропія впевненості рамок (як у першій версії);
  entropy_sum  — сума ентропій: враховує, скільки на зображенні невпевнених людей;
  coreset      — різноманітність: k-center greedy на ембедингах YOLO (Sener & Savarese, 2018);
  hybrid       — top-(factor·k) за entropy_sum, з них k-center (невизначеність + різноманітність);
  tta          — нестабільність прогнозу при горизонтальному відбитті (комітет із двох «думок»);
  badge        — наближення BADGE (Ash et al., 2020) для детектора: ембединг YOLO, помножений на суму
                 ентропій (норма «градієнта» ∝ невизначеності), і k-means++ — невизначеність + різноманітність.

Кожен відбір супроводжується заміром часу, піку RAM і VRAM (ResourceMonitor).
"""
from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from agreement import greedy_match
from exp_q1_audit import uncertainty_scores

STRATEGIES = ("random", "uncertainty", "entropy_sum", "coreset", "hybrid", "tta", "badge")
MIN_CONF = 0.1


# ---------------- оцінки (без GPU, тестуються окремо) ----------------

def _entropy(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 1e-6, 1 - 1e-6)
    return -(c * np.log2(c) + (1 - c) * np.log2(1 - c))


def entropy_sum_scores(preds: dict[int, np.ndarray], min_conf: float = MIN_CONF) -> dict[int, float]:
    return {i: float(_entropy(p[p[:, 4] >= min_conf, 4]).sum()) if len(p) else 0.0
            for i, p in preds.items()}


def flip_boxes(p: np.ndarray, width: float) -> np.ndarray:
    """Рамки xyxy+conf, передбачені на відбитому зображенні -> координати оригіналу."""
    q = p.copy()
    q[:, 0], q[:, 2] = width - p[:, 2], width - p[:, 0]
    return q


def tta_disagreement(a: np.ndarray, b: np.ndarray, min_conf: float = MIN_CONF) -> float:
    """Нестабільність двох прогнозів одного зображення: впевненість рамок без пари
    плюс різниця впевненостей зіставлених рамок (localization stability, Kao et al., 2018)."""
    a = a[a[:, 4] >= min_conf] if len(a) else np.zeros((0, 5))
    b = b[b[:, 4] >= min_conf] if len(b) else np.zeros((0, 5))
    xywh = lambda p: np.c_[p[:, :2], p[:, 2:4] - p[:, :2]]  # noqa: E731
    m = greedy_match(xywh(a), xywh(b))
    ia, ib = {x[0] for x in m}, {x[1] for x in m}
    s = sum(abs(a[i, 4] - b[j, 4]) for i, j, _ in m)
    s += sum(a[i, 4] for i in range(len(a)) if i not in ia)
    s += sum(b[j, 4] for j in range(len(b)) if j not in ib)
    return float(s)


def k_center_greedy(emb: np.ndarray, centers: np.ndarray, k: int) -> list[int]:
    """Обирає k рядків emb, що найдалі від уже вибраних (косинусна відстань)."""
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    if len(centers):
        c = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
        dist = np.full(len(emb), np.inf)
        for s in range(0, len(c), 1024):
            dist = np.minimum(dist, (1 - emb @ c[s:s + 1024].T).min(1))
    else:
        dist = np.full(len(emb), np.inf)
    chosen = []
    for _ in range(min(k, len(emb))):
        j = int(np.argmax(dist))
        chosen.append(j)
        dist = np.minimum(dist, 1 - emb @ emb[j])
        dist[chosen] = -1
    return chosen


def kmeanspp(g: np.ndarray, k: int, rng: np.random.Generator, blocked=None) -> list[int]:
    """k-means++ відбір рядків g: перший — з найбільшою нормою, далі з імовірністю ∝ D².
    blocked(j, chosen) -> True, якщо j не можна брати поруч із уже вибраними (напр. сусідній кадр)."""
    n = len(g)
    if n == 0 or k <= 0:
        return []
    norms = (g ** 2).sum(1)
    chosen = [int(np.argmax(norms))]
    d2 = ((g - g[chosen[0]]) ** 2).sum(1)
    while len(chosen) < min(k, n):
        w = d2.copy()
        w[chosen] = 0
        if blocked is not None:
            w[[j for j in range(n) if w[j] > 0 and blocked(j, chosen)]] = 0
        if w.sum() <= 0:  # усе заблоковано або однакове — беремо найдальший з решти
            rest = [j for j in range(n) if j not in set(chosen)]
            if not rest:
                break
            j = max(rest, key=lambda r: d2[r])
        else:
            j = int(rng.choice(n, p=w / w.sum()))
        chosen.append(j)
        d2 = np.minimum(d2, ((g - g[j]) ** 2).sum(1))
    return chosen


# ---------------- замір ресурсів ----------------

class ResourceMonitor:
    """Час, пік RSS процесу (опитування потоком) і пік VRAM PyTorch у межах блоку with."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.stats: dict = {}

    def _poll(self):
        import psutil
        proc = psutil.Process()
        while not self._stop.is_set():
            self._peak = max(self._peak, proc.memory_info().rss)
            self._stop.wait(self.interval)

    def __enter__(self):
        import psutil
        self._base = psutil.Process().memory_info().rss
        self._peak = self._base
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()
        try:
            import torch
            self._cuda = torch.cuda.is_available()
            if self._cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            self._cuda = False
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self._cuda:
            import torch
            torch.cuda.synchronize()
            vram = torch.cuda.max_memory_allocated() / 2 ** 20
        else:
            vram = 0.0
        sec = time.perf_counter() - self._t0
        self._stop.set()
        self._t.join()
        self.stats = {"seconds": sec, "ram_peak_mb": self._peak / 2 ** 20,
                      "ram_delta_mb": (self._peak - self._base) / 2 ** 20, "vram_peak_mb": vram}
        return False


# ---------------- робота з моделлю ----------------

def predict(model, paths: list[Path], imgsz: int, conf: float = 0.05, flip: bool = False) -> list[np.ndarray]:
    import cv2
    out = []
    for i in range(0, len(paths), 16):
        batch = [str(p) for p in paths[i:i + 16]]
        src = [cv2.imread(p)[:, ::-1].copy() for p in batch] if flip else batch
        for r, s in zip(model.predict(src, conf=conf, iou=0.6, max_det=300, imgsz=imgsz,
                                      verbose=False), src):
            xyxy = r.boxes.xyxy.cpu().numpy()
            c = r.boxes.conf.cpu().numpy()[:, None]
            p = np.hstack([xyxy, c]) if len(c) else np.zeros((0, 5))
            out.append(flip_boxes(p, r.orig_shape[1]) if flip and len(p) else p)
    return out


def embed(model, paths: list[Path], imgsz: int) -> np.ndarray:
    out = []
    for i in range(0, len(paths), 32):
        out += [e.cpu().numpy() for e in model.embed([str(p) for p in paths[i:i + 32]],
                                                     imgsz=imgsz, verbose=False)]
    return np.stack(out) if out else np.zeros((0, 1))


@dataclass
class Selection:
    chosen: list[int]
    preds: dict[int, np.ndarray]         # прогноз для кожного обраного (для маршрутизації/логів)
    unc: dict[int, float]                # середня ентропія — спільна шкала для всіх стратегій
    info: dict = field(default_factory=dict)


def _spread(order: list[int], k: int, frames: dict[int, int] | None, gap: int) -> list[int]:
    # жадібно за порядком, пропускаючи кадри поруч із уже взятими (майже дублікати)
    if not frames or gap <= 0:
        return order[:k]
    out, taken = [], []
    for i in order:
        f = frames.get(i)
        if f is not None and any(abs(f - t) < gap for t in taken):
            continue
        out.append(i)
        if f is not None:
            taken.append(f)
        if len(out) == k:
            return out
    return out + [i for i in order if i not in set(out)][:k - len(out)]  # якщо пул вичерпано


def select(strategy: str, model, unlabeled: list[int], labeled: list[int], paths: dict[int, Path],
           k: int, imgsz: int = 640, rng: random.Random | None = None, conf: float = 0.05,
           hybrid_factor: int = 3, candidates: int = 0, frames: dict[int, int] | None = None,
           frame_gap: int = 0) -> Selection:
    """candidates > 0 — оцінювати лише випадкову підвибірку пулу такого розміру (швидше).
    frame_gap > 0 — у раунд не беруться кадри відео ближче ніж frame_gap один до одного."""
    rng = rng or random.Random(0)
    if candidates and len(unlabeled) > candidates:
        unlabeled = rng.sample(unlabeled, candidates)
    k = min(k, len(unlabeled))
    P = lambda ids: [paths[i] for i in ids]  # noqa: E731
    mon = ResourceMonitor()
    info: dict = {"strategy": strategy, "n_candidates": len(unlabeled)}
    with mon:
        if strategy == "random":
            chosen = (_spread(rng.sample(unlabeled, len(unlabeled)), k, frames, frame_gap) if frame_gap
                      else rng.sample(unlabeled, k))
            preds = dict(zip(chosen, predict(model, P(chosen), imgsz, conf)))
        elif strategy in ("uncertainty", "entropy_sum", "hybrid", "tta"):
            preds = dict(zip(unlabeled, predict(model, P(unlabeled), imgsz, conf)))
            if strategy == "uncertainty":
                score = uncertainty_scores(preds)
            elif strategy == "tta":
                flipped = predict(model, P(unlabeled), imgsz, conf, flip=True)
                score = {i: tta_disagreement(preds[i], f) for i, f in zip(unlabeled, flipped)}
            else:
                score = entropy_sum_scores(preds)
            ranked = sorted(unlabeled, key=lambda i: -score[i])
            if strategy == "hybrid":
                cand = ranked[:hybrid_factor * k]
                e = embed(model, P(cand + labeled), imgsz)
                chosen = [cand[j] for j in k_center_greedy(e[:len(cand)], e[len(cand):], k)]
            else:
                chosen = _spread(ranked, k, frames, frame_gap)
            info["score_selected_mean"] = float(np.mean([score[i] for i in chosen]))
            info["score_pool_mean"] = float(np.mean(list(score.values())))
        elif strategy == "badge":
            preds = dict(zip(unlabeled, predict(model, P(unlabeled), imgsz, conf)))
            score = entropy_sum_scores(preds)
            e = embed(model, P(unlabeled), imgsz)
            e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
            g = e * np.array([score[i] for i in unlabeled])[:, None]
            blocked = None
            if frames and frame_gap > 0:
                fr = [frames.get(i) for i in unlabeled]
                blocked = lambda j, ch: fr[j] is not None and any(  # noqa: E731
                    fr[c] is not None and abs(fr[j] - fr[c]) < frame_gap for c in ch)
            sel = kmeanspp(g, k, np.random.default_rng(rng.randrange(2 ** 31)), blocked)
            chosen = [unlabeled[j] for j in sel]
            info["score_selected_mean"] = float(np.mean([score[i] for i in chosen]))
            info["score_pool_mean"] = float(np.mean(list(score.values())))
        elif strategy == "coreset":
            e = embed(model, P(unlabeled + labeled), imgsz)
            chosen = [unlabeled[j] for j in k_center_greedy(e[:len(unlabeled)], e[len(unlabeled):], k)]
            preds = dict(zip(chosen, predict(model, P(chosen), imgsz, conf)))
        else:
            raise ValueError(f"невідома стратегія {strategy}; є {STRATEGIES}")
    info.update({f"select_{k_}": v for k_, v in mon.stats.items()})
    preds = {i: preds[i] for i in chosen}
    return Selection(chosen, preds, uncertainty_scores(preds), info)


__all__ = ["STRATEGIES", "entropy_sum_scores", "flip_boxes", "tta_disagreement", "k_center_greedy",
           "ResourceMonitor", "predict", "embed", "Selection", "select", "kmeanspp", "_spread"]
