"""Черга АМН на Kaggle (2 GPU): крок 4 на валідації -> вибір старту -> фінальні прогони за пріоритетом.

Кожна GPU бере наступний прогін з черги; новий не стартує, якщо не встигне до ліміту часу.
Після кожного прогону результати копіюються в --out (/kaggle/working).
  python scripts/kaggle_queue.py --hours 11 --out /kaggle/working/results
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SARD = "data/processed/sard"
START = {"kv_coco": "yolo11n.pt", "kv_c2a": "models/yolo11n_c2a.pt", "kv_c2ascaled": "models/yolo11n_c2a_scaled.pt"}
OTHERS = ["entropy_sum", "coreset", "hybrid", "tta", "badge"]
EST_MIN = {"short": 15, "full": 35, "tta": 60}      # оцінка тривалості, хв; уточнюється за фактом


def step4() -> list[dict]:
    return [{"tag": t, "s": "random", "seed": seed, "w": w, "test": "val.json", "rounds": 2, "kind": "short"}
            for seed in (0, 1, 2) for t, w in START.items()]


def finals(w: str) -> list[dict]:
    plan = []
    for seed in range(5):
        plan += [("random", seed), ("uncertainty", seed)]
    plan += [(s, 0) for s in OTHERS] + [(s, 1) for s in OTHERS]
    for seed in range(5, 10):
        plan += [("random", seed), ("uncertainty", seed)]
    for seed in range(2, 10):
        plan += [(s, seed) for s in OTHERS]
    return [{"tag": "kfin", "s": s, "seed": seed, "w": w, "test": "test.json", "rounds": 6,
             "kind": "tta" if s == "tta" else "full"} for s, seed in plan]


class Queue:
    def __init__(self, a):
        self.a, self.t0, self.lock = a, time.time(), threading.Lock()
        self.durations: dict[str, list[float]] = {}
        self.log = Path(a.out) / "progress.txt"
        self.log.parent.mkdir(parents=True, exist_ok=True)

    def say(self, m: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - self.t0) / 3600:.2f}h] {m}"
        print(line, flush=True)
        with self.lock, self.log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def left_min(self) -> float:
        return self.a.hours * 60 - (time.time() - self.t0) / 60

    def est(self, kind: str) -> float:
        d = self.durations.get(kind)
        return max(d) if d else EST_MIN[kind]

    def run(self, job: dict, gpu: int) -> None:
        name = f"{job['tag']}_{job['s']}_seed{job['seed']}"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONIOENCODING": "utf-8",
               "MLFLOW_DISABLE_AGENT_HINT": "1",
               "MLFLOW_TRACKING_URI": f"sqlite:///{(ROOT / f'mlruns/gpu{gpu}.db').as_posix()}"}
        cmd = [sys.executable, "src/al_loop.py", "--strategy", job["s"], "--seeds", str(job["seed"]),
               "--tag", job["tag"], "--experiment", "kaggle",
               "--pool-json", f"{SARD}/pool_al.json", "--pool-images", f"{SARD}/images",
               "--test-json", f"{SARD}/{job['test']}", "--test-images", f"{SARD}/images",
               "--rounds", str(job["rounds"]), "--init-weights", job["w"], "--nbs", "64", "--iters", "660",
               "--close-mosaic-frac", "0.67", "--frame-gap", "5", "--eval-fixed", "--resume", "--workers", "2"]
        self.say(f"START {name} gpu{gpu}")
        t = time.time()
        logf = (ROOT / "runs/kaggle").joinpath(f"{name}.log")
        logf.parent.mkdir(parents=True, exist_ok=True)
        with logf.open("w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            try:
                p.wait(timeout=max(60, (self.left_min() - self.a.reserve) * 60))
            except subprocess.TimeoutExpired:
                p.kill()
                self.say(f"KILLED {name} (ліміт часу; завершені раунди збережені)")
        dur = (time.time() - t) / 60
        if p.returncode == 0:
            self.durations.setdefault(job["kind"], []).append(dur)
        self.say(f"END {name} exit={p.returncode} {dur:.1f} min")
        self.sync()

    def work(self, jobs: list[dict], gpu: int) -> None:
        while True:
            with self.lock:
                if not jobs:
                    return
                job = jobs[0]
                if self.est(job["kind"]) > self.left_min() - self.a.reserve:
                    # довший не встигне — спробувати коротший далі в черзі
                    fit = [j for j in jobs if self.est(j["kind"]) <= self.left_min() - self.a.reserve]
                    if not fit:
                        return
                    job = fit[0]
                jobs.remove(job)
            self.run(job, gpu)

    def phase(self, jobs: list[dict]) -> None:
        ths = [threading.Thread(target=self.work, args=(jobs, g)) for g in range(self.a.gpus)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()

    def sync(self) -> None:
        out = Path(self.a.out)
        with self.lock:
            for sub, pat in (("logs/al", "*k*_seed*.jsonl"), ("reports/tables", "start_*"),
                             ("reports/figures", "start_curves*"), ("data/work", "start_choice*"), ("runs/kaggle", "*.log")):
                for f in (ROOT / sub).glob(pat):
                    dst = out / sub / f.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if sub == "runs/kaggle":      # лише хвіст лога
                        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
                        dst.write_text("\n".join(lines), encoding="utf-8")
                    else:
                        shutil.copy2(f, dst)
            for w in (ROOT / "data/work/al").glob("k*/runs/r*/weights/last.pt"):
                runs = sorted(w.parents[2].glob("r*/weights/last.pt"), key=lambda p: int(p.parts[-3][1:]))
                if w == runs[-1]:                 # ваги лише останнього раунду
                    dst = out / "weights" / f"{w.parents[3].name}_{w.parts[-3]}.pt"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(w, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--reserve", type=float, default=10, help="хв запасу до ліміту")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--start", default="", help="готовий шлях до стартових ваг (пропустити крок 4)")
    a = ap.parse_args()
    q = Queue(a)
    w = a.start
    if not w:
        q.say("крок 4: перші 3 раунди АМН на валідації")
        q.phase(step4())
        r = subprocess.run([sys.executable, "src/choose_start.py", "--prefix", "kv"], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        q.say("choose_start:\n" + r.stdout[-2000:] + r.stderr[-1000:])
        w = (ROOT / "data/work/start_choice_kv.txt").read_text(encoding="utf-8").splitlines()[1]
    q.say(f"старт фіналу: {w}")
    q.sync()
    q.phase(finals(w))
    q.say("ALL DONE")
    q.sync()


if __name__ == "__main__":
    main()
