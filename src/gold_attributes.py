"""Еталонні підвибірки шару 1, розмічені людиною в Label Studio:
SARD — поза і видимість, C2A — видимість (поза вже є в датасеті).

  python src/gold_attributes.py create [--dataset c2a]
  python src/gold_attributes.py push --project <id> [--dataset c2a] [--n 80]
  python src/gold_attributes.py pull --project <id> [--dataset c2a]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from labelstudio_io import DOC_ROOT_IN_CONTAINER, LS, LOG_DIR, ROOT, rel_url

POSE_UA = {"стоїть": "standing", "йде": "walking", "сидить": "sitting", "нахилена": "bent",
           "на колінах": "kneeling", "лежить": "lying", "невизначено": "unknown"}
VIS_UA = {"повна": "full", "часткова": "partial", "частково засипана": "partially_buried",
          "невизначено": "unknown"}
# splits, поле для рівномірного відбору, шаблон, атрибути, рамок на зображення (None = усі), назва
DATASETS = {
    "sard": {"splits": ("pool", "test"), "group": "scene", "xml": "pose_visibility.xml",
             "attrs": ("pose", "visibility"), "per_image": None, "n": 80,
             "title": "SARD: поза і видимість (еталон)",
             "hint": "Людей: {k}. Клікніть кожну рамку → поза (q–u) і видимість (a–f) → Submit."},
    "c2a": {"splits": ("train", "val"), "group": "disaster_type", "xml": "visibility.xml",
            "attrs": ("visibility",), "per_image": 2, "n": 60,
            "title": "C2A: видимість (еталон)",
            "hint": "Позначено людей: {k}. Клікніть кожну рамку → видимість (a–f) → Submit. Дрібні — зум коліщатком."},
}


def data_dir(ds: str) -> Path:
    return ROOT / "data/processed" / ds


def load(ds: str, split: str) -> dict:
    return json.loads((data_dir(ds) / f"{split}.json").read_text(encoding="utf-8"))


def cmd_create(a) -> None:
    cfg, ls = DATASETS[a.dataset], LS()
    proj = ls.req("POST", "/api/projects", json={
        "title": a.title or cfg["title"],
        "label_config": (ROOT / "labelstudio" / cfg["xml"]).read_text(encoding="utf-8"),
        "description": f"Шар 1 {a.dataset.upper()}: {', '.join(cfg['attrs'])} для готових рамок (еталон)",
        "show_collab_predictions": True})
    ls.req("POST", "/api/storages/localfiles", json={
        "project": proj["id"], "title": "kursova data",
        "path": f"{DOC_ROOT_IN_CONTAINER}/data", "use_blob_urls": False})
    print(f"project id={proj['id']}  {ls.url}/projects/{proj['id']}")


def sample(ds: str, n: int, seed: int) -> list[tuple[str, dict, list[dict]]]:
    # рівномірно за групами (блоки кадрів SARD / типи катастроф C2A), лише зображення з людьми
    cfg = DATASETS[ds]
    rng = random.Random(seed)
    by_group: dict[str, list] = {}
    for split in cfg["splits"]:
        coco = load(ds, split)
        anns: dict[int, list] = {}
        for x in coco["annotations"]:
            anns.setdefault(x["image_id"], []).append(x)
        for im in coco["images"]:
            if im["id"] in anns:
                xs = anns[im["id"]]
                if cfg["per_image"]:
                    xs = rng.sample(xs, min(cfg["per_image"], len(xs)))
                by_group.setdefault(im[cfg["group"]], []).append((split, im, xs))
    for v in by_group.values():
        rng.shuffle(v)
    groups = sorted(by_group)
    rng.shuffle(groups)
    out, k = [], 0
    while len(out) < n and any(by_group.values()):
        g = groups[k % len(groups)]
        if by_group[g]:
            out.append(by_group[g].pop())
        k += 1
    return out


def cmd_push(a) -> None:
    cfg, ls = DATASETS[a.dataset], LS()
    tasks = []
    for split, im, anns in sample(a.dataset, a.n or cfg["n"], a.seed):
        W, H = im["width"], im["height"]
        result = [{"id": f"a{x['id']}", "from_name": "person_box", "to_name": "image",
                   "type": "rectanglelabels", "original_width": W, "original_height": H,
                   "value": {"x": 100 * x["bbox"][0] / W, "y": 100 * x["bbox"][1] / H,
                             "width": 100 * x["bbox"][2] / W, "height": 100 * x["bbox"][3] / H,
                             "rotation": 0, "rectanglelabels": ["person"]}} for x in anns]
        tasks.append({"data": {"image": rel_url(data_dir(a.dataset) / "images" / im["file_name"]),
                               "dataset": a.dataset, "split": split, "image_id": im["id"],
                               "group": im[cfg["group"]], "hint": cfg["hint"].format(k=len(anns))},
                      "predictions": [{"model_version": "original_dataset", "result": result}]})
    ls.req("POST", f"/api/projects/{a.project}/import", json=tasks)
    print(f"{len(tasks)} задач, {sum(len(t['predictions'][0]['result']) for t in tasks)} рамок -> проєкт {a.project}")


def cmd_pull(a) -> None:
    cfg, ls = DATASETS[a.dataset], LS()
    data = ls.req("GET", f"/api/projects/{a.project}/export?exportType=JSON&download_all_tasks=false")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"project{a.project}_{a.dataset}_attributes"
    (LOG_DIR / f"{tag}_export.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    labels: dict[tuple[str, int], dict] = {}   # (split, ann_id) -> атрибути
    rows = []
    for t in data:
        if not t.get("annotations"):
            continue
        ann = t["annotations"][-1]
        for r in ann["result"]:
            if r.get("from_name") not in cfg["attrs"] or not str(r.get("id", "")).startswith("a"):
                continue
            v = r["value"]["choices"][0]
            v = (POSE_UA if r["from_name"] == "pose" else VIS_UA).get(v, v)
            labels.setdefault((t["data"]["split"], int(r["id"][1:])), {})[r["from_name"]] = v
        rows.append({"task": t["id"], "image_id": t["data"]["image_id"], "split": t["data"]["split"],
                     "lead_time_s": ann.get("lead_time"), "annotator": ann.get("completed_by")})
    n_set = Counter()
    for split in cfg["splits"]:
        coco = load(a.dataset, split)
        for x in coco["annotations"]:
            if (split, x["id"]) in labels:  # id анотацій повторюються між сплітами
                at = x.setdefault("attributes", {})
                for k, v in labels[(split, x["id"])].items():
                    at[k] = v
                    at[f"{k}_provenance"] = "annotator"
                    n_set[k] += 1
        (data_dir(a.dataset) / f"{split}.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    df = pd.DataFrame([{"split": k[0], "ann_id": k[1], **v} for k, v in labels.items()])
    dist = pd.concat([df[c].value_counts().rename_axis("value").reset_index().assign(attribute=c)
                      for c in cfg["attrs"] if c in df])
    dist.to_csv(ROOT / "reports/tables" / f"{a.dataset}_gold_attributes.csv", index=False)
    pd.DataFrame(rows).to_csv(LOG_DIR / f"{tag}_tasks.csv", index=False)
    print(f"задач {len(rows)}, " + ", ".join(f"рамок з {k}: {n_set[k]}" for k in cfg["attrs"]))
    print(dist.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create"); c.add_argument("--title")
    p = sub.add_parser("push"); p.add_argument("--project", type=int, required=True)
    p.add_argument("--n", type=int, default=0); p.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("pull"); q.add_argument("--project", type=int, required=True)
    for s in (c, p, q):
        s.add_argument("--dataset", choices=list(DATASETS), default="sard")
    a = ap.parse_args()
    {"create": cmd_create, "push": cmd_push, "pull": cmd_pull}[a.cmd](a)


if __name__ == "__main__":
    main()
