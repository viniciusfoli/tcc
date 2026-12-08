"""Utilidades compartilhadas: leitura do dataset (labels YOLO-OBB -> AABB) e métricas.

Layout esperado (o mesmo gerado no seu Colab):
  data/train/images, data/train/labels, data/validation/images, data/validation/labels
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

CLASSES = ["Globe Valve", "Sphere Valve L", "Sphere Valve S"]
NC = len(CLASSES)
IMG_EXT = {".jpg", ".jpeg", ".png"}


def list_split(root, split):
    """Retorna [(img_path, label_path), ...] ordenado (ordem determinística)."""
    root = Path(root)
    imgs = sorted(p for p in (root / split / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    return [(p, root / split / "labels" / f"{p.stem}.txt") for p in imgs]


def read_gt(label_path, w, h):
    """Lê label YOLO (OBB com 8 coords OU bbox com 4) e devolve AABB em pixels (xyxy).

    Para OBB, a AABB é o retângulo que envolve o polígono -> mesma referência
    para YOLO e Grounding DINO (que só prediz caixas alinhadas aos eixos).
    """
    boxes, labels = [], []
    label_path = Path(label_path)
    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c, v = int(float(p[0])), np.array(p[1:], dtype=np.float64)
            if len(v) >= 8:
                xs, ys = v[0:8:2] * w, v[1:8:2] * h
                x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            else:
                cx, cy, bw, bh = v[:4]
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
            boxes.append([x1, y1, x2, y2])
            labels.append(c)
    return (np.array(boxes, dtype=np.float32).reshape(-1, 4),
            np.array(labels, dtype=np.int64))


def _prf_at(preds, gts, thr, iou_thr=0.5):
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        for c in range(NC):
            pm = (p["labels"] == c) & (p["scores"] >= thr)
            pb, ps = p["boxes"][pm], p["scores"][pm]
            gb = g["boxes"][g["labels"] == c]
            pb = pb[np.argsort(-ps)]
            used = np.zeros(len(gb), bool)
            iou = box_iou(torch.tensor(pb), torch.tensor(gb)).numpy() if len(pb) and len(gb) else None
            for i in range(len(pb)):
                if iou is None:
                    fp += 1
                    continue
                j = int(np.argmax(np.where(used, -1, iou[i])))
                if iou[i, j] >= iou_thr and not used[j]:
                    used[j] = True
                    tp += 1
                else:
                    fp += 1
            fn += int((~used).sum())
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F


def evaluate(preds, gts):
    """preds/gts: listas de dicts numpy {boxes(xyxy px), scores, labels} / {boxes, labels}."""
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    metric.update(
        [dict(boxes=torch.tensor(p["boxes"]), scores=torch.tensor(p["scores"]),
              labels=torch.tensor(p["labels"])) for p in preds],
        [dict(boxes=torch.tensor(g["boxes"]), labels=torch.tensor(g["labels"])) for g in gts],
    )
    m = metric.compute()
    per_class = m["map_per_class"].tolist()
    # P/R/F1: melhor F1 varrendo o limiar de confiança (escalas de score diferem entre modelos)
    best = max(((_prf_at(preds, gts, t), t) for t in np.arange(0.05, 0.96, 0.05)),
               key=lambda x: x[0][2])
    (P, R, F), thr = best
    return {
        "map50": float(m["map_50"]), "map50_95": float(m["map"]),
        "map50_95_per_class": dict(zip(CLASSES, per_class)) if len(per_class) == NC else per_class,
        "precision": P, "recall": R, "f1": F, "best_f1_threshold": float(thr),
    }


class Timer:
    """Cronômetro com sincronização de CUDA (latência ponta-a-ponta por imagem)."""
    def __init__(self):
        self.t = []

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._s = time.perf_counter()

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t.append((time.perf_counter() - self._s) * 1000)

    def summary(self, skip=3):
        t = self.t[skip:] or self.t   # descarta warm-up
        return {"latency_ms_mean": float(np.mean(t)), "latency_ms_p95": float(np.percentile(t, 95)),
                "fps": float(1000 / np.mean(t))}


def save_result(path, name, metrics, timing, params_m, vram_mb, extra=None):
    out = {"name": name, **metrics, **timing, "params_millions": params_m,
           "peak_vram_mb": vram_mb, **(extra or {})}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
