"""Avalia o YOLO-OBB treinado na MESMA régua (AABB) usada para o Grounding DINO."""
import argparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from common import Timer, evaluate, list_split, read_gt, save_result

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)            # ex.: models/yolo/my_model.pt
ap.add_argument("--data", default="data")
ap.add_argument("--split", default="validation")
ap.add_argument("--imgsz", type=int, default=1024)     # mesmo do treino
ap.add_argument("--half", action="store_true")
ap.add_argument("--out", default="results/yolo.json")
a = ap.parse_args()

model = YOLO(a.weights)
items = list_split(a.data, a.split)
preds, gts, timer = [], [], Timer()
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

for img_path, lab_path in items:
    frame = cv2.imread(str(img_path))
    h, w = frame.shape[:2]
    with timer:
        r = model.predict(frame, imgsz=a.imgsz, conf=0.001, iou=0.6, max_det=300,
                          half=a.half, verbose=False)[0]
    if r.obb is not None and len(r.obb):
        # .xyxy do OBB = retângulo alinhado aos eixos que envolve o polígono rotacionado
        boxes = r.obb.xyxy.cpu().numpy().astype(np.float32)
        scores = r.obb.conf.cpu().numpy().astype(np.float32)
        labels = r.obb.cls.cpu().numpy().astype(np.int64)
    else:
        boxes, scores, labels = np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    preds.append(dict(boxes=boxes, scores=scores, labels=labels))
    gb, gl = read_gt(lab_path, w, h)
    gts.append(dict(boxes=gb, labels=gl))

params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
vram = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
save_result(a.out, "YOLO26n-OBB (AABB eval)", evaluate(preds, gts), timer.summary(), params_m, vram)
