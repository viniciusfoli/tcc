"""Grounding DINO (open-source, Swin-B): carga, prompts, decodificação por classe."""
import os
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms
from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoProcessor

from common import NC

# Modo offline: baixe uma vez com download_base.py e aponte para a pasta local:
#   export DINO_BASE=models/grounding-dino-base      (Windows: set DINO_BASE=models\grounding-dino-base)
MODEL_ID = os.environ.get("DINO_BASE", "IDEA-Research/grounding-dino-base")   # Swin-B aberto, NÃO a 1.5/1.6

# A ORDEM das frases = ordem das classes em common.CLASSES (índice 0,1,2).
PROMPTS = {
    "raw":  ["globe valve", "sphere valve l", "sphere valve s"],
    "desc": ["globe valve",
             "large ball valve with blue lever",
             "small ball valve with blue lever"],
}


def _is_local_model(p):
    p = Path(str(p))
    return p.is_dir() and (p / "preprocessor_config.json").exists()


def load(path_or_id=None, short_edge=800, long_edge=1333, device="cuda", scratch=False):
    """scratch=True: mesma arquitetura, pesos ALEATÓRIOS (sem pré-treino)."""
    src = path_or_id or MODEL_ID
    processor = AutoProcessor.from_pretrained(src if _is_local_model(src) else MODEL_ID)
    processor.image_processor.size = {"shortest_edge": short_edge, "longest_edge": long_edge}
    if scratch:
        cfg = AutoConfig.from_pretrained(MODEL_ID)
        if hasattr(cfg, "use_pretrained_backbone"):
            cfg.use_pretrained_backbone = False      # garante backbone aleatório
        model = AutoModelForZeroShotObjectDetection.from_config(cfg)
    else:
        model = AutoModelForZeroShotObjectDetection.from_pretrained(src)
    return model.to(device), processor


def build_prompt(phrases):
    text, spans = "", []
    for p in phrases:
        s = len(text)
        text += p.lower()
        spans.append((s, len(text)))
        text += " . "
    return text.strip(), spans          # termina com "."


def token_spans(tokenizer, prompt, char_spans):
    """Índices de token de cada frase (para pegar o score da classe nos logits)."""
    enc = tokenizer(prompt, return_offsets_mapping=True)
    idx = [[] for _ in char_spans]
    for t, (s, e) in enumerate(enc["offset_mapping"]):
        if s == e:                      # tokens especiais
            continue
        for k, (a, b) in enumerate(char_spans):
            if s >= a and e <= b:
                idx[k].append(t)
    assert all(idx), "Alguma frase não gerou tokens — confira o prompt."
    return idx


@torch.no_grad()
def predict(model, processor, pil, prompt, spans, device="cuda", topk=100,
            min_score=0.01, nms_iou=0.7, fp16=False):
    """Retorna dict numpy {boxes xyxy px, scores, labels} com score POR CLASSE.

    score(query, classe) = max do sigmoid dos tokens da frase daquela classe.
    """
    w, h = pil.size
    inputs = processor(images=pil, text=prompt, return_tensors="pt").to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device == "cuda"):
        out = model(**inputs)
    prob = out.logits.float().sigmoid()[0]                                   # (Q, T)
    cls_scores = torch.stack([prob[:, idx].max(1).values for idx in spans], 1)  # (Q, C)
    cxcywh = out.pred_boxes[0].float()
    xyxy = torch.stack([(cxcywh[:, 0] - cxcywh[:, 2] / 2) * w, (cxcywh[:, 1] - cxcywh[:, 3] / 2) * h,
                        (cxcywh[:, 0] + cxcywh[:, 2] / 2) * w, (cxcywh[:, 1] + cxcywh[:, 3] / 2) * h], 1)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, h)

    flat = cls_scores.flatten()
    sc, ix = flat.topk(min(topk, flat.numel()))
    keep = sc >= min_score
    sc, ix = sc[keep], ix[keep]
    q, c = ix // NC, ix % NC
    boxes = xyxy[q]
    if len(sc) and nms_iou < 1:
        k = batched_nms(boxes, sc, c, nms_iou)
        boxes, sc, c = boxes[k], sc[k], c[k]
    return dict(boxes=boxes.cpu().numpy().astype(np.float32),
                scores=sc.cpu().numpy().astype(np.float32),
                labels=c.cpu().numpy().astype(np.int64))
