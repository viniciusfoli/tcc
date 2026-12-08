"""Detector Grounding DINO (fine-tuned) para a API.

Devolve a MESMA estrutura de rodar_yolo_aabb():
  {"classe", "confianca", "centro", "dimensoes", "caixa_aabb"}  (pixels, xyxy)

Uso:
    from app.dino_detector import DinoDetector
    detector = DinoDetector(PROJECT_DIR / "dino_150ep", conf=0.45)
    deteccoes = detector.detect(frame_bgr)      # frame_bgr: imagem do OpenCV (BGR)

A pasta do modelo é a runs_dino/ft_tuned_150ep/best inteira (config, pesos, tokenizer e processador).
Mesmos parâmetros da avaliação: prompt "desc", resolução 800x1333, NMS 0,7, fp32.
"""
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

# A ordem das frases = ordem das classes do treino (índices 0, 1, 2).
CLASSES = ["Globe Valve", "Sphere Valve L", "Sphere Valve S"]
PHRASES = ["globe valve", "large ball valve with blue lever", "small ball valve with blue lever"]


class DinoDetector:
    def __init__(self, weights_dir, conf=0.45, device=None, short_edge=800, long_edge=1333,
                 nms_iou=0.7, topk=100, fp16=False):
        weights_dir = Path(weights_dir)
        if not (weights_dir / "preprocessor_config.json").is_file():
            raise FileNotFoundError(
                f"Pasta do modelo DINO incompleta ou inexistente: {weights_dir} "
                "(copie runs_dino/ft_tuned_150ep/best inteira)."
            )
        self.conf, self.nms_iou, self.topk = conf, nms_iou, topk
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16 and self.device == "cuda"
        self._lock = threading.Lock()  # a API chama de threads; uma inferência por vez

        self.processor = AutoProcessor.from_pretrained(str(weights_dir))
        self.processor.image_processor.size = {"shortest_edge": short_edge, "longest_edge": long_edge}
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(str(weights_dir))
            .to(self.device)
            .eval()
        )

        # Prompt "frase . frase . frase ." e índices de token de cada frase.
        text, char_spans = "", []
        for p in PHRASES:
            start = len(text)
            text += p.lower()
            char_spans.append((start, len(text)))
            text += " . "
        self.prompt = text.strip()
        enc = self.processor.tokenizer(self.prompt, return_offsets_mapping=True)
        self.spans = [[] for _ in char_spans]
        for t, (s, e) in enumerate(enc["offset_mapping"]):
            if s == e:  # tokens especiais
                continue
            for k, (a, b) in enumerate(char_spans):
                if s >= a and e <= b:
                    self.spans[k].append(t)
        assert all(self.spans), "Alguma frase não gerou tokens — confira o prompt."

    @torch.inference_mode()
    def detect(self, frame_bgr: np.ndarray):
        pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        w, h = pil.size
        with self._lock:
            inputs = self.processor(images=pil, text=self.prompt, return_tensors="pt").to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                out = self.model(**inputs)

        prob = out.logits.float().sigmoid()[0]  # (consultas, tokens)
        cls_scores = torch.stack([prob[:, idx].max(1).values for idx in self.spans], 1)  # (consultas, classes)
        cxcywh = out.pred_boxes[0].float()
        xyxy = torch.stack(
            [(cxcywh[:, 0] - cxcywh[:, 2] / 2) * w, (cxcywh[:, 1] - cxcywh[:, 3] / 2) * h,
             (cxcywh[:, 0] + cxcywh[:, 2] / 2) * w, (cxcywh[:, 1] + cxcywh[:, 3] / 2) * h], 1)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, h)

        nc = len(CLASSES)
        flat = cls_scores.flatten()
        sc, ix = flat.topk(min(self.topk, flat.numel()))
        keep = sc >= self.conf
        sc, ix = sc[keep], ix[keep]
        if sc.numel() == 0:
            return []
        q, c = ix // nc, ix % nc
        boxes = xyxy[q]
        k = batched_nms(boxes, sc, c, self.nms_iou)
        boxes, sc, c = boxes[k].cpu().numpy(), sc[k].cpu().numpy(), c[k].cpu().numpy()

        deteccoes = []
        for (x1, y1, x2, y2), s, cid in zip(boxes, sc, c):
            deteccoes.append({
                "classe": CLASSES[int(cid)],
                "confianca": float(s),
                "centro": [float((x1 + x2) / 2), float((y1 + y2) / 2)],
                "dimensoes": [float(x2 - x1), float(y2 - y1)],
                "caixa_aabb": [float(x1), float(y1), float(x2), float(y2)],
            })
        return deteccoes
