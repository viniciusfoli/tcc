"""Detecção com Grounding DINO (zero-shot ou checkpoint treinado) em uma imagem ou pasta.

  # modelo treinado, pasta de imagens, desenhando também o ground truth (opcional)
  python predict.py --ckpt runs_dino/ft_full/best --images data/validation/images \
      --labels data/validation/labels --limit 12 --conf 0.3 --out preds/ft_full

  # imagem nova (sem labels)
  python predict.py --ckpt runs_dino/ft_full/best --images foto.jpg --conf 0.3

Dica: use como --conf o "best_f1_threshold" que aparece em results/dino_<run>.json.
Saída: imagens anotadas + predicoes.json (classe, score, caixa xyxy em pixels).
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from common import CLASSES, IMG_EXT, read_gt
from dino_common import PROMPTS, build_prompt, load, predict, token_spans

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)               # arquivo ou pasta
ap.add_argument("--ckpt", default=None)                  # None = zero-shot
ap.add_argument("--prompt-set", default="desc", choices=PROMPTS.keys())
ap.add_argument("--conf", type=float, default=0.3)
ap.add_argument("--labels", default=None)                # pasta de labels YOLO (desenha GT em verde)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", default="preds")
ap.add_argument("--short-edge", type=int, default=None)
ap.add_argument("--long-edge", type=int, default=None)
ap.add_argument("--fp16", action="store_true")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
se = a.short_edge or (640 if a.ckpt else 800)
le = a.long_edge or (1138 if a.ckpt else 1333)
model, processor = load(a.ckpt, se, le, dev)
model.eval()
prompt, cspans = build_prompt(PROMPTS[a.prompt_set])
spans = token_spans(processor.tokenizer, prompt, cspans)

src = Path(a.images)
files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
if a.limit:
    files = files[:a.limit]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
COLORS = [(255, 60, 60), (60, 160, 255), (255, 200, 0)]
resumo = {}

for f in files:
    pil = Image.open(f).convert("RGB")
    p = predict(model, processor, pil, prompt, spans, dev, fp16=a.fp16)
    draw = ImageDraw.Draw(pil)
    if a.labels:
        gb, gl = read_gt(Path(a.labels) / f"{f.stem}.txt", *pil.size)
        for b, c in zip(gb, gl):
            draw.rectangle(b.tolist(), outline=(0, 255, 0), width=2)
            draw.text((b[0] + 3, max(b[1] - 12, 0)), f"GT {CLASSES[c]}", fill=(0, 255, 0))
    dets = []
    for b, s, c in zip(p["boxes"], p["scores"], p["labels"]):
        if s < a.conf:
            continue
        draw.rectangle(b.tolist(), outline=COLORS[c], width=3)
        draw.text((b[0] + 3, min(b[3] + 2, pil.size[1] - 12)), f"{CLASSES[c]} {s:.2f}", fill=COLORS[c])
        dets.append({"class": CLASSES[int(c)], "score": round(float(s), 4),
                     "box_xyxy": [round(float(v), 1) for v in b]})
    resumo[f.name] = dets
    pil.save(out / f.name)
    print(f"{f.name}: {len(dets)} detecções")

(out / "predicoes.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
print(f"Imagens e predicoes.json em: {out}  (verde = ground truth; colorido = predição)")
