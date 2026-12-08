"""Avalia Grounding DINO base: zero-shot (sem --ckpt) ou treinado (--ckpt pasta salva).

O nome do arquivo de resultado vem do nome da run (ex.: runs_dino/ft_full/best -> results/dino_ft_full.json),
então avaliar vários checkpoints NÃO sobrescreve um ao outro.
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from common import Timer, evaluate, list_split, read_gt, save_result
from dino_common import PROMPTS, build_prompt, load, predict, token_spans

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--split", default="validation")
ap.add_argument("--ckpt", default=None)                 # pasta salva (…/best); None = zero-shot
ap.add_argument("--prompt-set", default="desc", choices=PROMPTS.keys())
ap.add_argument("--short-edge", type=int, default=None)  # padrão: 640 com --ckpt, 800 no zero-shot
ap.add_argument("--long-edge", type=int, default=None)   # padrão: 1138 com --ckpt, 1333 no zero-shot
ap.add_argument("--fp16", action="store_true")
ap.add_argument("--name", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()

se = a.short_edge or (640 if a.ckpt else 800)
le = a.long_edge or (1138 if a.ckpt else 1333)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, processor = load(a.ckpt, se, le, dev)
model.eval()
prompt, cspans = build_prompt(PROMPTS[a.prompt_set])
spans = token_spans(processor.tokenizer, prompt, cspans)
print("Prompt:", prompt, "| tokens por classe:", spans, "| resolução:", se, le, "| device:", dev)

preds, gts, timer = [], [], Timer()
if dev == "cuda":
    torch.cuda.reset_peak_memory_stats()
for img_path, lab_path in list_split(a.data, a.split):
    pil = Image.open(img_path).convert("RGB")
    with timer:
        p = predict(model, processor, pil, prompt, spans, dev, fp16=a.fp16)
    preds.append(p)
    gb, gl = read_gt(lab_path, *pil.size)
    gts.append(dict(boxes=gb, labels=gl))

if a.ckpt:
    c = Path(a.ckpt)
    run = c.parent.name if c.name in ("best", "last") else c.name
    tag, mode = run, f"{run} [{a.prompt_set}]"
else:
    tag, mode = f"zs_{a.prompt_set}", f"zero-shot [{a.prompt_set}]"
name = a.name or f"Grounding DINO base {mode}"
params_m = sum(p.numel() for p in model.parameters()) / 1e6
vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
save_result(a.out or f"results/dino_{tag}.json", name, evaluate(preds, gts), timer.summary(),
            params_m, vram, {"prompt": prompt, "resolution": [se, le], "device": dev})
