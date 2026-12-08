"""Treino do Grounding DINO base nas 3 classes (AABB derivada das OBB).

Modos:
  fine-tuning (padrão)  : parte do pré-treino da IDEA-Research
  --scratch             : mesma arquitetura, pesos aleatórios
  --init PASTA          : continua de um checkpoint salvo (ex.: runs_dino/ft30_parcial/best)
  --train-frac 0.3      : usa só 30% das imagens de treino (subconjunto fixo); validação não muda

Grava em --out: best/ (melhor mAP50-95), history.json (curvas), args.json, e last/ se --save-last.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import get_cosine_schedule_with_warmup

from common import evaluate, list_split, read_gt
from dino_common import PROMPTS, build_prompt, load, predict, token_spans

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--prompt-set", default="desc", choices=PROMPTS.keys())
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--accum", type=int, default=8)            # batch efetivo = batch*accum
ap.add_argument("--lr", type=float, default=1e-5)          # scratch: use 1e-4
ap.add_argument("--lr-backbone", type=float, default=1e-6) # scratch: use 1e-4
ap.add_argument("--freeze-backbone", action="store_true")
ap.add_argument("--short-edge", type=int, default=640)
ap.add_argument("--long-edge", type=int, default=1138)
ap.add_argument("--eval-every", type=int, default=2)
ap.add_argument("--patience", type=int, default=5)         # em nº de avaliações
ap.add_argument("--no-amp", action="store_true")
ap.add_argument("--out", default="runs_dino/ft")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--init", default=None)                    # continuar de um checkpoint
ap.add_argument("--scratch", action="store_true")          # pesos aleatórios
ap.add_argument("--train-frac", type=float, default=1.0)   # fração do treino
ap.add_argument("--frac-seed", type=int, default=0)        # semente do subconjunto
ap.add_argument("--save-last", action="store_true")        # salva last/ a cada avaliação
a = ap.parse_args()

assert torch.cuda.is_available(), "Treino precisa de GPU CUDA."
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda"
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "args.json").write_text(json.dumps(vars(a), indent=1))

model, processor = load(a.init, a.short_edge, a.long_edge, dev, scratch=a.scratch)
prompt, cspans = build_prompt(PROMPTS[a.prompt_set])
spans = token_spans(processor.tokenizer, prompt, cspans)

# --- congelamentos: texto congelado só no fine-tuning (no scratch ele é aleatório e precisa treinar) ---
for n, p in model.named_parameters():
    if "text_backbone" in n and not a.scratch:
        p.requires_grad = False
    if a.freeze_backbone and "backbone" in n and "text_backbone" not in n:
        p.requires_grad = False
bb = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
rest = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]
groups = [{"params": rest, "lr": a.lr}] + ([{"params": bb, "lr": a.lr_backbone}] if bb else [])
opt = torch.optim.AdamW(groups, weight_decay=1e-4)


class DS(Dataset):
    jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.02)

    def __init__(self, split, train):
        self.items, self.train = list_split(a.data, split), train
        if train and a.train_frac < 1.0:                   # subconjunto fixo e reproduzível
            rng = random.Random(a.frac_seed); rng.shuffle(self.items)
            self.items = self.items[:max(1, int(len(self.items) * a.train_frac))]
            print(f"[train-frac] {len(self.items)} imagens de treino")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, lp = self.items[i]
        pil = Image.open(ip).convert("RGB")
        w, h = pil.size
        boxes, labels = read_gt(lp, w, h)
        if self.train:
            if random.random() < 0.5:                      # fliplr=0.5 (igual ao YOLO)
                pil = ImageOps.mirror(pil)
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            pil = self.jitter(pil)
        return pil, boxes, labels, (w, h)


def collate(batch):
    enc = processor(images=[b[0] for b in batch], text=[prompt] * len(batch),
                    return_tensors="pt", padding=True)
    labels = []
    for _, bx, cl, (w, h) in batch:
        bx = bx.copy()
        bx[:, [0, 2]] = bx[:, [0, 2]].clip(0, w); bx[:, [1, 3]] = bx[:, [1, 3]].clip(0, h)
        cxcywh = np.stack([(bx[:, 0] + bx[:, 2]) / 2 / w, (bx[:, 1] + bx[:, 3]) / 2 / h,
                           (bx[:, 2] - bx[:, 0]) / w, (bx[:, 3] - bx[:, 1]) / h], 1)
        # class_labels = índice da frase no prompt (0,1,2) — convenção do HF p/ Grounding DINO
        labels.append({"class_labels": torch.tensor(cl, dtype=torch.long),
                       "boxes": torch.tensor(cxcywh, dtype=torch.float32).reshape(-1, 4)})
    return enc, labels


train_dl = DataLoader(DS("train", True), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                      collate_fn=collate, drop_last=True)
val_items = list_split(a.data, "validation")
steps = max(1, a.epochs * (len(train_dl) // a.accum))
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
scaler = torch.amp.GradScaler("cuda", enabled=not a.no_amp)
print(f"treino: {len(train_dl.dataset)} imgs | validação: {len(val_items)} imgs | "
      f"batch efetivo: {a.batch * a.accum} | passos de otimização: {steps}")


@torch.no_grad()
def validate():
    model.eval()
    preds, gts = [], []
    for ip, lp in val_items:
        pil = Image.open(ip).convert("RGB")
        preds.append(predict(model, processor, pil, prompt, spans, dev, fp16=not a.no_amp))
        gb, gl = read_gt(lp, *pil.size)
        gts.append(dict(boxes=gb, labels=gl))
    model.train()
    return evaluate(preds, gts)


def save(dirname):
    model.save_pretrained(out / dirname); processor.save_pretrained(out / dirname)


hist, best, bad, t_start = [], -1, 0, time.time()
model.train()
for ep in range(1, a.epochs + 1):
    run, t_ep = 0.0, time.time()
    for it, (enc, labels) in enumerate(train_dl):
        enc = enc.to(dev)
        labels = [{k: v.to(dev) for k, v in l.items()} for l in labels]
        with torch.autocast("cuda", dtype=torch.float16, enabled=not a.no_amp):
            loss = model(**enc, labels=labels).loss / a.accum
        scaler.scale(loss).backward()
        run += loss.item() * a.accum
        if (it + 1) % a.accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            sc0 = scaler.get_scale()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if scaler.get_scale() >= sc0:      # só avança o scheduler se o optimizer andou (sem aviso)
                sched.step()
    rec = {"epoch": ep, "loss": run / len(train_dl), "time_s": round(time.time() - t_ep, 1)}
    hist.append(rec)
    print(f"[ep {ep}] loss={rec['loss']:.4f}  ({rec['time_s']}s)")
    stop = False
    if ep % a.eval_every == 0 or ep == a.epochs:
        m = validate()
        rec.update(val_map50=m["map50"], val_map50_95=m["map50_95"], val_precision=m["precision"],
                   val_recall=m["recall"], val_f1=m["f1"])
        print(f"   val mAP50={m['map50']:.4f} mAP50-95={m['map50_95']:.4f} F1={m['f1']:.3f}")
        if m["map50_95"] > best:
            best, bad = m["map50_95"], 0
            save("best")
        else:
            bad += 1
            if bad >= a.patience:
                print("Early stopping."); stop = True
        if a.save_last:
            save("last")
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    if stop:
        break
print(f"Melhor mAP50-95 (val): {best:.4f} -> {out / 'best'} | tempo total: {(time.time() - t_start) / 60:.1f} min")
