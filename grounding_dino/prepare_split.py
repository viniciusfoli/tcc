"""Gera data/{train,validation}/{images,labels} a partir de data_raw/{images,labels}.

Mesma lógica do Colab (seed 42, 80/20, só imagens com label .txt exato) -> validação idêntica
(esperado com o dataset atual: 1101 pareadas | treino 880 | validação 221).
Também grava data/val_list.txt e data/data.yaml (para reavaliar o YOLO no mesmo split).
"""
import argparse
import random
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data_raw")
ap.add_argument("--out", default="data")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--ratio", type=float, default=0.8)
a = ap.parse_args()

raw_img, raw_lbl, dest = Path(a.raw) / "images", Path(a.raw) / "labels", Path(a.out)
assert raw_img.is_dir() and raw_lbl.is_dir(), f"Esperado {raw_img} e {raw_lbl}"
if dest.exists():
    shutil.rmtree(dest)                       # só apaga a cópia de trabalho, nunca data_raw
for p in ["train/images", "train/labels", "validation/images", "validation/labels"]:
    (dest / p).mkdir(parents=True, exist_ok=True)

imgs = sorted(f.name for f in raw_img.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
txts = {f.name for f in raw_lbl.iterdir() if f.suffix == ".txt"}
pares = [(i, Path(i).stem + ".txt") for i in imgs if Path(i).stem + ".txt" in txts]
sem_label = len(imgs) - len(pares)

random.seed(a.seed)
random.shuffle(pares)
n_tr = int(len(pares) * a.ratio)


def copiar(lote, tipo):
    for img, txt in lote:
        shutil.copy(raw_img / img, dest / tipo / "images" / img)
        shutil.copy(raw_lbl / txt, dest / tipo / "labels" / txt)


copiar(pares[:n_tr], "train"); copiar(pares[n_tr:], "validation")
(dest / "val_list.txt").write_text("\n".join(sorted(i for i, _ in pares[n_tr:])))
(dest / "data.yaml").write_text(
    f"path: {dest.resolve()}\ntrain: train/images\nval: validation/images\nnc: 3\n"
    "names: ['Globe Valve', 'Sphere Valve L', 'Sphere Valve S']\n")
print(f"{len(pares)} pareadas | {sem_label} imagens sem label (ignoradas) | "
      f"Treino: {n_tr} | Validação: {len(pares) - n_tr}")
