"""Curvas de treino/validação a partir de runs_dino/<run>/history.json.

Uma run  -> figura 2x2 (loss, mAP, P/R/F1, resumo).
Várias   -> sobreposição (loss, mAP@50-95, mAP@50) para comparar experimentos.

  python plot_run.py runs_dino/ft_full
  python plot_run.py runs_dino/ft_full runs_dino/ft_red30 runs_dino/scratch_red30_gpu --out results/curvas.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", default=None)
ap.add_argument("--show", action="store_true")
a = ap.parse_args()


def hist(run):
    return json.loads((Path(run) / "history.json").read_text())


def ser(h, key):
    pts = [(r["epoch"], r[key]) for r in h if key in r]
    return (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))


def loss_axis(ax, h_list, labels):
    for h, lb in zip(h_list, labels):
        x, y = ser(h, "loss")
        ax.plot(x, y, marker="o", ms=3, label=lb)
    ax.set_yscale("log"); ax.set_title("Loss de treino (escala log)"); ax.set_xlabel("Época")


plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 120})
names = [Path(r).name for r in a.runs]
H = [hist(r) for r in a.runs]

if len(H) == 1:
    h, nm = H[0], names[0]
    fig, ax = plt.subplots(2, 3, figsize=(20, 9))
    loss_axis(ax[0, 0], [h], [nm])
    for axx, k, t in [(ax[0, 1], "val_map50", "mAP@50 na validação (aproximação bruta)"),
                      (ax[0, 2], "val_map50_95", "mAP@50-95 na validação (ajuste fino das caixas)")]:
        x, y = ser(h, k)
        if len(y):
            axx.plot(x, y, marker="o", label=f"melhor {y.max():.4f} (ep {int(x[y.argmax()])})")
            axx.legend()
        axx.set_title(t); axx.set_xlabel("Época"); axx.set_ylim(-0.03, 1.05)
    for k, lb in [("val_precision", "Precision"), ("val_recall", "Recall"), ("val_f1", "F1")]:
        x, y = ser(h, k)
        if len(y):
            ax[1, 0].plot(x, y, marker="o", label=lb)
    ax[1, 0].set_title("Precision / Recall / F1 (melhor limiar)"); ax[1, 0].set_xlabel("Época")
    ax[1, 0].legend(); ax[1, 0].set_ylim(-0.03, 1.05)
    ax[1, 1].axis("off"); ax[1, 2].axis("off")
    _, l = ser(h, "loss"); _, m95 = ser(h, "val_map50_95"); _, m50 = ser(h, "val_map50")
    tot = sum(r.get("time_s", 0) for r in h) / 60
    txt = [f"Run: {nm}", f"Épocas: {h[-1]['epoch']}", f"Loss: {l[0]:.2f} -> {l[-1]:.2f}"]
    if len(m95):
        txt += [f"Melhor mAP@50-95: {m95.max():.4f}", f"Melhor mAP@50: {m50.max():.4f}"]
        if m95.max() < 0.01:
            txt.append("Nota: mAP ~ 0 (esperado em treino --scratch com poucos dados)")
    if tot:
        txt.append(f"Tempo de treino: {tot:.1f} min")
    ax[1, 1].text(0.02, 0.95, "\n".join(txt), va="top", family="monospace", fontsize=11)
    fig.suptitle("Grounding DINO — treino e validação", fontweight="bold")
else:
    fig, ax = plt.subplots(1, 3, figsize=(19, 5))
    loss_axis(ax[0], H, names)
    for i, (k, t) in enumerate([("val_map50", "mAP@50 (val)"), ("val_map50_95", "mAP@50-95 (val)")], 1):
        for h, nm in zip(H, names):
            x, y = ser(h, k)
            if len(y):
                ax[i].plot(x, y, marker="o", label=nm)
        ax[i].set_title(t); ax[i].set_xlabel("Época"); ax[i].set_ylim(-0.03, 1.05)
    for x_ in ax:
        x_.legend(fontsize=8)

plt.tight_layout()
out = Path(a.out or (Path(a.runs[0]) / "curvas.png" if len(H) == 1 else "results/curvas.png"))
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, bbox_inches="tight")
print("Gráfico salvo em:", out)
if a.show:
    plt.show()
