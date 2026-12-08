"""Junta results/*.json em tabela (CSV + Markdown) e gráficos (salvos em results/).

Por padrão ignora a run scratch_red30_colab (inacabada, mAP ~ 0). Para incluí-la: --exclude
(sem valores) ou, para ignorar outras: --exclude nome1 nome2  (casa com o nome do arquivo .json).
"""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--exclude", nargs="*", default=["scratch_red30_colab"])
a = ap.parse_args()

R = Path("results")
files = [p for p in sorted(R.glob("*.json")) if not any(x in p.stem for x in a.exclude)]
rows = [json.loads(p.read_text()) for p in files]
assert rows, "Nenhum results/*.json — rode eval_dino.py / eval_yolo.py antes."
cols = [("map50", "mAP@50"), ("map50_95", "mAP@50-95"), ("precision", "P"), ("recall", "R"),
        ("f1", "F1"), ("latency_ms_mean", "Lat. (ms)"), ("fps", "FPS"),
        ("params_millions", "Params (M)"), ("peak_vram_mb", "VRAM (MB)")]
hdr = ["Modelo"] + [c[1] for c in cols]
lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
csv = [",".join(hdr)]
for r in rows:
    vals = [f"{r.get(k, 0):.3f}" if k in ("map50", "map50_95", "precision", "recall", "f1")
            else f"{r.get(k, 0):.1f}" for k, _ in cols]
    lines.append("| " + " | ".join([r["name"]] + vals) + " |")
    csv.append(",".join(['"' + r["name"] + '"'] + vals))
(R / "comparativo.md").write_text("\n".join(lines))
(R / "comparativo.csv").write_text("\n".join(csv))
print("\n".join(lines))
if a.exclude:
    print("(ignorados:", ", ".join(a.exclude), ")")


def short(n):
    return "\n".join(textwrap.wrap(n.replace("Grounding DINO base ", "DINO "), 22))


names = [short(r["name"]) for r in rows]
colors = ["tab:orange" if "YOLO" in r["name"] else "tab:blue" for r in rows]
panels = [("map50", "mAP@50 (aproximação bruta)"), ("map50_95", "mAP@50-95 (ajuste fino das caixas)"),
          ("f1", "F1 (melhor limiar)"), ("latency_ms_mean", "Latência (ms)")]
fig, ax = plt.subplots(2, 2, figsize=(16, 10))
for a_, (k, t) in zip(ax.flat, panels):
    vals = [r.get(k, 0) for r in rows]
    bars = a_.bar(range(len(rows)), vals, color=colors)
    a_.set_title(t)
    a_.set_xticks(range(len(rows))); a_.set_xticklabels(names, fontsize=7, rotation=30, ha="right")
    for b, v in zip(bars, vals):
        a_.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}" if k != "latency_ms_mean" else f"{v:.1f}",
                ha="center", va="bottom", fontsize=7)
    a_.margins(y=0.12)
plt.tight_layout(); plt.savefig(R / "comparativo.png", dpi=200)

fig, a_ = plt.subplots(figsize=(10, 4.5))
w = 0.8 / max(len(rows), 1)
for i, r in enumerate(rows):
    pc = r.get("map50_95_per_class", {})
    if isinstance(pc, dict) and pc:
        a_.bar([j + i * w for j in range(len(pc))], list(pc.values()), w, label=r["name"])
        a_.set_xticks([j + 0.4 - w / 2 for j in range(len(pc))]); a_.set_xticklabels(list(pc.keys()))
a_.set_ylabel("mAP@50-95"); a_.legend(fontsize=6); plt.tight_layout()
plt.savefig(R / "comparativo_por_classe.png", dpi=200)
print("Salvo em results/: comparativo.md, .csv, .png, _por_classe.png")
