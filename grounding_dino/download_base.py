"""Baixa o Grounding DINO base para uma pasta local (rode UMA vez, numa máquina com internet).

Depois, na máquina sem internet:  export DINO_BASE=models/grounding-dino-base
"""
from huggingface_hub import snapshot_download

snapshot_download("IDEA-Research/grounding-dino-base", local_dir="models/grounding-dino-base")
print("OK -> models/grounding-dino-base")
