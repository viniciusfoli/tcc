# Grounding DINO: detecção de válvulas industriais (3 classes)

Pipeline de treino, avaliação e comparação do **Grounding DINO base** com o **YOLO26n-OBB**, nas classes `Globe Valve`, `Sphere Valve L` e `Sphere Valve S`. Todos os modelos são avaliados na mesma validação de 221 imagens, com caixas alinhadas aos eixos (AABB, derivadas das caixas rotacionadas).

Relatório completo: [`relatorio_tcc.md`](relatorio_tcc.md). Integração com a API: [`INTEGRACAO_DINO.md`](INTEGRACAO_DINO.md).

## Resultados (validação, 221 imagens)

| Modelo | mAP@50 | mAP@50-95 | F1 | Latência (ms) | VRAM (MB) |
|---|---|---|---|---|---|
| Grounding DINO zero-shot [desc] | 0,120 | 0,061 | 0,211 | 87,6 | 2199 |
| Grounding DINO ft_full (fine-tuning conservador) | 0,495 | 0,282 | 0,489 | 70,3 | 1847 |
| Grounding DINO ft_tuned_60ep | 0,921 | 0,563 | 0,877 | 83,5 | 2199 |
| Grounding DINO ft_tuned_100ep | 0,909 | 0,558 | 0,876 | 84,1 | 2199 |
| Grounding DINO ft_tuned_150ep | 0,923 | 0,566 | 0,880 | 84,3 | ~2199 |
| YOLO26n-OBB | 0,878 | 0,672 | 0,886 | 5,2 | 88 |

O fine-tuning calibrado do Grounding DINO empata com o YOLO em mAP@50 e F1, fica abaixo em mAP@50-95 e custa cerca de 16x mais tempo e 25x mais memória. Detalhes e limitações no relatório.

## Estrutura

```
grounding_dino/
├── prepare_split.py     divisão treino/validação (seed 42 -> 880 / 221)
├── train_dino.py        treino (fine-tuning, --scratch, --init, --train-frac)
├── eval_dino.py         avaliação do DINO (zero-shot ou checkpoint)
├── eval_yolo.py         avaliação do YOLO na mesma régua (AABB)
├── compare.py           tabela e gráficos comparativos
├── plot_run.py          curvas de treino
├── predict.py           detecção em imagens, com ground truth opcional
├── common.py, dino_common.py   código compartilhado
├── dino_detector.py     módulo de inferência para a API
├── results/             JSONs de avaliação, tabela e gráficos
├── runs_dino/<run>/     history.json, args.json e curvas.png de cada treino
├── relatorio_tcc.md     relatório dos experimentos
└── INTEGRACAO_DINO.md   instruções de integração com a API
```

Não versionados (pesados ou do dataset): `data_raw/`, `data/`, `models/`, os checkpoints `best/` e `last/` de cada treino, `.venv/`.

## Como reproduzir

Ambiente testado: Ubuntu, RTX 5090, Python 3.12, `torch 2.11.0+cu128`, `transformers 5.25.1`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# dados em data_raw/images e data_raw/labels (não incluídos no repositório)
python prepare_split.py --raw data_raw --out data

# melhor treino (150 épocas; --patience 20 = 20 avaliações = 40 épocas)
python train_dino.py --prompt-set desc --epochs 150 --eval-every 2 --patience 20 \
  --lr 3e-5 --lr-backbone 1e-5 --short-edge 800 --long-edge 1333 \
  --batch 2 --accum 8 --workers 8 --save-last --out runs_dino/ft_tuned_150ep

python eval_dino.py --ckpt runs_dino/ft_tuned_150ep/best --prompt-set desc --short-edge 800 --long-edge 1333
python compare.py
python plot_run.py runs_dino/ft_tuned_150ep
```

## Modelo treinado

O checkpoint `ft_tuned_150ep/best` (~1 GB) não está no repositório. Link: _(preencher: Release, Hugging Face Hub ou Drive)_.

---

## Modelos, Pesos e Módulos Complementares

Para manter o repositório leve e compatível com os limites do GitHub, os pesos treinados e os módulos executados em nuvem (Google Colab) estão hospedados externamente:

* **Grounding DINO — Pesos Treinados (150 épocas):** [Baixar `best_150ep.tar.gz` via GitHub Releases](https://github.com/viniciusfoli/tcc/releases/tag/v1.0-best)
* **Depth Anything (Google Colab / Drive):** [Acessar pasta `Depth_Anything`](https://drive.google.com/drive/folders/1Kfan4IqWupnGaOpcBpkDRFJiZbfxybJy?usp=sharing)
* **FoundationPose (Google Colab / Drive):** [Acessar pasta `FoundationPose_Arquivos`](https://drive.google.com/drive/folders/1lXU37EEmUvhqYxxdtnm4QMQgkB-oZ0Ed?usp=sharing)
