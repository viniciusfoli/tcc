# Integração do Grounding DINO (fine-tuned) na API

Instruções para quem está mexendo na API (`api-digital-twin`). O modelo é o **ft_tuned_150ep**, o melhor dos treinos do Grounding DINO.

## 1. O que levar para a API

| Item | Origem | Para quê |
|---|---|---|
| Pasta `dino_150ep/` | cópia inteira de `runs_dino/ft_tuned_150ep/best/` (~1 GB) | Pesos, configuração, tokenizer e processador do modelo treinado |
| `app/dino_detector.py` | arquivo `dino_detector.py` | Carrega o modelo e devolve as detecções no formato da API |

**Não precisa levar para a API:** `train_dino.py`, `eval_dino.py`, `eval_yolo.py`, `common.py`, `dino_common.py`, `prepare_split.py`, `compare.py`, `plot_run.py`, `download_base.py`, nem o modelo base `IDEA-Research/grounding-dino-base`. A pasta `dino_150ep/` é autossuficiente (foi salva com `save_pretrained`, incluindo o processador), então o `dino_detector.py` carrega tudo dela. Esses scripts só servem para treinar, avaliar e gerar gráficos, e ficam no projeto de pesquisa. Se alguém for refazer os treinos ou avaliações, aí sim precisa do projeto inteiro (`dino_tcc`).

A pasta do modelo pesa ~1 GB. Não coloque no git (ou use git LFS) e compartilhe por pendrive, nuvem ou rede.

## 2. Estrutura final do projeto da API

```
api-digital-twin/
├── app/
│   ├── main_aabb.py
│   └── dino_detector.py        <- novo
├── dino_150ep/                 <- novo (pasta do modelo)
├── best.pt                     <- YOLO26n-OBB
└── requirements.txt
```

## 3. Dependências e versões

O checkpoint foi salvo e testado com estas versões (RTX 5090, CUDA 12.8):

```
torch==2.11.0        (build cu128, necessário para GPUs RTX 50)
torchvision==0.26.0  (usado pelo NMS)
transformers==5.25.1
pillow<13
numpy, opencv-python, scipy, timm
```

O `requirements.txt` atual da API não fixa versões (`transformers>=4.42.0`). Recomenda-se fixar o `transformers` em 5.25.1 e testar o modelo de profundidade (Depth Anything V2) com ele, porque essa combinação não foi testada neste estudo.

## 4. Como ligar no código

O `DinoDetector.detect(frame_bgr)` devolve uma lista de dicionários com as mesmas chaves do `rodar_yolo_aabb()` da API: `classe`, `confianca`, `centro`, `dimensoes` e `caixa_aabb` (pixels, `xyxy`). Por isso o resto do pipeline (profundidade, coordenadas 3D, rótulos) não muda.

No `main_aabb.py`, para escolher o detector por variável de ambiente (útil para o estudo comparativo):

```python
# logo após os imports
DETECTOR = os.getenv("DETECTOR", "yolo")      # "yolo" ou "dino"
DINO_CONF = float(os.getenv("DINO_CONF", "0.45"))

if DETECTOR == "dino":
    from app.dino_detector import DinoDetector
    detector_dino = DinoDetector(PROJECT_DIR / "dino_150ep", conf=DINO_CONF)
```

E no começo da função `rodar_yolo_aabb`:

```python
def rodar_yolo_aabb(frame: np.ndarray):
    if DETECTOR == "dino":
        return detector_dino.detect(frame)
    ...  # código atual do YOLO
```

Subir o servidor com o DINO:

```bash
DETECTOR=dino uvicorn app.main_aabb:app --host 0.0.0.0 --port 8000
```

## 5. Teste rápido do detector (antes de ligar na API)

```bash
python -c "import cv2; from app.dino_detector import DinoDetector; d=DinoDetector('dino_150ep'); print(d.detect(cv2.imread('test_images/lab1.jpeg')))"
```

Para garantir que o modelo carrega sem internet (se a máquina da API for offline), repita com `HF_HUB_OFFLINE=1` na frente do comando.

O `dino_detector.py` reutiliza a lógica validada na avaliação do estudo (prompt, resolução, decodificação e NMS), mas o arquivo em si não foi executado com o modelo no ambiente em que foi escrito. Se der erro no primeiro teste, envie a mensagem completa.

## 6. Parâmetros usados (iguais aos da avaliação)

- Prompt (ordem das classes): `globe valve`, `large ball valve with blue lever`, `small ball valve with blue lever` -> `Globe Valve`, `Sphere Valve L`, `Sphere Valve S`.
- Resolução de entrada: lado menor 800, lado maior 1333.
- NMS com IoU 0,7, precisão fp32.
- **Limiar de confiança: 0,45** (limiar de melhor F1 do modelo: precisão 0,910, recall 0,851, F1 0,880). Os scores do DINO e do YOLO têm escalas diferentes, então cada modelo deve ser comparado no seu melhor limiar: 0,45 no DINO e 0,6 no YOLO. A API usa hoje 0,50 no YOLO.

## 7. Limitações importantes para a troca

1. **Orientação.** O `main.py` usa o ângulo do YOLO-OBB (`xywhr`) para montar o quaternion de cada válvula. O DINO só entrega caixa alinhada aos eixos, então **não serve no `main.py`**, só na variante `main_aabb.py`, que já devolve orientação neutra.
2. **Qual YOLO é a referência.** O `main_aabb.py` carrega hoje o `valvulas-seg.pt`, que é outro modelo (segmentação), não avaliado neste estudo. Os números do relatório do estudo são do `best.pt` (YOLO26n-OBB). Para um comparativo coerente na API, use o `best.pt` como referência. Como ele é OBB, o fluxo AABB precisa ler `resultado.obb` (`.xyxy`, `.conf`, `.cls`) em vez de `resultado.boxes`, que vem vazio nesse modelo.
3. **Custo.** No estudo, o DINO leva ~84 ms por imagem e ~2,2 GB de GPU, contra 5,2 ms e 88 MB do YOLO. Na API ele soma com o modelo de profundidade, então a latência final deve ser medida no endpoint completo.
4. **Thread-safety.** O detector usa um lock interno, então a chamada via `asyncio.to_thread` é segura, mas as inferências do DINO são serializadas.

## 8. Resultados de referência (221 imagens de validação, régua AABB)

| Modelo | mAP@50 | mAP@50-95 | P | R | F1 | Latência (ms) | VRAM (MB) |
|---|---|---|---|---|---|---|---|
| Grounding DINO ft_tuned_150ep | 0,923 | 0,566 | 0,910 | 0,851 | 0,880 | 84,3 | ~2199 |
| YOLO26n-OBB (best.pt) | 0,878 | 0,672 | 0,926 | 0,849 | 0,886 | 5,2 | 88 |

Em resumo: o DINO empata com o YOLO em detecção (mAP@50 e F1), é pior em precisão de caixa (mAP@50-95) e muito mais caro. O detalhamento está no `relatorio_tcc.md`.

## 9. Sugestão para o estudo comparativo dentro da API

1. Usar as mesmas imagens reais da aplicação (`test_images/` e outras) nos dois detectores, alternando com `DETECTOR=yolo` e `DETECTOR=dino`.
2. Registrar a latência do endpoint `/process_frame` inteiro, não só do detector.
3. Comparar as detecções (classes, confiança e caixas) sobre as mesmas imagens, cada modelo no seu melhor limiar.
4. Anotar também o uso de GPU com os dois modelos carregados (DINO + profundidade) e só com o YOLO.
