# Detecção de válvulas industriais: Grounding DINO contra YOLO26n-OBB

Relatório técnico dos experimentos, 5 de dezembro de 2026

## 1. Resumo

O trabalho compara dois detectores em três classes de válvulas industriais (Globe Valve, Sphere Valve L e Sphere Valve S): o **YOLO26n-OBB** (2,6 M de parâmetros), detector compacto treinado por fine-tuning, e o **Grounding DINO base** (232,3 M de parâmetros), modelo fundacional multimodal com pré-treino público, avaliado em zero-shot, treinado do zero e ajustado por fine-tuning.

Principais resultados, todos na mesma validação de 221 imagens:

- Sem treino, o Grounding DINO fica em mAP@50 de 0,09 a 0,12. Treinado do zero (30% dos dados, 18 épocas), não aprendeu nada (mAP@50 ≈ 0).
- Com fine-tuning conservador, chega a mAP@50 ≈ 0,50. Com fine-tuning calibrado (LR 3e-5, resolução 800x1333), chega a **mAP@50 de 0,91 a 0,92**, acima do YOLO (0,878) por uma margem pequena.
- No **mAP@50-95** o YOLO vence com folga: 0,672 contra 0,56 a 0,57 do DINO. P, R e F1 ficam praticamente empatados (F1 de 0,886 contra 0,88).
- O YOLO é cerca de **16 vezes mais rápido** (5,2 ms contra ~84 ms por imagem) e usa cerca de **25 vezes menos memória de GPU** (88 MB contra ~2,2 GB).
- Treinar por 60, 100 ou 150 épocas dá o mesmo resultado dentro do ruído: o ganho do fine-tuning satura em torno da época 18 a 50.

**Conclusão em uma frase:** o Grounding DINO calibrado detecta tão bem quanto o YOLO com IoU de 0,5, mas posiciona as caixas com menos precisão e custa muito mais; para este problema (3 classes fixas e dataset rotulado), o YOLO é a escolha prática.

## 2. Dados e protocolo de avaliação

- **Dataset:** 1225 imagens, das quais 1101 têm label. As 124 sem label foram ignoradas.
- **Divisão:** 80/20 com seed 42, resultando em **880 imagens de treino e 221 de validação**. A validação é a mesma para todos os modelos.
- **Labels:** originalmente em OBB (caixa rotacionada). Para avaliar os dois modelos na mesma régua, o rótulo e a predição do YOLO viram **AABB** (o retângulo alinhado aos eixos que envolve o polígono). O Grounding DINO prediz AABB diretamente.
- **Métricas:** mAP@50, mAP@50-95, precisão, recall e F1 (no limiar de confiança que maximiza o F1), latência média por imagem, FPS, memória de pico da GPU e número de parâmetros.
- **Ambiente:** Ubuntu, GPU RTX 5090 (32 GB), Python 3.12, PyTorch 2.11 com CUDA 12.8, transformers 5.25. Latência, FPS e VRAM dos dois modelos foram medidos na mesma GPU.

## 3. Modelos comparados

**Grounding DINO base** (IDEA-Research). Detector baseado em Transformers, com Swin-B na parte visual e BERT na parte de texto. Foi pré-treinado pelos autores em dados públicos em larga escala, associando frases em inglês a regiões da imagem, e os **pesos são abertos** (`IDEA-Research/grounding-dino-base`). Por isso o ponto de partida é reproduzível e o modelo já entende conceitos como "valve", "blue", "lever", "large" e "small" antes de ver o dataset. A detecção é guiada por um prompt. Foram testados dois:

- `raw`: "globe valve . sphere valve l . sphere valve s ."
- `desc`: "globe valve . large ball valve with blue lever . small ball valve with blue lever ." (usado em todos os treinos)

**YOLO26n-OBB.** Detector convolucional compacto, treinado pelo colega no mesmo dataset: imagem de 1024 px, batch 16, paciência de 30 épocas, por fine-tuning a partir dos pesos pré-treinados da Ultralytics (conforme informado pelo colega).

## 4. Experimentos realizados

| Experimento | O que foi feito |
|---|---|
| Zero-shot [raw] e [desc] | Grounding DINO pré-treinado, sem treino, resolução 800x1333 |
| scratch_red30_colab | Pesos aleatórios, 30% dos dados, LR 1e-4. Parou na época 18 de 60 (Colab) |
| ft30_parcial | Fine-tuning conservador no Colab, cortado na época 19 |
| ft_full | Fine-tuning conservador: 30 épocas, LR 1e-5 (backbone 1e-6), paciência de 5 avaliações, resolução 640x1138, 100% dos dados |
| ft_full @800 | O mesmo checkpoint do ft_full, avaliado em 800x1333 (controle de resolução) |
| ft_tuned_60ep | Fine-tuning calibrado: 60 épocas, LR 3e-5 (backbone 1e-5), paciência de 10 avaliações (20 épocas), resolução 800x1333 |
| ft_tuned_100ep | Mesmo ajuste, 100 épocas, paciência de 20 épocas. Parou na época 70 (melhor na 50), 120 min |
| ft_tuned_150ep | Mesmo ajuste, 150 épocas, paciência de 40 épocas (20 avaliações). Parou na época 94 (melhor na 54), 161 min |

**Configuração comum dos fine-tunings:** AdamW com weight decay de 1e-4, scheduler cosine com 5% de warmup, batch efetivo de 16 (batch 2 com acúmulo de 8), precisão mista (fp16), clip de gradiente em 0,1, augmentations de flip horizontal (p = 0,5) e color jitter, encoder de texto congelado, cerca de 95 s por época na RTX 5090.

Observação metodológica: a paciência do script conta **avaliações**, e a validação roda a cada 2 épocas. Por isso `--patience 10` equivale a 20 épocas e `--patience 20` equivale a 40 épocas.

## 5. Resultados

### 5.1 Tabela geral (221 imagens de validação)

| Modelo | mAP@50 | mAP@50-95 | P | R | F1 | Lat. (ms) | VRAM (MB) |
|---|---|---|---|---|---|---|---|
| DINO zero-shot [raw] | 0,086 | 0,043 | 0,100 | 0,081 | 0,089 | 87,1 | 2191 |
| DINO zero-shot [desc] | 0,120 | 0,061 | 0,185 | 0,245 | 0,211 | 87,6 | 2199 |
| DINO scratch (Colab, ep. 18) | 0,000 | 0,000 | 0,013 | 0,001 | 0,002 | 72,6 | 1847 |
| DINO ft30_parcial | 0,514 | 0,292 | 0,440 | 0,579 | 0,500 | 73,4 | 1847 |
| DINO ft_full (640x1138) | 0,495 | 0,282 | 0,410 | 0,607 | 0,489 | 70,3 | 1847 |
| DINO ft_full @800x1333 | 0,493 | 0,278 | 0,415 | 0,590 | 0,487 | 84,4 | 2199 |
| DINO ft_tuned_60ep | 0,921 | 0,563 | 0,925 | 0,834 | 0,877 | 83,5 | 2199 |
| DINO ft_tuned_100ep | 0,909 | 0,558 | 0,896 | 0,857 | 0,876 | 84,1 | 2199 |
| DINO ft_tuned_150ep | 0,923 | 0,566 | * | * | 0,880 | 84,3 | ~2199 |
| **YOLO26n-OBB** | 0,878 | **0,672** | 0,926 | 0,849 | 0,886 | **5,2** | **88** |

\* Precisão e recall do ft_tuned_150ep estão em `results/dino_ft_tuned_150ep.json`.

Parâmetros: 232,3 M (DINO) contra 2,6 M (YOLO). FPS: ~12 (DINO calibrado) contra 190,5 (YOLO).

### 5.2 mAP@50-95 por classe

| Modelo | Globe Valve | Sphere Valve L | Sphere Valve S |
|---|---|---|---|
| DINO zero-shot [raw] | 0,125 | 0,001 | 0,002 |
| DINO zero-shot [desc] | 0,042 | 0,032 | 0,109 |
| DINO ft_full | 0,405 | 0,257 | 0,183 |
| DINO ft_full @800 | 0,396 | 0,251 | 0,185 |
| DINO ft_tuned_60ep | 0,607 | 0,616 | 0,467 |
| DINO ft_tuned_100ep | 0,602 | 0,603 | 0,469 |
| DINO ft_tuned_150ep | ≈ 0,60 | ≈ 0,61 | ≈ 0,49 |
| **YOLO26n-OBB** | 0,552 | **0,768** | **0,696** |

Os valores do ft_tuned_150ep foram lidos do gráfico e são aproximados. Os exatos estão no JSON.

### 5.3 Curvas de treino

Nos três treinos calibrados, a loss cai de ~93 mil para ~20 até a época 14 a 16 e depois só desce lentamente (para 12 a 14). O mAP@50 sobe até ~0,90 por volta da época 14 a 18 e daí em diante oscila entre 0,89 e 0,925. O mAP@50-95 estabiliza em 0,53 a 0,57. O melhor checkpoint apareceu perto da época 50 nas três execuções (46, 50 e 54), qualquer que fosse a duração do scheduler. A validação oscila cerca de ±0,01 entre avaliações consecutivas, o que define o ruído a considerar na leitura das diferenças.

## 6. Análise

**1. O pré-treino do Grounding DINO é o que torna o treino viável.** Os mesmos pesos pré-treinados dão mAP@50 de 0,12 sem treino e ~0,92 depois do fine-tuning. Já com pesos aleatórios (scratch, 30% dos dados, 18 de 60 épocas) o resultado ficou em ~0. Esse experimento ficou inacabado, então a leitura prudente é que o modelo não convergiu nas condições testadas, e não que isso seja impossível.

**2. O prompt importa no zero-shot.** Com nomes técnicos (`raw`), o modelo não entende "sphere valve l/s" e só acerta a Globe Valve. Com descrição visual (`desc`), o F1 sobe de 0,089 para 0,211. Mesmo assim, o zero-shot é insuficiente para uso real.

**3. A resolução não explica o salto do fine-tuning.** O ft_full avaliado em 800x1333 deu 0,493 de mAP@50 contra 0,495 em 640x1138. Como o ft_tuned_* mudou várias coisas ao mesmo tempo (LR, épocas, paciência e resolução), o controle mostra que a resolução, isolada, não contribuiu. O salto de ~0,50 para ~0,92 veio do LR maior, do treino mais longo e/ou da paciência maior. Os experimentos não separam qual desses pesou.

**4. O orçamento de treino saturou.** Os treinos de 60, 100 e 150 épocas ficaram em mAP@50 de 0,921, 0,909 e 0,923, em mAP@50-95 de 0,563, 0,558 e 0,566 e em F1 de 0,877, 0,876 e 0,880. As diferenças (até 0,014) estão dentro do ruído da validação. Mais épocas, e portanto mais tolerância, não melhoram o modelo.

**5. Comparação com o YOLO.**

- *mAP@50 e F1:* o DINO calibrado fica em 0,91 a 0,92 contra 0,878 do YOLO (diferença de +0,03 a +0,045). Com 221 imagens e uma rodada por configuração, essa vantagem é pequena e não deve ser tratada como definitiva. F1 e precisão/recall são praticamente empate.
- *mAP@50-95:* o YOLO fica 0,11 à frente (0,672 contra 0,56 a 0,57). O DINO acha as válvulas, mas as caixas são menos justas, e a diferença cresce nos limiares altos de IoU.
- *Por classe:* o DINO supera o YOLO só na Globe Valve (≈0,60 contra 0,552). O YOLO vence nas duas esferas, com a maior lacuna na Sphere Valve S (0,696 contra ≈0,47 a 0,49).
- *Custo:* o YOLO roda a ~190 FPS (5,2 ms) com 88 MB de VRAM, contra ~12 FPS (~84 ms) e ~2,2 GB do DINO, com 2,6 M contra 232 M de parâmetros.

Hipóteses para a lacuna do mAP@50-95, **não testadas** neste trabalho: o YOLO é treinado com rótulos rotacionados (OBB), e a caixa alinhada derivada de uma caixa rotacionada é mais consistente do que a regressão direta de uma AABB sobre válvulas inclinadas; a perda de regressão de caixas e as augmentations do YOLO (como mosaic) são mais fortes do que o flip e o color jitter usados no DINO; a Sphere Valve S, menor, pode se beneficiar mais da resolução e das características do YOLO.

## 7. Conclusão

1. O Grounding DINO base, mesmo com pré-treino público em larga escala, **não resolve o problema sem treino específico** (mAP@50 máximo de 0,12 em zero-shot).
2. Com **fine-tuning calibrado** (LR 3e-5 e 1e-5, 800x1333, paciência alta), chega a um desempenho de detecção **comparável ao do YOLO26n-OBB**: ligeiramente acima em mAP@50, empate em F1, mas claramente abaixo em mAP@50-95 (≈0,57 contra 0,672).
3. O resultado é **estável**: 60, 100 e 150 épocas convergem para o mesmo patamar, o que sugere que o limite vem do modelo e dos dados, não do tempo de treino.
4. O YOLO é **muito mais eficiente** (≈16x mais rápido, ≈25x menos memória, ≈88x menos parâmetros) e mais preciso na localização. Para um sistema com três classes fixas e dados rotulados disponíveis, é a escolha mais adequada.
5. O Grounding DINO continua útil quando se precisa de **detecção guiada por texto**, de novas classes sem retreinar ou de um primeiro resultado sem rótulos. Porém, nesse caso, o desempenho sem treino é baixo, e o ganho exige fine-tuning e custo computacional alto.

## 8. Limitações e pontos a confirmar

- **A validação foi usada para escolher o melhor checkpoint e para ajustar hiperparâmetros** do DINO, o que infla um pouco seus números. O ideal seria um conjunto de teste que nenhuma decisão tenha visto.
- **Uma rodada por configuração**, sem repetição com outras sementes. Diferenças abaixo de ~0,02 devem ser lidas como empate.
- **Várias mudanças simultâneas** entre o ft_full e o ft_tuned (LR, épocas, paciência, resolução). Só a resolução foi isolada.
- **Avaliação em AABB** para os dois modelos. A explicação por rótulos OBB é hipótese.
- **Esforço de ajuste desigual:** o DINO teve várias rodadas de ajuste de hiperparâmetros e augmentations mais simples.
- **Scratch inacabado** (época 18 de 60, 30% dos dados) e **ft30_parcial** cortado na época 19.
- **Detalhes do treino do YOLO a confirmar com o colega:** o checkpoint registra 300 épocas configuradas (o número de épocas efetivamente rodadas depende do early stopping) e é preciso confirmar que o treino usou a mesma divisão de 880/221 imagens. Se a divisão for diferente, parte da validação pode ter sido vista no treino do YOLO.

## 9. Reprodutibilidade

- Código: `prepare_split.py` (divisão), `train_dino.py` (treino), `eval_dino.py` e `eval_yolo.py` (avaliação), `compare.py` e `plot_run.py` (tabelas e gráficos).
- Treino do melhor modelo calibrado (150 épocas):

```bash
python train_dino.py --prompt-set desc --epochs 150 --eval-every 2 --patience 20 \
  --lr 3e-5 --lr-backbone 1e-5 --short-edge 800 --long-edge 1333 \
  --batch 2 --accum 8 --workers 8 --save-last --out runs_dino/ft_tuned_150ep
```

- Avaliação:

```bash
python eval_dino.py --ckpt runs_dino/ft_tuned_150ep/best --prompt-set desc \
  --short-edge 800 --long-edge 1333
```

- Artefatos: `results/*.json` (um por avaliação), `results/comparativo.png/.md/.csv`, `results/comparativo_por_classe.png`, `results/curvas_60_100_150.png`, `runs_dino/<run>/history.json` e `args.json`. Há um backup em `backup_20261204_2010/`.

## 10. Próximos passos sugeridos

1. Confirmar com o colega as épocas efetivas e a divisão de dados do YOLO, e arquivar o `args.yaml` e o `results.csv` do treino.
2. Reservar um conjunto de teste que nenhuma decisão tenha visto e reavaliar os melhores modelos nele.
3. Repetir o melhor DINO e o YOLO com 3 sementes para estimar a variância.
4. Testar as hipóteses da lacuna no mAP@50-95: augmentations mais fortes no DINO, rótulos OBB ou cantos no treino, e resolução maior para a Sphere Valve S.
