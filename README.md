# TP2 — Transfer Learning, Data Augmentation & Explainability in Medical Imaging

Repositório modular e 100% reprodutível para o **Trabalho Prático 2** de Visão Computacional Médica, otimizado para execução nos **Notebooks do Kaggle (GPU T4 / P100)**.

## Estrutura do Repositório

```text
tp2-medical-dl/
├── configs/
│   └── default.yaml                          # Hiperparâmetros, seeds, caminhos, registro de modelos e baselines TP1
├── src/
│   ├── __init__.py                           # Carregamento de config, seeds determinísticas e info de GPU
│   ├── dataset.py                            # Auditoria de corrupção, split por paciente (StratifiedGroupKFold), DICOM/RGB 1->3 canais
│   ├── augmentations.py                      # Políticas Albumentations (none, principal, alternativa) + grade visual
│   ├── models.py                             # Wrappers timm (ConvNeXt, ViT, Swin, DINOv2), HuggingFace (RAD-DINO) e TorchXRayVision
│   ├── finetune_strategies.py                # Estratégias: const_lr, cosine_warmup, gradual_or_llrd (LP-FT / LLRD)
│   ├── train.py                              # Treino AMP FP16, AdamW, early stopping, checkpoints e predições .parquet
│   ├── evaluate_stats.py                     # Média ± DP, IC 95% Bootstrap por paciente (B=1000), DeLong, subgrupos e tabelas LaTeX
│   └── explainability.py                     # Grad-CAM++ (CNN & ViT), Integrated Gradients/Occlusion (Captum), Adebayo sanity e ROI
├── notebooks/
│   ├── 01_run_kaggle_experiments.ipynb       # Orquestrador completo no Kaggle GPU
│   └── 02_regenerate_paper_artifacts.ipynb   # Regenera TODAS as tabelas e figuras sem retreinar (< 2 min)
├── paper/
│   └── main.tex                              # Template IEEEtran (máx. 4 páginas) conectado aos artefatos gerados
├── requirements.txt
└── README.md
```

---

## 1. Configuração do Seu Desafio (`configs/default.yaml`)

Antes de executar, edite `configs/default.yaml` com os dados específicos do seu desafio:

1. **`experiment`**:
   - `challenge_name`, `modality`, `task_type` (`binary` ou `multiclass`), `num_classes` (`1` para binário com `BCEWithLogitsLoss`; `K` para multiclasse).
   - `allow_horizontal_flip`: mantenha `false` para radiografias de tórax PA/AP (preserva lateralidade/situs cardíaco); altere para `true` apenas se clinicamente válido (ex.: dermatoscopia simétrica).
   - `primary_metric`: `roc_auc`, `pr_auc`, `f1_macro` ou `qwk`.
2. **`paths` e `columns`**:
   - Caminhos em `/kaggle/input/...` para CSVs e diretórios de imagens (`.dcm`, `.png`, `.jpg`).
   - Nomes das colunas de `patient_id`, `exam_id`, `image_id`, `target` e `subgroup`.
   - Se o desafio não tiver conjunto de validação/teste oficial com rótulos públicos, mantenha `val_csv: null` (usa `StratifiedGroupKFold` por `patient_id` automaticamente) e opcionalmente defina `test_fold: 4` para separar um fold de teste independente por paciente.
3. **`tp1_baselines`**:
   - Preencha `trivial` e `classic` com os nomes e métricas exatas obtidas no TP1.

---

## 2. Instalação e Reprodução Passo a Passo

### Localmente
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### No Kaggle (GPU T4 / P100)
1. Faça upload do repositório (ou clone via Git) em `/kaggle/working/tp2-medical-dl`.
2. Abra `notebooks/01_run_kaggle_experiments.ipynb` com acelerador **GPU T4 x2** ou **GPU P100**.
3. Execute as células sequencialmente. O notebook:
   - Audita todas as imagens sem subamostragem (`outputs/logs/corrupted_files.json`, `outputs/logs/dataset_summary.json`) e cria `outputs/splits/patient_split.csv`.
   - Executa todos os blocos experimentais nas **3 seeds (`42, 123, 2026`)** com `--skip-if-exists` para retomar facilmente em caso de timeout.

---

## 3. Execução via CLI

### Gerar grade visual de Data Augmentation
```bash
python -m src.augmentations --config configs/default.yaml --policy principal --n-samples 5
```

### Rodar um experimento individual
```bash
# Bloco A: DINOv2 fine-tuned na seed 42
python -m src.train --exp A --model dinov2_base --mode finetune --strategy cosine_warmup --aug principal --seed 42

# Bloco B: Ablação LP-FT / LLRD
python -m src.train --exp B --model rad_dino --mode finetune --strategy gradual_or_llrd --aug principal --seed 42

# Bloco C: Ablação Data Augmentation
python -m src.train --exp C --model rad_dino --mode finetune --strategy cosine_warmup --aug alternativa --seed 42
```

### Gerar estatísticas, testes pareados, tabelas LaTeX e explicabilidade
```bash
python -m src.evaluate_stats --config configs/default.yaml
python -m src.explainability --config configs/default.yaml
```

---

## 4. Regeneração de Artefatos do Artigo (Sem Retreinar)

Para regenerar todas as tabelas (`.csv` e `.tex`) e figuras (`.png` e `.pdf` em 300 DPI) diretamente a partir dos pesos e `.parquet` salvos em `outputs/`, execute:

- Notebook `notebooks/02_regenerate_paper_artifacts.ipynb` (execução < 2 minutos), **ou** os comandos `src.evaluate_stats` e `src.explainability` acima.

Em seguida, compile `paper/main.tex` com `pdflatex` (ou Overleaf mantendo a pasta `outputs/` no mesmo nível de `paper/`).
