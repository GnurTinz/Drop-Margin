# DropMargin

**DropMargin** is a zero-hyperparameter, closed-loop active learning query strategy for frozen vision foundation models (e.g., DINOv2, OpenCLIP). It analytically computes the dropout-induced margin distribution of a linear classification head in two matrix multiplications, estimates the fraction of unlabeled samples in the disagreement region via a Bonferroni normal bound, and dynamically schedules the diversity candidate pool size for K-Means batch selection.

## Method Overview

Given frozen feature embeddings $x \in \mathbb{R}^d$, a linear classifier with weights $W \in \mathbb{R}^{C \times d}$ and bias $b \in \mathbb{R}^C$ trained with input dropout rate $p$, and unlabeled pool $\mathcal{U}_t$ at round $t$:

1. **Exact Analytical Margin Score (2 Matmuls, 0 Monte Carlo Passes):**
   - Expected logits: $\mu = xW^\top + b$
   - Logit variance under feature dropout: $\sigma^2 = \frac{p}{1-p}(x \odot x)(W \odot W)^\top$
   - For the top-2 predicted classes $(c_1, c_2)$ of each $x \in \mathcal{U}_t$, the standard-error-scaled margin score is:
     $$\varepsilon(x) = \frac{\mu_{c_1}(x) - \mu_{c_2}(x)}{\sqrt{\sigma_{c_1}^2(x) + \sigma_{c_2}^2(x) + \delta}}$$

2. **Bonferroni Disagreement Fraction:**
   $$z_0 = \Phi^{-1}\!\left(1 - \frac{1}{2C}\right), \qquad \hat{\rho}_t = \frac{1}{|\mathcal{U}_t|} \sum_{x \in \mathcal{U}_t} \mathbb{I}\!\left[\varepsilon(x) < z_0\right]$$

3. **Closed-Loop Candidate Pool Sizing & Batch Selection:**
   $$M_t = \left\lceil B + \hat{\rho}_t \cdot \min\!\left(1, \sqrt{\frac{B}{|\mathcal{D}_l^{(t)}|}}\right) \cdot \left(|\mathcal{U}_t| - B\right) \right\rceil$$
   Select the top-$M_t$ lowest-$\varepsilon(x)$ candidates and run K-Means (`B` clusters) in the frozen embedding space, picking the sample closest to each centroid. Setting `query_strategy.params.topk=true` runs the pure uncertainty ablation (top-$B$ selection without K-Means).

## Repository Structure

```text
.
├── ALFM/
│   ├── feature_extraction.py       # Frozen foundation-model feature extraction entrypoint
│   ├── al_train.py                 # Active learning training & evaluation entrypoint
│   ├── plot_results.py             # Result plotting utility
│   ├── .env.example                # Environment path template
│   ├── conf/                       # Hydra configs (datasets, models, strategies, classifiers)
│   │   └── query_strategy/
│   │       └── drop_margin.yaml    # Canonical DropMargin config
│   └── src/
│       ├── classifiers/            # Linear classifier & residual adapter
│       ├── clustering/             # FAISS / PyTorch GPU K-Means implementations
│       ├── datasets/               # Dataset wrappers (including HAM10000 lesion-level split)
│       ├── init_strategies/        # random_init, centroid_init, probcover_init, typiclust_init
│       ├── models/                 # Frozen DINOv2 & OpenCLIP feature extractors
│       ├── query_strategies/
│       │   └── drop_margin.py      # DropMargin implementation
│       └── run/                    # Feature extraction & AL execution loops
├── env.yml                         # Conda environment specification
└── pyproject.toml                  # Formatting & type-checking config
```

## Installation

1. **Create and activate the Conda environment:**
   ```bash
   conda env create -f env.yml
   conda activate alfm_env
   ```

2. **Configure local paths:**
   Copy `ALFM/.env.example` to `.env` in the repository root and update the directories for your machine:
   ```bash
   cp ALFM/.env.example .env
   ```
   ```ini
   DATASET_DIR="./datasets"
   MODEL_CACHE_DIR="./models"
   FEATURE_CACHE_DIR="./features"
   LOG_DIR="./ALFM/logs"
   ```

## Usage

Run all commands from the repository root.

### 1. Extract Frozen Foundation-Model Features
```bash
python -m ALFM.feature_extraction dataset=food101 model=dino_vit_B14
```

### 2. Run DropMargin (Single Seed)
```bash
python -m ALFM.al_train \
  dataset=food101 \
  model=dino_vit_B14 \
  query_strategy=drop_margin \
  classifier.params.dropout_p=0.5 \
  seed=1
```

### 3. Multi-Seed Sweep & Ablations
- **Multi-seed benchmark:**
  ```bash
  python -m ALFM.al_train -m \
    dataset=food101,cifar100,aircraft,dtd,pets,ham10000 \
    model=dino_vit_B14 \
    query_strategy=drop_margin \
    classifier.params.dropout_p=0.5 \
    seed=1,10,100
  ```
- **Pure uncertainty Top-K ablation (no K-Means):**
  ```bash
  python -m ALFM.al_train \
    dataset=food101 \
    model=dino_vit_B14 \
    query_strategy=drop_margin \
    query_strategy.params.topk=true \
    classifier.params.dropout_p=0.5 \
    seed=1
  ```
- **Centroid initialization:**
  ```bash
  python -m ALFM.al_train \
    dataset=food101 \
    model=dino_vit_B14 \
    query_strategy=drop_margin \
    init_strategy=centroid_init \
    classifier.params.dropout_p=0.5 \
    seed=1
  ```
- **Baselines:** Replace `query_strategy=drop_margin` with `drop_query`, `alfamix`, `uherding`, `badge`, `margins`, `random`, etc.

### Supported Backbones & Core Benchmark Datasets
- **Backbones:** `dino_vit_S14`, `dino_vit_B14`, `dino_vit_L14`, `dino_vit_g14`, `openclip_vit_B16`, `openclip_vit_L14`, `openclip_vit_H14`, `openclip_vit_g14`
- **Datasets:** `food101`, `cifar100`, `aircraft`, `dtd`, `pets`, `ham10000` (plus additional vision/medical configs in `ALFM/conf/dataset/`)

## Benchmark Summary

Evaluated across **24 settings** (4 backbones: `DINOv2-ViT-B/14`, `DINOv2-ViT-L/14`, `OpenCLIP-ViT-B/16`, `OpenCLIP-ViT-L/14` × 6 datasets: `Food-101`, `CIFAR-100`, `FGVC-Aircraft`, `DTD`, `Oxford-IIIT Pets`, `HAM10000`; 3 seeds, 20 rounds, `dropout_p=0.5`):

| Strategy | Mean AULC (`random_init`) | Final Acc (`random_init`) | Mean AULC (`centroid_init`) | Final Acc (`centroid_init`) | Query Latency (Tesla T4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DropMargin (Ours)** | **73.17%** | **80.26%** | **73.83%** | 80.19% | **0.487 s/round** |
| DropQuery | 73.04% | 80.06% | 73.72% | 79.94% | 0.719 s/round (1.48× slower) |
| ALFA-Mix | 72.87% | 80.23% | 73.59% | 80.09% | 1.360 s/round (2.79× slower) |
| UHerding | 72.64% | 79.33% | 73.46% | 79.49% | 5.837 s/round (11.99× slower) |
| BADGE | 71.67% | 80.01% | 73.13% | 80.03% | 0.399 s/round |
| Margins | 71.65% | 80.21% | 72.95% | **80.32%** | 0.213 s/round |
| Random | 69.13% | 77.48% | 70.73% | 77.14% | 0.001 s/round |
