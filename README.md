# DPM Language Transformer (v2)

Official implementation of **Look Mom, No Softmax! Decoupled Polynomial Mapping (DPM) in a Softmax-Free Attention-Based Transformer** (The Toy Chest Technical Report, v2).

* **Paper (Zenodo v2):** [Insert Zenodo DOI / Link]

## Installation
```bash
pip install -r requirements.txt
```

## Data Preparation
Generate the GPT-2 BPE tokenized OpenWebText binary files (`owt_train.bin` and `owt_val.bin`, `uint16`) in `./data/`:
```bash
python prepare_data.py --out_dir ./data
```
*(Streams directly from Hugging Face and writes 1.05B training tokens and 20M validation tokens by default.)*

## Reproducing Paper Results (OpenWebText, 1.05B Tokens)

### Table 1: Depth & Width Scaling
```bash
# 15L x 256d (24.9M) - run across seeds 42, 105, 999
python train.py --scale 15l --attn dpm --loss dpm --seed 999
python train.py --scale 15l --attn softmax --loss softmax --seed 999

# 45L x 256d (49.0M) - run across seeds 42, 105, 999
python train.py --scale 45l --attn dpm --loss dpm --seed 999
python train.py --scale 45l --attn softmax --loss softmax --seed 999

# 12L x 512d (64.3M Wide)
python train.py --scale 12l_wide --attn dpm --loss dpm --seed 999
python train.py --scale 12l_wide --attn softmax --loss softmax --attn_dropout 0.0 --seed 999
```

### Table 2: 45-Layer 2×2 Operator Co-Design Ablation
```bash
python train.py --scale 45l --attn dpm --loss softmax --seed 999
python train.py --scale 45l --attn softmax --loss dpm --seed 999
```