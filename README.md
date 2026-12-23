# DPM-Transformer: Look Mom, No Softmax! (v2)

Official implementation for **Look Mom, No Softmax! Decoupled Polynomial Mapping (DPM) in a Softmax-Free Attention-Based Transformer** (*The Toy Chest Technical Report*, v2).

- **Paper (Zenodo v2):** [10.5281/zenodo.25509764](https://doi.org/10.5281/zenodo.25509764)

## Abstract
Decoupled Polynomial Mapping (DPM) replaces the exponential Softmax operator across both self-attention and output vocabulary projection in autoregressive language Transformers, eliminating exponentials in self-attention and output projection from the forward pass. DPM applies a learnable dual-term polynomial, $a(r+\epsilon)^p + b(r+\epsilon)^z$ (with $s = r^2 + \epsilon$ and overflow-safe maximum-rescaled evaluation $s_{\max}$), allowing each layer and the output head to adapt activation scaling and steepness during training.

Evaluated end-to-end within a Pre-LN, SwiGLU, RoPE, QK-Norm Transformer on 1.05B tokens of OpenWebText, DPM outperforms matched Softmax baselines across 15L (24.9M, 3 seeds), 45L (49.0M, 3 seeds), and 12L Wide (64.3M, $12L \times 512d$), achieving 3.4280 validation loss (30.81 PPL), 37.89% next-token accuracy, and 70.55 zero-shot WikiText-103 perplexity (-6.5% vs. 75.43) at the 64.3M scale.

## Architecture Specifications (v2)
- **Backbone:** Pre-LN (RMSNorm), SwiGLU FFN, RoPE, QK-Norm
- **Context Window & Vocab:** 512 tokens; GPT-2 BPE ($V = 50,257$)
- **Self-Attention (DPA):** Dual-term polynomial on $s = r^2$ ($\epsilon = 0$, fixed effective $ar^4 + br^{12}$, causal mask before normalization)
- **Output Head (DPL):** Dual-term polynomial on $s = r^2 + \epsilon$ ($\epsilon = 10^{-6}$, fixed effective $ar^4 + br^{16}$, maximum-rescaled evaluation)
- **Training Data:** 1.05B tokens of OpenWebText (20M-token validation split), AdamW, pure NLL

## Key Results (OpenWebText, 1.05B Tokens)

### Scaling Summary (Table 1)
| Scale | Model | Params | Val Loss ↓ | Val PPL ↓ | Anisotropy ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $15L \times 256d$ (3 seeds) | Pre-LN Softmax | 24.9M | $3.6770 \pm 0.0065$ | 39.53 | $0.522 \pm 0.011$ |
| $15L \times 256d$ (3 seeds) | **DPM (End-to-End)** | 24.9M | **$3.6653 \pm 0.0065$** | **39.07** | **$0.505 \pm 0.013$** |
| $45L \times 256d$ (3 seeds) | Pre-LN Softmax | 49.0M | $3.5199 \pm 0.0053$ | 33.78 | $0.529 \pm 0.006$ |
| $45L \times 256d$ (3 seeds) | **DPM (End-to-End)** | 49.0M | **$3.5012 \pm 0.0114$** | **33.16** | **$0.506 \pm 0.006$** |
| $12L \times 512d$ (Seed 999) | Pre-LN Softmax ($\text{DO}=0.1$) | 64.3M | 3.5013 | 33.16 | 0.468 |
| $12L \times 512d$ (Seed 999) | Pre-LN Softmax ($\text{DO}=0.0$) | 64.3M | 3.4574 | 31.73 | 0.477 |
| $12L \times 512d$ (Seed 999) | **DPM (End-to-End)** | 64.3M | **3.4280** | **30.81** | 0.482 |

### 45L $2 \times 2$ Operator Ablation (Seed 999, Table 2)
| Self-Attention | Output Head | Val Loss ↓ | Val PPL ↓ | Anisotropy ↓ |
| :--- | :--- | :---: | :---: | :---: |
| Softmax | Softmax | 3.5214 | 33.83 | 0.534 |
| DPM | Softmax | 3.5597 | 35.15 | 0.500 |
| Softmax | DPM | 3.5155 | 33.63 | 0.500 |
| **DPM** | **DPM** | **3.5123** | **33.53** | 0.509 |

### 64.3M Diagnostics: OWT Acc, WikiText-103 Zero-Shot & HellaSwag (Seed 999, Table 3)
| Metric | Pre-LN Softmax ($\text{DO}=0.0$) | DPM | Delta |
| :--- | :---: | :---: | :---: |
| OWT Next-Token Accuracy (%) ↑ | 37.74 | **37.89** | +0.15 |
| WikiText-103 Zero-Shot NLL ↓ | 4.3233 | **4.2563** | -0.0670 |
| WikiText-103 Zero-Shot PPL ↓ | 75.43 | **70.55** | -4.88 (-6.5%) |
| WikiText-103 Zero-Shot Acc (%) ↑ | **31.05** | 30.83 | -0.22 |
| HellaSwag Zero-Shot Acc (%) ↑ | 25.71 | **25.88** | +0.17 |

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
# 15L x 256d (24.9M) — run across seeds 42, 105, 999
python train.py --scale 15l --attn dpm --loss dpm --seed 999
python train.py --scale 15l --attn softmax --loss softmax --seed 999

# 45L x 256d (49.0M) — run across seeds 42, 105, 999
python train.py --scale 45l --attn dpm --loss dpm --seed 999
python train.py --scale 45l --attn softmax --loss softmax --seed 999

# 12L x 512d (64.3M Wide)
python train.py --scale 12l_wide --attn dpm --loss dpm --seed 999
python train.py --scale 12l_wide --attn softmax --loss softmax --attn_dropout 0.0 --seed 999
```

### Table 2: 45-Layer $2 \times 2$ Operator Co-Design Ablation

```bash
python train.py --scale 45l --attn dpm --loss softmax --seed 999
python train.py --scale 45l --attn softmax --loss dpm --seed 999
```

## License

**Commercial and Non-Commercial Research & Development License**  
Copyright (c), 2026, Anthony Luke Simon. All rights reserved.

You are free to use the software to engage in all forms of Research and Development, commercial and non-commercial, including for academic and non-profit purposes and internal commercial purposes ("Purposes"). Purposes does not include commercial exploitation. Licensor hereby grants to the Licensee a worldwide, non-exclusive, non-transferable, royalty-free, revocable license to reproduce, modify, create derivative works from, and use the Software for the Purposes. No other purposes are permitted. To the extent patent rights exist or are obtained, no patent rights are granted beyond the Purposes.

Disclaimer of Warranty: THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE LICENSOR BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

This License and the rights granted hereunder will terminate automatically if the Licensee fails to comply with any terms herein.
