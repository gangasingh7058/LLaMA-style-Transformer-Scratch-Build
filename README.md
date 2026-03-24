# OLLama — LLaMA-Style Transformer from Scratch

A from-scratch implementation of a **LLaMA-style Transformer** language model in PyTorch, featuring Rotary Positional Embeddings (RoPE), RMSNorm, Grouped-Query Attention (GQA), SwiGLU feed-forward networks, and KV-cache inference.

Trained on the **Shakespeare corpus** using a GPT-2 BPE tokenizer (`tiktoken`), with support for WikiText datasets.

---

## Key Features

| Feature | Details |
|---|---|
| **Architecture** | Decoder-only Transformer (LLaMA-style) |
| **Positional Encoding** | Rotary Position Embeddings (RoPE) |
| **Normalization** | RMSNorm (pre-norm) |
| **Attention** | Grouped-Query Attention (GQA) with KV-cache |
| **Feed-Forward** | SwiGLU activation |
| **Tokenizer** | GPT-2 BPE via `tiktoken` (50,257 vocab) |
| **Training Data** | Shakespeare corpus, WikiText-2/103 |

---

## 📁 Project Structure

```
OLLama/
├── src/                        # Main source code
│   ├── model_args.py           # Model hyperparameters (dataclass)
│   ├── model_components.py     # RoPE, RMSNorm, SelfAttention, FeedForward
│   ├── model.py                # EncoderBlock & Transformer model
│   ├── dataset.py              # Shakespeare dataset loader (tiktoken BPE)
│   ├── train.py                # Training loop with checkpointing & plots
│   ├── inference.py            # LLaMA-2 checkpoint inference (SentencePiece)
│   ├── inference_shakesPear.py # Inference for custom-trained Shakespeare model
│   ├── download.sh             # Dataset download script
│   └── temp.py                 # Scratch/temporary script
│
├── Datasets/                   # Training data
│   ├── Shakespear_Dataset/     # Shakespeare corpus (~1.1 MB)
│   │   └── Shakes_Pear.txt
│   ├── wikitext-103/           # WikiText-103 (tokenized)
│   ├── wikitext-103-raw/       # WikiText-103 (raw text)
│   ├── wikitext-2/             # WikiText-2 (tokenized)
│   └── wikitext-2-raw/         # WikiText-2 (raw text)
│
├── checkpoints/                # Saved model weights (generated)
│   └── plots/                  # Training loss plots (generated)
│
├── README.md
└── .gitignore
```

---

## Model Architecture

The model follows the **LLaMA** design:

```
Input Tokens
    │
    ▼
Token Embedding
    │
    ▼
┌──────────────────────┐
│   Encoder Block (×N) │
│  ┌─────────────────┐ │
│  │ RMSNorm         │ │
│  │ Self-Attention   │ │  ← RoPE + GQA + KV Cache
│  │ + Residual       │ │
│  ├─────────────────┤ │
│  │ RMSNorm         │ │
│  │ FeedForward      │ │  ← SwiGLU
│  │ + Residual       │ │
│  └─────────────────┘ │
└──────────────────────┘
    │
    ▼
RMSNorm → Linear → Logits
```

### Default Hyperparameters

| Parameter | Value |
|---|---|
| `dim` | 256 |
| `n_layers` | 4 |
| `n_heads` | 4 |
| `n_kv_heads` | 2 |
| `max_seq_len` | 128 |
| `vocab_size` | 50,257 (GPT-2) |

---

## Getting Started

### Prerequisites

```bash
pip install torch tiktoken tqdm matplotlib sentencepiece
```

### Training

```bash
cd src
python train.py
```

Training runs for **20 epochs** with:
- AdamW optimizer (`lr=3e-4`, `weight_decay=0.01`)
- Gradient clipping (`max_norm=1.0`)
- Checkpoints saved every 2 epochs to `../checkpoints/`
- Loss plots auto-generated in `../checkpoints/plots/`

### Inference (Custom-Trained Model)

```bash
cd src
python inference_shakesPear.py
```

Generates Shakespeare-style text from a prompt using KV-cache for efficient autoregressive decoding.

### Inference (LLaMA-2 Weights)

```bash
cd src
python inference.py
```

> **Note:** Requires LLaMA-2 checkpoint files and a SentencePiece tokenizer model.

---

## Training Output

During training, the following are generated in `checkpoints/`:

- `model_epoch_N.pt` — Periodic checkpoints
- `model_best.pt` — Best model (lowest loss)
- `model_final.pt` — Final epoch model
- `plots/loss_epoch_N.png` — Per-epoch loss distribution & curve
- `plots/loss_history.png` — Cumulative loss over epochs

---

## Tech Stack

- **PyTorch** — Model, training, and inference
- **tiktoken** — GPT-2 BPE tokenization
- **SentencePiece** — LLaMA-2 tokenization (inference only)
- **Matplotlib** — Training visualization
- **tqdm** — Progress bars

---

## License

This project is for educational and research purposes.
