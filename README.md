# Tiny GPT Real Estate Language Model

## Overview
This project implements a small GPT-style language model trained on real estate property descriptions. The model learns to predict property sales prices and generate realistic real estate text.

**Dataset**: Real estate properties with descriptions, features, and sale prices.
**Objective**: Train a transformer-based language model from scratch and evaluate text generation quality.

---

## Architecture

The Tiny GPT model is built from scratch based on transformer principles from "Attention Is All You Need" (Vaswani et al. 2017).

### Components
- **ByteTokenizer**: Simple byte-level tokenizer (vocab size = 256, no external files needed)
- **Positional Embeddings**: Learnable position-dependent embeddings
- **Multi-Head Self-Attention**: With causal masking to prevent attending to future tokens
- **Feed-Forward Networks**: 2-layer MLPs with GELU activation
- **Transformer Blocks**: Residual connections with layer normalization
- **Language Modeling Head**: Linear layer mapping embeddings to vocabulary

### Configuration
Default training configuration:
- Embedding dimension: 128
- Number of layers: 4
- Number of attention heads: 4
- Block size (context length): 256 tokens
- Dropout: 0.1

---

## Setup & Installation

### 1. Create Virtual Environment

**Windows (cmd):**
```cmd
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux (bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Requirements:**
- `torch` >= 1.9.0 (CPU or GPU)
- `numpy`
- `tqdm`
- `pandas`

### 3. Prepare Data

The script automatically loads `train_prompts.jsonl` (already in the repo). No additional data preparation needed.

---

## Training

### Quick Smoke Test (Verify Setup)

Run a quick 1-epoch test to verify everything works:

```bash
python train.py --quick
```

**Expected output:**
- Logs showing dataset loading, model creation
- Training progress with loss values
- Creates `checkpoints/` directory with checkpoint file
- Should complete in 5-10 minutes on CPU

### Full Training (3-10 epochs)

Train for multiple epochs (takes longer on CPU):

**CPU (expect several hours):**
```bash
python train.py --epochs 3 --batch_size 8 --log_interval 5
```

**GPU (Recommended - much faster):**
```bash
python train.py --epochs 10 --batch_size 32 --log_interval 10 --save_every 2
```

### Training Arguments

```bash
python train.py --help
```

Key arguments:
- `--epochs`: Number of training epochs (default: 3)
- `--batch_size`: Batch size (default: 16; higher on GPU)
- `--n_embd`: Embedding dimension (default: 128)
- `--n_layer`: Number of transformer blocks (default: 4)
- `--n_head`: Number of attention heads (default: 4)
- `--block_size`: Max sequence length (default: 256)
- `--lr`: Learning rate (default: 0.001)
- `--log_interval`: Log every N batches (default: 10)
- `--save_every`: Save checkpoint every N epochs (default: 1)
- `--quick`: Run 1 epoch smoke test

### Training Output

After training, you'll have:
- `checkpoints/ckpt_epoch_N.pt`: Model checkpoints
- `checkpoints/training_log.json`: Training/validation losses and perplexities

Example log entry:
```
Epoch 1/3 | Train Loss: 4.2341 | Val Loss: 4.1230 | Val Perplexity: 61.65
```

---

## Evaluation & Generation

Generate text samples and compute perplexity:

```bash
python eval.py --checkpoint checkpoints/ckpt_epoch_1.pt --num_samples 5 --max_tokens 100
```

### Evaluation Arguments

```bash
python eval.py --help
```

Key arguments:
- `--checkpoint`: Path to checkpoint file (required)
- `--num_samples`: Number of text samples to generate (default: 5)
- `--max_tokens`: Tokens to generate per sample (default: 100)
- `--output`: Output file for samples (default: `generated_samples.txt`)

### Evaluation Output

Creates two files:
- `generated_samples.txt`: Human-readable samples with metadata
- `generated_samples.json`: Structured JSON with all metrics

**Example metrics:**
```
Validation Loss: 3.8562
Validation Perplexity: 47.32
```

---

## Expected Results

### Training (3 epochs on CPU)
- **Wall time**: 2-6 hours (depends on CPU)
- **Final validation perplexity**: 50-80 (lower is better)
- **Loss curve**: Should decrease over epochs

### Training (10 epochs on GPU)
- **Wall time**: 30-60 minutes
- **Final validation perplexity**: 30-50
- **Checkpoint sizes**: ~2-3 MB per checkpoint

### Generated Text Quality

The model learns to generate plausible real estate descriptions with:
- Realistic property features (neighborhoods, square footage, bedrooms)
- Price formats and value ranges
- Structural coherence

Example output:
```
Prompt: "How much does this house sell for"
Generated: "How much does this house sell for to the nearest dollar?

Neighborhood: CollgCr
LotArea: 9250
OverallQual: 7
YearBuilt: 2003
[...more features...]
Sale price $245000.00"
```

---

## Theoretical Framework

### Key Concepts

**1. Self-Attention Mechanism**
- Computes weighted average of all past tokens based on relevance
- Allows model to capture long-term dependencies
- Formula: Attention(Q,K,V) = softmax(QK^T / √d_k)V

**2. Causal Masking**
- During training/generation, mask future tokens
- Prevents information leakage about tokens the model hasn't "seen" yet

**3. Positional Encoding**
- Provides position information since attention is permutation-invariant
- Uses learnable embeddings in this implementation

**4. Temperature Scaling**
- Controls randomness during generation
- T < 1: more deterministic (mode-seeking)
- T > 1: more random (diverse)
- T = 1: standard softmax probabilities

### RNN vs GPT

| Aspect | RNN | GPT (Transformer) |
|--------|-----|-------------------|
| **Processing** | Sequential (left to right) | Parallel (all positions at once) |
| **Dependencies** | Limited by hidden state size | Attend to all previous tokens |
| **Training speed** | Slow (sequential) | Fast (parallel) |
| **Long-term memory** | Difficult (vanishing gradients) | Easier (direct attention) |
| **Scalability** | Limited | Excellent |

### Domain-Specific Training

Training on real estate data helps the model:
1. Learn domain-specific vocabulary (neighborhood names, property types)
2. Understand value ranges and realistic price distributions
3. Generate coherent real estate descriptions
4. Reduce hallucination of unrealistic properties

---

## Ethical Considerations

### Potential Risks in Domain-Specific Real Estate LMs

**1. Bias in Property Descriptions**
- Model may learn and amplify existing biases in neighborhood descriptions
- Could perpetuate discriminatory language
- **Mitigation**: Audit generated text for bias, filter discriminatory terms

**2. Unrealistic Price Predictions**
- Model generates plausible-sounding but potentially incorrect prices
- Could mislead users about property values
- **Mitigation**: Always pair with actual market data, add uncertainty estimates

**3. Privacy Concerns**
- Training data contains real property information
- Could potentially memorize and leak sensitive details
- **Mitigation**: Use anonymized data, differential privacy techniques, access controls

### Responsible Use

- Always clearly label generated content
- Use model outputs as suggestions only, not decisions
- Include human review in any real estate applications
- Monitor for harmful biases and iterate on training data

---

## File Structure

```
Challenge 2/
├── tiny_gpt.py                 # Model architecture
├── train.py                    # Training script
├── eval.py                     # Evaluation and generation
├── requirements.txt            # Dependencies
├── train_prompts.jsonl         # Input dataset (1,460 prompts)
├── checkpoints/                # (Created during training)
│   ├── ckpt_epoch_1.pt
│   ├── ckpt_epoch_2.pt
│   └── training_log.json
├── generated_samples.txt       # Generated samples (from eval.py)
└── README.md                   # This file
```

---

## Troubleshooting

### Out of Memory (OOM) Error
- Reduce `--batch_size` (try 4 or 8)
- Reduce `--block_size` (try 128)
- Reduce `--n_embd` or `--n_layer`

### Slow Training on CPU
- This is expected; consider using Google Colab (free GPU) for faster training
- Use `--quick` for testing

### CUDA not found
- Install PyTorch with CUDA support: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`
- Or stick with CPU (slower but works)

### Missing `train_prompts.jsonl`
- Run `python build_prompts.py` from workspace root to regenerate

---

## References

- Vaswani et al. (2017). "Attention Is All You Need". https://arxiv.org/abs/1706.03762
- Raschka, S. (2024). LLMs from scratch. https://github.com/rasbt/LLMs-from-scratch
- Radford et al. (2018). "Language Models are Unsupervised Multitask Learners". https://d4mucfpksywv.cloudfront.net/better-language-models/language-models.pdf

---

## Author Notes

This is a minimal but complete implementation suitable for learning. For production use, consider:
- Larger models and datasets
- Advanced tokenization (BPE, SentencePiece)
- Distributed training
- Advanced sampling (nucleus/top-p sampling)
- Model compression and quantization
