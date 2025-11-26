"""
Evaluation and text generation script for Tiny GPT.
Computes perplexity and generates samples with various settings.
"""
import argparse
import json
import logging
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader

from tiny_gpt import ByteTokenizer, TinyGPT
from train import RealEstateValDataset, compute_loss

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def generate_samples(model, tokenizer, device, num_samples=5, max_tokens=100):
    """Generate text samples with different temperatures and top-k settings."""
    samples = []
    
    # Different prompts to start generation
    prompts_text = [
        "How much does this house sell for",
        "Neighborhood: CollgCr",
        "OverallQual: 8\nYearBuilt: 2005",
        "Sale price",
        "Property in"
    ]
    
    settings = [
        {'temp': 0.5, 'top_k': None, 'name': 'temp=0.5'},
        {'temp': 1.0, 'top_k': None, 'name': 'temp=1.0 (default)'},
        {'temp': 1.5, 'top_k': None, 'name': 'temp=1.5'},
        {'temp': 1.0, 'top_k': 50, 'name': 'temp=1.0, top_k=50'},
        {'temp': 0.8, 'top_k': 30, 'name': 'temp=0.8, top_k=30'},
    ]
    
    model.eval()
    
    for i, prompt in enumerate(prompts_text[:min(num_samples, len(prompts_text))]):
        logger.info(f"\nGenerating sample {i+1}/{num_samples}")
        logger.info(f"Prompt: {prompt}")
        
        # Encode prompt
        prompt_ids = tokenizer.encode(prompt)
        x = torch.tensor([prompt_ids], dtype=torch.long).to(device)
        
        # Choose setting
        setting = settings[i % len(settings)]
        
        # Generate
        with torch.no_grad():
            out = model.generate(
                x,
                max_new_tokens=max_tokens,
                temperature=setting['temp'],
                top_k=setting['top_k']
            )
        
        # Decode
        generated_text = tokenizer.decode(out[0].tolist())
        
        sample_dict = {
            'index': i + 1,
            'prompt': prompt,
            'setting': setting['name'],
            'generated_text': generated_text[:500],  # Limit output
            'temperature': setting['temp'],
            'top_k': setting['top_k']
        }
        samples.append(sample_dict)
        
        logger.info(f"Generated (first 200 chars): {generated_text[:200]}...")
    
    return samples


def main():
    parser = argparse.ArgumentParser(description='Evaluate Tiny GPT and generate samples')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint .pt file')
    parser.add_argument('--num_samples', type=int, default=5, help='Number of samples to generate')
    parser.add_argument('--max_tokens', type=int, default=100, help='Max tokens to generate per sample')
    parser.add_argument('--output', type=str, default='generated_samples.txt', help='Output file for samples')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load checkpoint
    logger.info(f"Loading checkpoint from {args.checkpoint}")
    # Newer PyTorch defaults to weights_only=True which may prevent loading
    # saved dict checkpoints that require full unpickling. Try loading with
    # weights_only=False (less restricted) and fall back for older torch.
    try:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    except TypeError:
        # torch.load on older torch versions does not accept weights_only
        ckpt = torch.load(args.checkpoint, map_location=device)
    
    ckpt_args = ckpt.get('args', {})
    
    # Recreate model
    model = TinyGPT(
        vocab_size=256,
        n_embd=ckpt_args.get('n_embd', 128),
        n_layer=ckpt_args.get('n_layer', 4),
        n_head=ckpt_args.get('n_head', 4),
        block_size=ckpt_args.get('block_size', 256),
        dropout=0.0  # No dropout during eval
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    logger.info(f"Model loaded with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Setup tokenizer and validation dataset
    tokenizer = ByteTokenizer()
    val_dataset = RealEstateValDataset(
        'train_prompts.jsonl',
        tokenizer,
        block_size=ckpt_args.get('block_size', 256),
        train_split=0.9
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Compute perplexity
    logger.info("\nComputing validation perplexity...")
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for batch in val_loader:
        loss = compute_loss(model, batch, device)
        total_loss += loss.item()
        num_batches += 1
    
    avg_loss = total_loss / max(num_batches, 1)
    perplexity = np.exp(avg_loss)
    
    logger.info(f"Validation Loss: {avg_loss:.4f}")
    logger.info(f"Validation Perplexity: {perplexity:.2f}")
    
    # Generate samples
    logger.info(f"\nGenerating {args.num_samples} samples...")
    samples = generate_samples(
        model, tokenizer, device,
        num_samples=args.num_samples,
        max_tokens=args.max_tokens
    )
    
    # Save samples
    output_path = Path(args.output)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("TINY GPT - GENERATED SAMPLES (REAL ESTATE DOMAIN)\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Model Checkpoint: {args.checkpoint}\n")
        f.write(f"Validation Loss: {avg_loss:.4f}\n")
        f.write(f"Validation Perplexity: {perplexity:.2f}\n")
        f.write("\n" + "=" * 80 + "\n\n")
        
        for sample in samples:
            f.write(f"Sample {sample['index']}\n")
            f.write("-" * 40 + "\n")
            f.write(f"Prompt: {sample['prompt']}\n")
            f.write(f"Setting: {sample['setting']}\n")
            f.write(f"Generated Text:\n{sample['generated_text']}\n")
            f.write("\n" + "=" * 80 + "\n\n")
    
    logger.info(f"Samples saved to {output_path}")
    
    # Also save as JSON for further analysis
    json_path = output_path.with_suffix('.json')
    with open(json_path, 'w') as f:
        json.dump({
            'checkpoint': args.checkpoint,
            'val_loss': avg_loss,
            'val_perplexity': perplexity,
            'samples': samples
        }, f, indent=2)
    
    logger.info(f"JSON report saved to {json_path}")


if __name__ == '__main__':
    main()
