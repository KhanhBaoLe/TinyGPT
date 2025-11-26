"""
Training script for Tiny GPT on real estate property descriptions.
Uses Option B: QA conditioning - model learns to predict "Sale price ..." given property description.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from tiny_gpt import ByteTokenizer, TinyGPT

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RealEstateDataset(Dataset):
    """Dataset that loads prompts from train_prompts.jsonl and creates sequences.
    
    Option B: QA Conditioning
    - Input: everything before "Sale price"
    - Target: "Sale price ..." token sequence
    - Loss computed on entire sequence (standard LM loss)
    """
    def __init__(self, jsonl_path, tokenizer, block_size=256, train_split=0.9):
        """
        Args:
            jsonl_path: path to train_prompts.jsonl
            tokenizer: ByteTokenizer instance
            block_size: max sequence length
            train_split: fraction for training (rest is validation)
        """
        self.tokenizer = tokenizer
        self.block_size = block_size
        
        # Load prompts from JSONL
        self.prompts = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    self.prompts.append(data['prompt'])
                except (json.JSONDecodeError, KeyError) as e:
                    logger.warning(f"Skipping malformed line: {e}")
        
        logger.info(f"Loaded {len(self.prompts)} prompts from {jsonl_path}")
        
        # Split into train and validation
        n_train = int(len(self.prompts) * train_split)
        self.prompts = self.prompts[:n_train]
        logger.info(f"Using {len(self.prompts)} prompts for training")
        
        # Concatenate all prompts with separator and tokenize
        separator = "\n---\n"
        text = separator.join(self.prompts)
        self.tokens = tokenizer.encode(text)
        logger.info(f"Total tokens: {len(self.tokens)}")
    
    def __len__(self):
        return max(0, len(self.tokens) - self.block_size)
    
    def __getitem__(self, idx):
        """Return (input_ids, target_ids) for a sequence."""
        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]
        
        # Pad if necessary
        if len(x) < self.block_size:
            pad_len = self.block_size - len(x)
            x = x + [0] * pad_len
            y = y + [0] * pad_len
        
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class RealEstateValDataset(Dataset):
    """Validation dataset - uses remaining prompts."""
    def __init__(self, jsonl_path, tokenizer, block_size=256, train_split=0.9):
        self.tokenizer = tokenizer
        self.block_size = block_size
        
        # Load all prompts
        all_prompts = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    all_prompts.append(data['prompt'])
                except (json.JSONDecodeError, KeyError):
                    pass
        
        # Use validation split
        n_train = int(len(all_prompts) * train_split)
        self.prompts = all_prompts[n_train:]
        logger.info(f"Using {len(self.prompts)} prompts for validation")
        
        # Concatenate and tokenize
        separator = "\n---\n"
        text = separator.join(self.prompts) if self.prompts else ""
        self.tokens = tokenizer.encode(text)
        logger.info(f"Validation tokens: {len(self.tokens)}")
    
    def __len__(self):
        return max(0, len(self.tokens) - self.block_size)
    
    def __getitem__(self, idx):
        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]
        
        if len(x) < self.block_size:
            pad_len = self.block_size - len(x)
            x = x + [0] * pad_len
            y = y + [0] * pad_len
        
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def compute_loss(model, batch, device):
    """Compute cross-entropy loss for a batch."""
    x, y = batch
    x, y = x.to(device), y.to(device)
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits.view(-1, model.vocab_size), y.view(-1))
    return loss


@torch.no_grad()
def evaluate(model, val_loader, device):
    """Evaluate on validation set and compute perplexity."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for batch in val_loader:
        loss = compute_loss(model, batch, device)
        total_loss += loss.item()
        num_batches += 1
    
    avg_loss = total_loss / max(num_batches, 1)
    perplexity = np.exp(avg_loss)
    return avg_loss, perplexity


def train(args):
    """Main training loop."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create checkpoint directory
    checkpoint_dir = Path('checkpoints')
    checkpoint_dir.mkdir(exist_ok=True)
    
    # Setup tokenizer and datasets
    tokenizer = ByteTokenizer()
    train_dataset = RealEstateDataset(
        'train_prompts.jsonl',
        tokenizer,
        block_size=args.block_size,
        train_split=0.9
    )
    val_dataset = RealEstateValDataset(
        'train_prompts.jsonl',
        tokenizer,
        block_size=args.block_size,
        train_split=0.9
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model
    model = TinyGPT(
        vocab_size=tokenizer.vocab_size,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        block_size=args.block_size,
        dropout=args.dropout
    )
    model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    logger.info(f"Starting training for {args.epochs} epochs")
    
    train_losses = []
    val_losses = []
    val_perplexities = []
    
    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()
            loss = compute_loss(model, batch, device)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_train_loss += loss.item()
            
            # Log every N batches
            if (batch_idx + 1) % args.log_interval == 0:
                avg_loss = total_train_loss / (batch_idx + 1)
                pbar.set_postfix({'loss': f'{avg_loss:.4f}'})
        
        epoch_train_loss = total_train_loss / len(train_loader)
        train_losses.append(epoch_train_loss)
        
        # Validation
        val_loss, val_perplexity = evaluate(model, val_loader, device)
        val_losses.append(val_loss)
        val_perplexities.append(val_perplexity)
        
        logger.info(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"Train Loss: {epoch_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Perplexity: {val_perplexity:.2f}"
        )
        
        scheduler.step()
        
        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            ckpt_path = checkpoint_dir / f'ckpt_epoch_{epoch+1}.pt'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': epoch_train_loss,
                'val_loss': val_loss,
                'val_perplexity': val_perplexity,
                'args': args.__dict__
            }, ckpt_path)
            logger.info(f"Saved checkpoint: {ckpt_path}")
    
    # Save final training log
    log_path = checkpoint_dir / 'training_log.json'
    with open(log_path, 'w') as f:
        json.dump({
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_perplexities': val_perplexities
        }, f, indent=2)
    logger.info(f"Saved training log: {log_path}")
    
    logger.info("Training complete!")


def main():
    parser = argparse.ArgumentParser(description='Train Tiny GPT on real estate data')
    
    # Model architecture
    parser.add_argument('--n_embd', type=int, default=128, help='Embedding dimension')
    parser.add_argument('--n_layer', type=int, default=4, help='Number of transformer blocks')
    parser.add_argument('--n_head', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--block_size', type=int, default=256, help='Max sequence length')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout probability')
    
    # Training
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Weight decay')
    parser.add_argument('--log_interval', type=int, default=10, help='Log interval')
    parser.add_argument('--save_every', type=int, default=1, help='Save checkpoint every N epochs')
    
    # Quick mode for smoke testing
    parser.add_argument('--quick', action='store_true', help='Quick smoke test (1 epoch, small batch)')
    
    args = parser.parse_args()
    
    # Override for quick mode
    if args.quick:
        logger.info("Running in QUICK mode (smoke test)")
        args.epochs = 1
        args.batch_size = 4
        args.log_interval = 1
    
    train(args)


if __name__ == '__main__':
    main()
