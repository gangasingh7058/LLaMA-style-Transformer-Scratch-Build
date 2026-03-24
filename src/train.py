import torch
from torch import nn

from torch.utils.data import DataLoader
from dataset import Shakes_Pear_Dataset
from model import Transformer
from model_args import ModelArgs
from tqdm import tqdm
import os
import time
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt


def train():

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Hyperparameters
    learning_rate = 3e-4
    batch_size = 16
    num_epochs = 20
    seq_len = 128
    grad_clip = 1.0
    save_every = 2  # Save checkpoint every N epochs
    checkpoint_dir = "../checkpoints"

    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Load dataset
    print("Loading dataset...")
    train_dataset = Shakes_Pear_Dataset(seq_len)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    vocab_size = train_dataset.get_vocab_size()
    print(f"Vocabulary size: {vocab_size}")
    print(f"Dataset size: {len(train_dataset):,} samples")
    print(f"Batches per epoch: {len(train_loader)}")

    # Model
    model_args = ModelArgs(
        dim=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=vocab_size,
        multiple_of=64,
        ffn_dim_multiplier=None,
        norm_eps=1e-5,
        max_batch_size=batch_size,
        max_seq_len=seq_len,
        device=device,
    )

    model = Transformer(model_args).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    # Loss function (ignores padding if needed)
    criterion = nn.CrossEntropyLoss()

    # ==================== Training Loop ====================
    print(f"\n{'='*60}")
    print(f"Starting training for {num_epochs} epochs")
    print(f"{'='*60}\n")

    model.train()
    best_loss = float('inf')
    all_epoch_avg_losses = []  # Track avg loss per epoch for cumulative plot

    plots_dir = os.path.join(checkpoint_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        num_batches = 0
        batch_losses = []  # Per-batch losses for histogram
        start_time = time.time()

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{num_epochs}",
            leave=True,
        )

        for batch in progress_bar:
            src = batch["src"].to(device)         # (B, Seq_Len)
            target = batch["target"].to(device)   # (B, Seq_Len)

            # Forward pass (training mode: full sequence, causal mask, no KV cache)
            logits = model(src, start_pos=0, training_mode=True)  # (B, Seq_Len, Vocab_Size)

            # Reshape for cross-entropy: (B * Seq_Len, Vocab_Size) vs (B * Seq_Len)
            loss = criterion(
                logits.view(-1, vocab_size),
                target.view(-1),
            )

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            # Update weights
            optimizer.step()

            # Track loss
            batch_loss = loss.item()
            epoch_loss += batch_loss
            num_batches += 1
            batch_losses.append(batch_loss)
            avg_loss = epoch_loss / num_batches

            # Update progress bar
            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                avg_loss=f"{avg_loss:.4f}",
            )

        # End of epoch stats
        epoch_time = time.time() - start_time
        avg_epoch_loss = epoch_loss / num_batches
        print(f"  → Epoch {epoch} completed in {epoch_time:.1f}s | Avg Loss: {avg_epoch_loss:.4f}")
        all_epoch_avg_losses.append(avg_epoch_loss)

        # ---- Save loss histogram for this epoch ----
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: histogram of per-batch losses
        axes[0].hist(batch_losses, bins=50, color='#4A90D9', edgecolor='black', alpha=0.8)
        axes[0].set_title(f'Epoch {epoch} — Batch Loss Distribution', fontsize=13)
        axes[0].set_xlabel('Loss')
        axes[0].set_ylabel('Frequency')
        axes[0].axvline(avg_epoch_loss, color='red', linestyle='--', linewidth=2, label=f'Avg: {avg_epoch_loss:.4f}')
        axes[0].legend()

        # Right: loss curve over batches in this epoch
        axes[1].plot(batch_losses, color='#4A90D9', alpha=0.4, linewidth=0.5, label='Batch loss')
        # Running average (window = 1% of batches, min 10)
        window = max(10, len(batch_losses) // 100)
        if len(batch_losses) >= window:
            running_avg = [sum(batch_losses[max(0,i-window):i+1]) / min(i+1, window) for i in range(len(batch_losses))]
            axes[1].plot(running_avg, color='red', linewidth=2, label=f'Running avg (w={window})')
        axes[1].set_title(f'Epoch {epoch} — Loss Curve', fontsize=13)
        axes[1].set_xlabel('Batch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()

        plt.tight_layout()
        plot_path = os.path.join(plots_dir, f"loss_epoch_{epoch}.png")
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"  📊 Loss plot saved to {plot_path}")

        # ---- Save cumulative epoch loss curve ----
        if len(all_epoch_avg_losses) > 1:
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            ax2.plot(range(1, len(all_epoch_avg_losses) + 1), all_epoch_avg_losses, 'o-', color='#E74C3C', linewidth=2, markersize=6)
            ax2.set_title('Training Loss Over Epochs', fontsize=14)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Average Loss')
            ax2.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "loss_history.png"), dpi=150)
            plt.close(fig2)

        # Save checkpoint periodically
        if epoch % save_every == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_epoch_loss,
                'model_args': model_args,
            }, checkpoint_path)
            print(f"  ✓ Checkpoint saved to {checkpoint_path}")

        # Track best model
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_path = os.path.join(checkpoint_dir, "model_best.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
                'model_args': model_args,
            }, best_path)
            print(f"  ★ New best model saved (loss: {best_loss:.4f})")

    # Save final model
    final_path = os.path.join(checkpoint_dir, "model_final.pt")
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_epoch_loss,
        'model_args': model_args,
    }, final_path)
    print(f"\n{'='*60}")
    print(f"Training complete! Final model saved to {final_path}")
    print(f"Best loss: {best_loss:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    train()