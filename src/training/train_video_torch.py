"""
PyTorch training loop for the video deepfake model.

GPU is used automatically if CUDA is available.
Two-phase training:
  Phase 1 — frozen MobileNetV2 backbone, LR = 1e-4
  Phase 2 — unfreeze top 4 backbone blocks, LR = 1e-5
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from src.models.video_model_torch import VideoDeepfakeModel
from src.preprocessing.video_dataset_torch import VideoDatasetTorch


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_auc(labels: list, probs: list) -> float:
    """Simple trapezoid AUC without sklearn dependency."""
    from sklearn.metrics import roc_auc_score
    try:
        return float(roc_auc_score(labels, probs))
    except Exception:
        return 0.5


# ── Training helpers ───────────────────────────────────────────────────────────

def _run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, all_probs, all_labels = 0.0, [], []

    with torch.set_grad_enabled(train):
        for batch_idx, (sequences, labels) in enumerate(loader):
            sequences = sequences.to(device, non_blocking=True)
            labels_d  = labels.to(device, non_blocking=True).unsqueeze(1)  # (B, 1)

            logits = model(sequences)
            loss   = criterion(logits, labels_d)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            probs = torch.sigmoid(logits).detach().cpu().numpy().flatten()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())

            # Progress
            if train and (batch_idx + 1) % 20 == 0:
                avg = total_loss / (batch_idx + 1)
                n   = len(loader)
                print(f"    [{batch_idx+1:>4}/{n}] loss={avg:.4f}", flush=True)

    avg_loss = total_loss / max(len(loader), 1)
    auc      = compute_auc(all_labels, all_probs)
    acc      = float(np.mean(
        (np.array(all_probs) > 0.5).astype(int) == np.array(all_labels)
    ))
    return avg_loss, auc, acc


def _save_checkpoint(model, optimizer, epoch, val_auc, path, sequence_length):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({
        'epoch':             epoch,
        'model_state_dict':  model.state_dict(),
        'optim_state_dict':  optimizer.state_dict(),
        'val_auc':           val_auc,
        'sequence_length':   sequence_length,
    }, path)
    print(f"    → Saved checkpoint (val_auc={val_auc:.4f})  →  {path}")


# ── Main entry point ───────────────────────────────────────────────────────────

def train_video_model_torch(
    dataset_dir      = 'video_dataset/',
    sequence_length  = 20,
    batch_size       = 4,
    epochs           = 10,       # Phase 1
    fine_tune_epochs = 5,        # Phase 2  (0 = skip)
    unfreeze_blocks  = 4,        # how many MobileNetV2 blocks to unfreeze
    learning_rate    = 1e-4,
    early_stop_patience = 3,
):
    # ── Device ─────────────────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[Video Model PyTorch] Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM: {vram:.1f} GB")

    # ── Datasets ───────────────────────────────────────────────────────────
    print("\n[Video Model PyTorch] Loading datasets...")
    train_ds = VideoDatasetTorch(
        f'{dataset_dir}/train',
        sequence_length = sequence_length,
        augment         = True,
    )
    val_ds = VideoDatasetTorch(
        f'{dataset_dir}/validation',
        sequence_length = sequence_length,
        augment         = False,
    )

    # num_workers=0  — required on Windows; MediaPipe is not fork-safe
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=(device.type == 'cuda'),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == 'cuda'),
    )

    # ── Class weights ──────────────────────────────────────────────────────
    n_real  = sum(1 for _, l in train_ds.samples if l == 0)
    n_fake  = sum(1 for _, l in train_ds.samples if l == 1)
    total   = n_real + n_fake
    print(f"\n[Video Model] Dataset: {n_real} real, {n_fake} fake")

    # pos_weight for BCEWithLogitsLoss: weight on the positive (fake) class
    pos_weight = torch.tensor([n_real / max(n_fake, 1)], dtype=torch.float32).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"[Video Model] pos_weight (fake)={pos_weight.item():.3f}")

    CKPT_DIR    = 'checkpoints/video/'
    FT_CKPT_DIR = 'checkpoints/video/finetune/'
    BEST_P1     = os.path.join(CKPT_DIR,    'best_model.pt')
    BEST_FT     = os.path.join(FT_CKPT_DIR, 'best_model.pt')

    # ══════════════════════════════════════════════════════════════════════
    # PHASE 1 — frozen backbone
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n[Video Model] ── Phase 1: frozen backbone, {epochs} epochs ──")

    model = VideoDeepfakeModel(sequence_length=sequence_length, fine_tune=False).to(device)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, min_lr=1e-7
    )

    best_auc    = 0.0
    no_improve  = 0

    for epoch in range(epochs):
        print(f"\n  Epoch {epoch+1}/{epochs}")
        tr_loss, tr_auc, tr_acc = _run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        vl_loss, vl_auc, vl_acc = _run_epoch(model, val_loader,   criterion, None,      device, train=False)

        print(f"  train → loss={tr_loss:.4f}  auc={tr_auc:.4f}  acc={tr_acc:.4f}")
        print(f"  val   → loss={vl_loss:.4f}  auc={vl_auc:.4f}  acc={vl_acc:.4f}")

        scheduler.step(vl_auc)

        if vl_auc > best_auc:
            best_auc   = vl_auc
            no_improve = 0
            _save_checkpoint(model, optimizer, epoch, vl_auc, BEST_P1, sequence_length)
        else:
            no_improve += 1
            print(f"  No improvement ({no_improve}/{early_stop_patience})")
            if no_improve >= early_stop_patience:
                print(f"  Early stopping at epoch {epoch+1}.")
                break

    # ══════════════════════════════════════════════════════════════════════
    # PHASE 2 — fine-tune top backbone blocks
    # ══════════════════════════════════════════════════════════════════════
    if fine_tune_epochs > 0:
        print(f"\n[Video Model] ── Phase 2: CNN fine-tune, {fine_tune_epochs} epochs ──")

        # Reload best Phase-1 weights
        if os.path.exists(BEST_P1):
            ckpt = torch.load(BEST_P1, map_location=device)
            model.load_state_dict(ckpt['model_state_dict'])
            print(f"  Loaded best Phase-1 weights (val_auc={ckpt.get('val_auc', '?'):.4f})")

        model.unfreeze_top_backbone_layers(n_layers=unfreeze_blocks)

        optimizer_ft = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-5,   # 10× lower LR to avoid destroying Phase-1 weights
        )
        scheduler_ft = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer_ft, mode='max', factor=0.5, patience=2, min_lr=1e-8
        )

        best_ft_auc = 0.0
        no_improve  = 0

        for epoch in range(fine_tune_epochs):
            print(f"\n  FT Epoch {epoch+1}/{fine_tune_epochs}")
            tr_loss, tr_auc, tr_acc = _run_epoch(model, train_loader, criterion, optimizer_ft, device, train=True)
            vl_loss, vl_auc, vl_acc = _run_epoch(model, val_loader,   criterion, None,         device, train=False)

            print(f"  train → loss={tr_loss:.4f}  auc={tr_auc:.4f}  acc={tr_acc:.4f}")
            print(f"  val   → loss={vl_loss:.4f}  auc={vl_auc:.4f}  acc={vl_acc:.4f}")

            scheduler_ft.step(vl_auc)

            if vl_auc > best_ft_auc:
                best_ft_auc = vl_auc
                no_improve  = 0
                _save_checkpoint(model, optimizer_ft, epoch, vl_auc, BEST_FT, sequence_length)
            else:
                no_improve += 1
                if no_improve >= early_stop_patience:
                    print(f"  Early stopping at FT epoch {epoch+1}.")
                    break

    print("\n[Video Model PyTorch] Training complete.")
    return model


if __name__ == '__main__':
    train_video_model_torch()
