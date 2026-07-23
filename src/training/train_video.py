import os
import tensorflow as tf
from src.preprocessing.video_dataset_loader import VideoDataset
from src.models.video_model import build_video_model, VIDEO_MODEL_CUSTOM_OBJECTS
from src.training.callbacks import get_callbacks


# ── Helpers ────────────────────────────────────────────────────────────────────

def _compute_class_weight(samples):
    """
    Compute class weights from the sample list to counteract real/fake imbalance.

    Example: 300 real, 700 fake (70 % fake)
      weight_real = 1000 / (2 * 300) ≈ 1.67   ← upweight minority class
      weight_fake = 1000 / (2 * 700) ≈ 0.71   ← downweight majority class

    Returns None if both classes are equal (no weighting needed) or if one
    class is missing entirely.
    """
    n_real = sum(1 for _, lbl in samples if lbl == 0)
    n_fake = sum(1 for _, lbl in samples if lbl == 1)
    total  = n_real + n_fake

    print(f"[Video Model] Dataset: {n_real} real videos, {n_fake} fake videos")

    if n_real == 0 or n_fake == 0:
        print("[Video Model] WARNING: one class has 0 samples — skipping class weights.")
        return None

    weights = {
        0: total / (2.0 * n_real),   # real
        1: total / (2.0 * n_fake),   # fake
    }
    print(f"[Video Model] Class weights: real={weights[0]:.3f}, fake={weights[1]:.3f}")
    return weights


def _unfreeze_top_layers(model, n_layers=30):
    """
    Unfreeze the top `n_layers` of the MobileNetV2 backbone inside
    SequenceCNNEncoder so it can learn deepfake-specific visual features.

    Strategy:
      - Keep all BatchNorm layers frozen (unfreezing BN during fine-tune
        usually hurts performance because batch stats shift).
      - Unfreeze the last `n_layers` Conv2D / DepthwiseConv2D layers.
    """
    for layer in model.layers:
        if not hasattr(layer, 'backbone'):
            continue                       # not SequenceCNNEncoder

        backbone = layer.backbone          # MobileNetV2 instance
        backbone.trainable = True

        # Freeze everything first, then selectively unfreeze the tail
        for bl in backbone.layers:
            bl.trainable = False

        # Unfreeze the last n_layers (skip BN to keep stats stable)
        unfrozen = 0
        for bl in reversed(backbone.layers):
            if isinstance(bl, tf.keras.layers.BatchNormalization):
                continue                   # always keep BN frozen
            bl.trainable = True
            unfrozen += 1
            if unfrozen >= n_layers:
                break

        total = len(backbone.layers)
        print(f"[Video Model] Unfrozen {unfrozen}/{total} backbone layers "
              f"(BatchNorm layers kept frozen).")
        return True

    print("[Video Model] WARNING: SequenceCNNEncoder not found — skipping unfreeze.")
    return False


# ── Main training function ─────────────────────────────────────────────────────

def train_video_model(
    dataset_dir   = 'video_dataset/',
    sequence_length = 20,
    batch_size    = 8,
    epochs        = 10,      # Phase 1 — frozen backbone
    fine_tune_epochs = 5,    # Phase 2 — unfreeze top CNN layers (0 = skip)
    unfreeze_layers  = 30,   # how many MobileNetV2 layers to unfreeze in Phase 2
):
    """
    Two-phase video deepfake training:

    Phase 1 — Frozen backbone (epochs)
      MobileNetV2 weights are locked. Only the BiLSTM + Attention + Dense
      layers train. LR = 1e-4.  Lets the temporal model converge quickly
      using general ImageNet features.

    Phase 2 — CNN fine-tune (fine_tune_epochs)
      Unfreeze the top 30 layers of MobileNetV2 at LR = 1e-5 so the CNN
      can learn deepfake-specific low-level features (compression artefacts,
      blending boundaries, texture inconsistencies).

    Class weights are computed automatically from the train set to handle
    real/fake imbalance.
    """
    CKPT_DIR    = 'checkpoints/video/'
    FT_CKPT_DIR = 'checkpoints/video/finetune/'
    os.makedirs(CKPT_DIR, exist_ok=True)

    # ── Load datasets ──────────────────────────────────────────────────────
    print("\n[Video Model] Loading video datasets...")
    train_data = VideoDataset(
        dataset_dir    = f'{dataset_dir}/train',
        batch_size     = batch_size,
        sequence_length = sequence_length,
        augment        = True
    )
    val_data = VideoDataset(
        dataset_dir    = f'{dataset_dir}/validation',
        batch_size     = batch_size,
        sequence_length = sequence_length,
        augment        = False
    )

    # ── Class weights ──────────────────────────────────────────────────────
    class_weight = _compute_class_weight(train_data.samples)

    # ══════════════════════════════════════════════════════════════════════
    # PHASE 1 — frozen CNN backbone
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n[Video Model] ── Phase 1: frozen backbone, {epochs} epochs ──")
    model = build_video_model(sequence_length=sequence_length, fine_tune=False)
    model.summary()

    history_p1 = model.fit(
        train_data,
        validation_data = val_data,
        epochs          = epochs,
        class_weight    = class_weight,
        callbacks       = get_callbacks(checkpoint_dir=CKPT_DIR)
    )

    # ══════════════════════════════════════════════════════════════════════
    # PHASE 2 — fine-tune top CNN layers
    # ══════════════════════════════════════════════════════════════════════
    history_p2 = None
    if fine_tune_epochs > 0:
        print(f"\n[Video Model] ── Phase 2: CNN fine-tune, {fine_tune_epochs} epochs ──")

        # Start from the best Phase-1 checkpoint
        best_ckpt = os.path.join(CKPT_DIR, 'best_model.keras')
        if os.path.exists(best_ckpt):
            print(f"[Video Model] Loading best Phase-1 weights from '{best_ckpt}'...")
            model = tf.keras.models.load_model(
                best_ckpt,
                custom_objects=VIDEO_MODEL_CUSTOM_OBJECTS
            )
        else:
            print("[Video Model] No Phase-1 checkpoint found — continuing from current model.")

        # Unfreeze top N layers of MobileNetV2
        _unfreeze_top_layers(model, n_layers=unfreeze_layers)

        # Recompile with a 10× smaller LR to avoid destroying Phase-1 weights
        model.compile(
            optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss      = 'binary_crossentropy',
            metrics   = [
                'accuracy',
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
            ],
            run_eagerly = True       # keeps MobileNetV2 graph-tracing bug at bay
        )

        history_p2 = model.fit(
            train_data,
            validation_data = val_data,
            epochs          = fine_tune_epochs,
            class_weight    = class_weight,
            callbacks       = get_callbacks(checkpoint_dir=FT_CKPT_DIR)
        )

    print("\n[Video Model] Training complete.")
    return model, (history_p1, history_p2)


if __name__ == '__main__':
    model, histories = train_video_model()