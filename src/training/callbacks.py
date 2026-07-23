import tensorflow as tf
import os
import csv


def get_callbacks(checkpoint_dir='checkpoints/', log_file=None):
    """
    Returns the standard callback set for model.fit().

    Two checkpoints are saved:
      • best_model.keras   – saved only when val_auc improves (best weights)
      • last_epoch.keras   – saved after EVERY epoch (resume / recovery point)

    If training crashes, reload last_epoch.keras, read the last completed
    epoch from the CSV log with get_initial_epoch(), then call
    model.fit(..., initial_epoch=initial_epoch).
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Default log file lives alongside the checkpoints so each training run
    # keeps its own history (image model vs video model don't share a log).
    if log_file is None:
        log_file = os.path.join(checkpoint_dir, 'training_log.csv')

    return [
        # ── Stop early if val_auc stops improving ──────────────────────────
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc',
            patience=3,
            restore_best_weights=True,
            mode='max',
            verbose=1
        ),

        # ── Save best model (val_auc) ──────────────────────────────────────
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, 'best_model.keras'),
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=1
        ),

        # ── Save after EVERY epoch — crash / resume recovery point ─────────
        # Overwrites the same file each epoch so disk usage stays constant.
        # On crash at epoch N, reload this file and pass initial_epoch=N.
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, 'last_epoch.keras'),
            save_best_only=False,       # always overwrite
            save_weights_only=False,    # full model (weights + config)
            verbose=0
        ),

        # ── Reduce LR when val_auc plateaus ───────────────────────────────
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_auc',
            factor=0.5,
            patience=2,
            mode='max',
            min_lr=1e-7,
            verbose=1
        ),

        # ── Append metrics to CSV after every epoch ────────────────────────
        # append=True so that resuming a run continues the same file.
        tf.keras.callbacks.CSVLogger(log_file, append=True),
    ]


def get_initial_epoch(checkpoint_dir='checkpoints/'):
    """
    Read the CSVLogger file written by get_callbacks() and return the
    number of epochs that have already been completed.

    Use this when resuming a crashed run:

        initial_epoch = get_initial_epoch('checkpoints/video/')
        model.fit(..., initial_epoch=initial_epoch, epochs=TOTAL_EPOCHS)

    Returns 0 if no log file exists (fresh run).
    """
    log_file = os.path.join(checkpoint_dir, 'training_log.csv')
    if not os.path.exists(log_file):
        return 0

    try:
        with open(log_file, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if not rows:
            return 0
        # 'epoch' column is 0-indexed in Keras CSVLogger
        last_epoch = int(rows[-1]['epoch'])
        return last_epoch + 1          # next epoch to run
    except Exception as e:
        print(f"[get_initial_epoch] Could not read log: {e}. Starting from 0.")
        return 0