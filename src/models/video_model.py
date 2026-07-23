import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


# ── Custom Layers ──────────────────────────────────────────────────────────────

class SequenceCNNEncoder(tf.keras.layers.Layer):
    """
    Applies MobileNetV2 to every frame in a video sequence.

    WHY NOT TimeDistributed(MobileNetV2):
      TimeDistributed wraps a functional model and, in TF 2.15 graph mode,
      Keras traces through MobileNetV2's internal layer graph to build the
      computation graph. This tracing mismaps tensor connections and routes
      the raw 3-channel input directly to 'expanded_conv_depthwise' (which
      expects 32 channels from Conv1), causing:

        InvalidArgumentError: input depth must be evenly divisible by
        filter depth: 3 vs 32

    FIX — explicit reshape, call CNN as an opaque unit, reshape back:
      (batch, seq, H, W, C)
        → reshape → (batch*seq, H, W, C)
        → MobileNetV2 (black box, no internal tracing)  → (batch*seq, 1280)
        → reshape → (batch, seq, 1280)

    The backbone is stored as a sublayer so its weights are automatically
    included when saving/loading the parent model.
    """

    def __init__(self, sequence_length, fine_tune=False, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.fine_tune = fine_tune

        self.backbone = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3),
            pooling='avg'
        )
        self.backbone.trainable = fine_tune

    def call(self, x, training=False):
        # x: (batch, seq_len, 224, 224, 3)

        # ── Safety guard: empty batch ───────────────────────────────────────
        # VideoDataset.__getitem__ now never returns 0-sample batches, but
        # guard here too. Keras 3 cannot call MobileNetV2 with batch=0:
        # bn_Conv1 raises "expected axis 3 = 32, got (0, 224, 224, 3)"
        # because _run_internal_graph misroutes tensors for 0-sample inputs.
        if x.shape[0] == 0:
            return tf.zeros([0, self.sequence_length, 1280], dtype=tf.float32)

        batch_size = tf.shape(x)[0]

        # Merge batch + sequence dims so CNN sees a plain image batch
        x_flat = tf.reshape(x, [batch_size * self.sequence_length, 224, 224, 3])

        # Apply CNN feature extractor as a black box
        features = self.backbone(x_flat, training=training)   # (batch*seq, 1280)

        # Restore the sequence dimension
        feature_dim = features.shape[-1]
        return tf.reshape(features, [batch_size, self.sequence_length, feature_dim])

    def get_config(self):
        config = super().get_config()
        config.update({
            'sequence_length': self.sequence_length,
            'fine_tune': self.fine_tune,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class AttentionLayer(layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer='random_normal',
            trainable=True,
            name='attention_weight'
        )
        super().build(input_shape)

    def call(self, x):
        scores  = tf.matmul(x, self.W)           # (batch, seq, 1)
        scores  = tf.squeeze(scores, axis=-1)    # (batch, seq)
        weights = tf.nn.softmax(scores, axis=-1) # (batch, seq)

        context = tf.einsum('bs,bsd->bd', weights, x)  # (batch, features)
        return context

    def get_config(self):
        return super().get_config()


# ── Model Builder ──────────────────────────────────────────────────────────────

def build_video_model(sequence_length=20, fine_tune=False):
    """
    CNN (MobileNetV2) + BiLSTM + Attention video deepfake detector.

    Input:  (batch, sequence_length, 224, 224, 3)  — float32 frames
    Output: (batch, 1)                              — sigmoid deepfake score
    """

    frame_input = layers.Input(shape=(sequence_length, 224, 224, 3))

    # ── Frame-level CNN features ───────────────────────────────────────────
    # SequenceCNNEncoder replaces TimeDistributed(MobileNetV2) to avoid the
    # 'input depth 3 vs 32' graph-tracing bug in TF 2.15.
    cnn_features = SequenceCNNEncoder(
        sequence_length=sequence_length,
        fine_tune=fine_tune
    )(frame_input)                                 # (batch, seq, 1280)

    # ── Temporal model ─────────────────────────────────────────────────────
    x = layers.Bidirectional(
        layers.LSTM(256, return_sequences=True)
    )(cnn_features)
    x = layers.Dropout(0.4)(x)

    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True)
    )(x)

    x = AttentionLayer()(x)                        # (batch, 256)

    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    output = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs=frame_input, outputs=output)

    lr = 1e-5 if fine_tune else 1e-4

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ],
        # ── run_eagerly=True ──────────────────────────────────────────────
        # Keras 3 / TF 2.15 compiles model.fit() to a tf.function and traces
        # through MobileNetV2's internal layer graph. This tracing mismaps
        # tensor connections: the raw 3-channel input bypasses Conv1 and
        # reaches expanded_conv_depthwise directly, causing:
        #   InvalidArgumentError: input depth 3 not divisible by filter depth 32
        #
        # run_eagerly=True disables graph compilation for the train/eval step.
        # Keras executes each op directly in Python eager mode — tensor
        # passing is always explicit, no internal graph lookup can go wrong.
        # GPU/CPU kernels (convolutions, matmuls) still run at full hardware
        # speed; only Python dispatch overhead is added (~10-20% for CNN-heavy
        # models where GPU compute dominates).
        run_eagerly=True
    )

    return model


# ── Custom objects registry ────────────────────────────────────────────────────
# Pass this dict to tf.keras.models.load_model() whenever loading the video model.

VIDEO_MODEL_CUSTOM_OBJECTS = {
    'AttentionLayer':      AttentionLayer,
    'SequenceCNNEncoder':  SequenceCNNEncoder,
}