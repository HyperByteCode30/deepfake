import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import models, layers

def build_model(fine_tune = False, fine_tune_from = 100):
    
    base_model = MobileNetV2(
        weights = 'imagenet', 
        include_top = False, 
        input_shape= (224, 224, 3)
        )
    
    base_model.trainable = False

    if fine_tune:
        base_model.trainable = True

        for layer in base_model.layers[:fine_tune_from]:
            layer.trainable = False
        
        print(f'Fine tuning from layer {fine_tune_from} onwards')
    
    model = models.Sequential([
        base_model,
        
        layers.GlobalAveragePooling2D(),

        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),

        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(1, activation='sigmoid')
    ])

    lr = 1e-5 if fine_tune else 1e-3

    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr),
        loss = 'binary_crossentropy',
        metrics = [
            'accuracy',
            tf.keras.metrics.AUC(name = 'auc'),
            tf.keras.metrics.Precision(name = 'precision'),
            tf.keras.metrics.Recall(name = 'recall')
        ]
    )

    return model
