import numpy as np
import tensorflow as tf
import cv2 as cv
import matplotlib.pyplot as plt


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.last_conv_layer = 'Conv_1'

    # ── Layer discovery ────────────────────────────────────────────────────────

    def _find_conv_layer(self):
        """
        Find the target conv layer and the sub-model it lives in.

        WHY we return (base_model, conv_layer) instead of just the layer:
          Our outer model is  Sequential([MobileNetV2, GAP, Dense, ...]).
          Sequential builds its OWN input tensor  ('input_1').
          MobileNetV2 has its OWN internal input tensor ('input_2').
          These are two completely disconnected Keras graphs.
          We must stay entirely inside MobileNetV2's graph
          to avoid 'Graph disconnected' errors.

        Returns
        -------
        (base_model, conv_layer)
            base_model  – the Keras (sub-)model whose graph contains conv_layer
            conv_layer  – the target Conv2D / conv block layer
        """
        # Case 1 – Conv_1 is at the outermost level (not nested)
        try:
            conv = self.model.get_layer(self.last_conv_layer)
            return self.model, conv
        except ValueError:
            pass

        # Case 2 – Conv_1 is inside a nested sub-model (normal case for MobileNetV2)
        for layer in self.model.layers:
            if hasattr(layer, 'layers'):
                try:
                    conv = layer.get_layer(self.last_conv_layer)
                    return layer, conv
                except ValueError:
                    pass

        # Case 3 – Fallback: last Conv2D found inside any sub-model
        for layer in self.model.layers:
            if hasattr(layer, 'layers'):
                convs = [l for l in layer.layers
                         if isinstance(l, tf.keras.layers.Conv2D)]
                if convs:
                    return layer, convs[-1]

        raise ValueError(
            f"Could not find '{self.last_conv_layer}' in model. "
            f"Top-level layers: {[l.name for l in self.model.layers]}"
        )

    # ── Heatmap computation ────────────────────────────────────────────────────

    def _get_heatmap(self, img_array):
        """
        Grad-CAM using eager execution + tape.watch.

        WHY NOT tf.keras.Model(inputs=..., outputs=[conv_out, final_out]):
          Building a new Model requires both output tensors to trace back to
          the SAME input tensor.  Sequential's input_1 and MobileNetV2's
          input_2 are different Keras tensors in different graphs, so any
          Model spanning both raises 'Graph disconnected'.

        SOLUTION – split the forward pass at the conv layer:
          Step A)  Run  input_2  →  Conv_1  (stays inside MobileNetV2's graph).
                   Record conv_output as an EagerTensor and tell the tape to
                   watch it.
          Step B)  Continue computation  conv_output  →  final prediction
                   by calling each subsequent layer directly in eager mode.
          Step C)  tape.gradient(loss, conv_output) flows through the single,
                   continuously tape-tracked computation chain.
        """
        img_tensor = tf.cast(img_array, tf.float32)
        base_model, conv_layer = self._find_conv_layer()

        # ── Step A: build a safe extractor entirely within base_model's graph ──
        # conv_layer.output and base_model.input are in the SAME graph → safe.
        conv_extractor = tf.keras.Model(
            inputs=base_model.input,
            outputs=conv_layer.output
        )

        # Layers inside base_model that come AFTER the target conv layer
        layers_after_conv = []
        seen = False
        for layer in base_model.layers:
            if seen:
                layers_after_conv.append(layer)
            if layer is conv_layer:
                seen = True

        # Remaining layers in the outer Sequential that come after base_model
        outer_layers = [
            layer for layer in self.model.layers
            if layer is not base_model and not hasattr(layer, 'layers')
        ]

        # ── Steps B & C: single eager forward pass, tape watches conv_output ──
        with tf.GradientTape() as tape:
            # A: Get conv activations (EagerTensor)
            conv_output = conv_extractor(img_tensor, training=False)
            tape.watch(conv_output)          # <-- gradients will flow from here

            # B: Continue through the rest of base_model (e.g. BN, ReLU after Conv_1)
            x = conv_output
            for layer in layers_after_conv:
                x = layer(x, training=False)

            # Continue through outer Sequential layers (GAP, Dense, BN, Dropout…)
            for layer in outer_layers:
                x = layer(x, training=False)

            predictions = x
            loss = predictions[:, 0]

        # C: Gradient of loss w.r.t. conv activations
        grads = tape.gradient(loss, conv_output)

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_output = conv_output[0]

        heatmap = conv_output @ pooled_grads[..., tf.newaxis]

        heatmap = tf.squeeze(heatmap)

        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

        return heatmap.numpy()

    # ── Public helpers ─────────────────────────────────────────────────────────

    def overlay(self, original_img, img_array):
        """
        original_img : (224, 224, 3) uint8 RGB image
        img_array    : (1, 224, 224, 3) normalised float
        Saves gradcam_output.png and shows a side-by-side plot.
        """
        heatmap = self._get_heatmap(img_array)

        heatmap_resized = cv.resize(heatmap, (224, 224))
        heatmap_colored = cv.applyColorMap(
            np.uint8(255 * heatmap_resized), cv.COLORMAP_JET
        )
        heatmap_colored = cv.cvtColor(heatmap_colored, cv.COLOR_BGR2RGB)

        overlaid = cv.addWeighted(original_img, 0.6, heatmap_colored, 0.4, 0)

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(original_img)
        axes[0].set_title('Original Face')
        axes[0].axis('off')

        axes[1].imshow(overlaid)
        axes[1].set_title('Grad-CAM (where model looks)')
        axes[1].axis('off')

        plt.tight_layout()
        plt.savefig('gradcam_output.png')
        plt.show()

    def get_heatmap_array(self, img_array):
        return self._get_heatmap(img_array)