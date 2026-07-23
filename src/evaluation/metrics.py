import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, classification_report, roc_auc_score, roc_curve, f1_score)

import seaborn as sns

class Evaluator:

    def __init__(self, model):
        self.model = model
    
    def evaluate(self, test_dataset):

        all_labels = []
        all_probs = []

        for images , labels in test_dataset:

            probs = self.model.predict(images, verbose = 0)
            all_probs.extend(probs.flatten())
            all_labels.extend(labels)
        
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        all_preds = (all_probs > 0.5).astype(int)

        print("\n=======EVALUATION RESULTS=======")
        print(f"AUC-ROC: {roc_auc_score(all_labels, all_probs):.4f}")
        print(f"F1 Score: {f1_score(all_labels, all_preds):.4f} ")
        print('\nClassification Report:')
        print(classification_report(all_labels, all_preds, target_names=['Real', 'Fake']))

        self._plot_confusion_matrix(all_labels, all_preds)
        self._plot_roc_curve(all_labels, all_probs)

        return all_probs, all_preds
    
    def _plot_confusion_matrix(self, labels, preds):
        cm = confusion_matrix(labels, preds)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt = 'd', cmap = 'Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        plt.show()
        print('Saved: confusion_matrix.png')
    
    def _plot_roc_curve(self, labels, probs):
        fpr, tpr, _ = roc_curve(labels, probs)
        auc = roc_auc_score(labels, probs)
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, label = f'AUC = {auc:.4f}')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.tight_layout()
        plt.savefig('roc_curve.png')
        plt.show()
        print('Saved: roc_curve.png')


class VideoEvaluator:
    def __init__(self, model):
        self.model = model

    def evaluate(self, test_dataset):
        all_labels = []
        all_probs = []

        for sequences, labels in test_dataset:
            probs = self.model.predict(sequences, verbose=0)
            all_probs.extend(probs.flatten())
            all_labels.extend(labels)

        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        all_preds = (all_probs > 0.5).astype(int)

        print("\n===== VIDEO MODEL EVALUATION =====")
        print(f"AUC-ROC:  {roc_auc_score(all_labels, all_probs):.4f}")
        print(f"F1 Score: {f1_score(all_labels, all_preds):.4f}")
        print(classification_report(
            all_labels, all_preds,
            target_names=['Real', 'Fake']
        ))

        self._plot_confusion_matrix(all_labels, all_preds)
        self._plot_roc_curve(all_labels, all_probs)

    def plot_frame_confidence(self, model, video_sequence):
        """
        Shows per-frame confidence across the video
        This is the timeline visualization for the Streamlit app
        """
        # build a model that outputs per-frame features
        # run image model on each frame individually
        frame_scores = []

        for i in range(video_sequence.shape[0]):
            frame = video_sequence[i:i+1]  # (1, 224, 224, 3)
            score = model.predict(frame, verbose=0)[0][0]
            frame_scores.append(score)

        plt.figure(figsize=(12, 4))
        plt.plot(frame_scores, color='red', linewidth=2)
        plt.axhline(y=0.5, color='black', linestyle='--', label='Decision boundary')
        plt.fill_between(
            range(len(frame_scores)),
            frame_scores,
            0.5,
            where=[s > 0.5 for s in frame_scores],
            color='red', alpha=0.3, label='Likely Fake'
        )
        plt.fill_between(
            range(len(frame_scores)),
            frame_scores,
            0.5,
            where=[s <= 0.5 for s in frame_scores],
            color='green', alpha=0.3, label='Likely Real'
        )
        plt.xlabel('Frame Index')
        plt.ylabel('Fake Confidence Score')
        plt.title('Per-Frame Deepfake Confidence Timeline')
        plt.legend()
        plt.tight_layout()
        plt.savefig('frame_timeline.png')
        plt.show()