import torch
import torch.nn as nn

from model import model_dict


class FullClassifier(nn.Module):
    """The common single-head classifier used by every conventional baseline."""

    def __init__(self, model_backbone: str, num_classes: int):
        super().__init__()
        if model_backbone not in model_dict:
            raise ValueError(f"Unsupported backbone: {model_backbone}")

        model_factory, embedding_dim = model_dict[model_backbone]
        self.model_backbone = model_backbone
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.encoder = model_factory()
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, images):
        embeddings = self.encoder(images)
        logits = self.classifier(embeddings)
        return embeddings, logits


def build_full_classifier(model_backbone: str, num_classes: int):
    return FullClassifier(model_backbone=model_backbone, num_classes=num_classes)

