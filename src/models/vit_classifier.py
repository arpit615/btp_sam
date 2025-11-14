import torch
import torch.nn as nn
import timm  # PyTorch Image Models library

class ViTClassifier(nn.Module):
    def __init__(self, num_classes=4):
        super(ViTClassifier, self).__init__()

        # Load the pre-trained ViT model from timm
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=True)

        # Replace the classifier head to match our number of classes
        self.vit.head = nn.Linear(self.vit.head.in_features, num_classes)

    def forward(self, x):
        return self.vit(x)
