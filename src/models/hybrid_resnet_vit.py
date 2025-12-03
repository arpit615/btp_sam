import torch
import torch.nn as nn
import torchvision.models as models
import timm  # PyTorch Image Models library


class HybridResNetViT(nn.Module):
    def __init__(self, num_classes: int = 4):
        super(HybridResNetViT, self).__init__()

        # ---------------- ResNet backbone ----------------
        # Load the pre-trained ResNet model (e.g., ResNet18)
        self.resnet = models.resnet18(pretrained=True)

        # Get the ResNet feature dimension BEFORE replacing the fc layer
        # This is an int (e.g. 512 for ResNet18)
        resnet_out_dim: int = int(self.resnet.fc.in_features)

        # Remove the final fully connected layer so we get feature vectors
        self.resnet.fc = nn.Identity()

        # ---------------- ViT backbone ----------------
        # Load the pre-trained ViT model from timm
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=True)

        # Prefer num_features if available (timm convention), else fall back to head.in_features.
        # Both are ints; we cast to int explicitly so the type checker stops whining.
        vit_out_dim: int = int(
            getattr(self.vit, "num_features", getattr(self.vit.head, "in_features"))
        )

        # Replace the classifier head to use ViT only as a feature extractor
        self.vit.head = nn.Identity()

        # ---------------- Fusion head ----------------
        # Fully connected layer to combine the features from ResNet and ViT

        # self.fc = nn.Linear(self.resnet.fc.in_features + self.vit.head.in_features, num_classes)
        # ^^^ OLD LINE (problematic for the IDE because after replacing fc/head with Identity,
        #     those modules no longer expose in_features in a cleanly typed way)

        # NEW: use the cached integer feature dimensions instead
        self.fc = nn.Linear(resnet_out_dim + vit_out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract features from ResNet
        resnet_features = self.resnet(x)          # shape: (B, resnet_out_dim)

        # Extract features from ViT
        vit_features = self.vit(x)                # shape: (B, vit_out_dim)

        # Concatenate ResNet and ViT features along the feature dimension
        combined_features = torch.cat(
            (resnet_features, vit_features), dim=1
        )  # shape: (B, resnet_out_dim + vit_out_dim)

        # Pass combined features through the final fully connected layer
        output = self.fc(combined_features)       # shape: (B, num_classes)

        return output
