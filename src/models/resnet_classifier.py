import torch
import torch.nn as nn
import torchvision.models as models


class ResNetClassifier(nn.Module):
    def __init__(self, num_classes=4):
        super(ResNetClassifier, self).__init__()

        # Load a pre-trained ResNet18 model
        self.resnet = models.resnet18(pretrained=True)

        # Replace the fully connected layer to match our number of classes
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x):
        return self.resnet(x)
