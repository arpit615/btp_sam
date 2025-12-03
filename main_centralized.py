import torch
from torch.utils.data import DataLoader
from src.datasets.oasis_dataset import OasisDataset
from src.utils.transform import get_transforms
from src.models.resnet_classifier import ResNetClassifier
from src.models.vit_classifier import ViTClassifier
from src.models.hybrid_resnet_vit import HybridResNetViT
from src.training.train_centralized import fit

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_transform = get_transforms('train')
    val_transform = get_transforms('val')

    root_path = r"C:/Users/Arpit Sreesh Kamath/Downloads/oasis/oasis"

    train_dataset = OasisDataset(root_dir=root_path, transform=train_transform)
    val_dataset = OasisDataset(root_dir=root_path, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    #model = ResNetClassifier(num_classes=4)
    #model = ViTClassifier(num_classes=4)
    # Initialize the Hybrid ResNet + ViT model
    model = HybridResNetViT(num_classes=4)
    model = model.to(device)  # Move model to GPU or CPU

    #Start training the model
    fit(model, train_loader, val_loader, num_epochs=10, lr=0.001, device=device)


if __name__ == "__main__":
    main()
