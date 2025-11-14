import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from src.datasets.oasis_dataset import OasisDataset
from src.utils.transform import get_transforms


def test_oasis_dataset():
    # Path to the Oasis dataset (adjust with your path)
    oasis_data_path = "C:/Users/Arpit Sreesh Kamath/Downloads/oasis/oasis"

    # Define transforms for test
    transform = get_transforms(phase='val')  # Use validation transforms here

    # Load the dataset
    dataset = OasisDataset(root_dir=oasis_data_path, transform=transform)

    # Check the number of samples
    print(f"Number of samples in the dataset: {len(dataset)}")

    # Create a DataLoader to batch the dataset
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    # Get a batch of data
    images, labels = next(iter(dataloader))  # Get the first batch of images and labels

    print(f"Batch shape: {images.shape}")
    print(f"Labels: {labels}")

    # Visualize the first few images in the batch
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.ravel()

    for i in range(8):
        axes[i].imshow(images[i].permute(1, 2, 0))  # Convert from (C, H, W) to (H, W, C)
        axes[i].set_title(f"Label: {labels[i].item()}")
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    test_oasis_dataset()
