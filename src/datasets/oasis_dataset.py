import os
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class OasisDataset(Dataset):
    def __init__(self, root_dir, transform=None):

        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['Non demented 0', 'Very mild Dementia 1', 'Mild dementia 2', 'Moderate dementia 3']
        self.image_paths = []
        self.labels = []

        # Walk through the root directory and collect image paths and labels
        for idx, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            for img_name in os.listdir(class_dir):
                if img_name.endswith('.jpg'):
                    self.image_paths.append(os.path.join(class_dir, img_name))
                    self.labels.append(idx)  # Label is the index of the class in the classes list

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Open image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        # Apply transformations if any
        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label
