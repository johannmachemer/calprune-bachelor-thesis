from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from pathlib import Path
from PIL import Image

class CUB200:
    def __init__(self, root='./data/CUB_200_2011', batch_size=32, shuffle=True, num_workers=8, img_size=224):
        """
        Initializes the CUB-200-2011 dataset class.

        Args:
            root (str): Path to CUB_200_2011 folder.
            batch_size (int): Batch size for DataLoader.
            shuffle (bool): Whether to shuffle the subset dataset.
            num_workers (int): Number of workers for data loading.
            img_size (int): Image Size (Standard 224 for ImageNet-Models).
        """
        self.root = Path(root)
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_transform = transforms.Compose([
            transforms.Resize(int(img_size * 1.1)),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        self.eval_transform = transforms.Compose([
            transforms.Resize(int(img_size * 1.1)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # --- Datasets ---
        self.train_dataset = self._create_split(train=True, transform=self.train_transform)
        self.eval_dataset  = self._create_split(train=False, transform=self.eval_transform)

        # --- Dataloader ---
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True
        )

        self.eval_loader = DataLoader(
            self.eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

    def _create_split(self, train: bool, transform):
        """Creates a CUB-Split-Dataset (train/test)"""
        images_file = self.root / "images.txt"
        labels_file = self.root / "image_class_labels.txt"
        split_file  = self.root / "train_test_split.txt"
        images_dir  = self.root / "images"

        # IDs → Relative Path
        id_to_relpath = {}
        with open(images_file, "r") as f:
            for line in f:
                img_id, relpath = line.strip().split()
                id_to_relpath[int(img_id)] = relpath

        # IDs → Label (1–200 → 0–199)
        id_to_label = {}
        with open(labels_file, "r") as f:
            for line in f:
                img_id, label = line.strip().split()
                id_to_label[int(img_id)] = int(label) - 1

        # IDs → Train/Test
        id_is_train = {}
        with open(split_file, "r") as f:
            for line in f:
                img_id, is_train = line.strip().split()
                id_is_train[int(img_id)] = (is_train == "1")

        samples = []
        for img_id in id_to_relpath.keys():
            if id_is_train[img_id] == train:
                path = images_dir / id_to_relpath[img_id]
                label = id_to_label[img_id]
                samples.append((path, label))

        return _CUBSubset(samples, transform)

    def get_train_loader(self):
        return self.train_loader

    def get_eval_loader(self):
        return self.eval_loader


class _CUBSubset(Dataset):
    """Internal Dataset-Wrapper for CUB 200 2011."""
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, label
