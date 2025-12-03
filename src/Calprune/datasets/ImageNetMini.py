import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

class ImageNetMini:
    def __init__(
        self,
        root_train='imagenet-mini/imagenet-mini/train',
        root_eval='imagenet-mini/imagenet-mini/val',
        batch_size=32,
        subset_ratio=0.01,
        shuffle=False,
        subset_shuffle=True,
        num_workers=16,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=True,
    ):
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Train dataset and loader
        self.train_dataset = datasets.ImageFolder(root=root_train, transform=self.transform)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )

        subset_size = int(subset_ratio * len(self.train_dataset))
        random_indices = torch.randperm(len(self.train_dataset))[:subset_size]
        self.train_subset_dataset = Subset(self.train_dataset, random_indices)
        self.train_subset_loader = DataLoader(
            self.train_subset_dataset,
            batch_size=batch_size,
            shuffle=subset_shuffle,
            num_workers=num_workers,
        )

        # Eval dataset and loader
        self.eval_dataset = datasets.ImageFolder(root=root_eval, transform=self.transform)
        self.eval_loader = DataLoader(
            self.eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

    def get_train_loader(self):
        return self.train_loader

    def get_train_subset_loader(self):
        return self.train_subset_loader

    def get_eval_loader(self):
        return self.eval_loader
