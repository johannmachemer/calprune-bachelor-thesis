import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

class CIFAR100:
    def __init__(self, batch_size=32, subset_ratio=0.01, shuffle=False, subset_shuffle=True, num_workers=16):
        """
        Initializes the CIFAR100 dataset class.

        Args:
            batch_size (int): Batch size for the data loaders.
            subset_ratio (float): Ratio of the dataset to use as a subset.
            shuffle (bool): Whether to shuffle the full dataset.
            subset_shuffle (bool): Whether to shuffle the subset dataset.
            num_workers (int): Number of workers for data loading.
        """
        self.train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.247, 0.243, 0.261]),
        ])

        self.eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.247, 0.243, 0.261]),
        ])

        # Full dataset loader
        self.dataset = datasets.CIFAR100(root='./data', train=True, download=True, transform=self.train_transform)
        self.loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

        # Subset dataset loader
        subset_size = int(subset_ratio * len(self.dataset))
        random_indices = torch.randperm(len(self.dataset))[:subset_size]
        self.subset_dataset = Subset(self.dataset, random_indices)
        self.subset_loader = DataLoader(self.subset_dataset, batch_size=batch_size, shuffle=subset_shuffle, num_workers=num_workers)

        # Eval dataset loader
        self.eval_dataset = datasets.CIFAR100(root='./data', train=False, download=True, transform=self.eval_transform)
        self.eval_loader = DataLoader(self.eval_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    def get_train_loader(self):
        return self.loader

    def get_train_subset_loader(self):
        return self.subset_loader

    def get_eval_loader(self):
        return self.eval_loader
