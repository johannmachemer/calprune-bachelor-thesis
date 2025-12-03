import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import pandas as pd
from PIL import Image
import os

class ImageNetValDataset(torch.utils.data.Dataset):
    def __init__(self, val_dir, label_csv, transform=None):
        self.val_dir = val_dir
        self.labels_df = pd.read_csv(label_csv)
        self.transform = transform or transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.image_to_synset = {
            row["ImageId"] + ".JPEG": row["PredictionString"].split()[0]
            for _, row in self.labels_df.iterrows()
        }


        self.classes = sorted(set(self.image_to_synset.values()))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.samples = [
            (img, self.class_to_idx[self.image_to_synset[img]])
            for img in self.image_to_synset
            if os.path.exists(os.path.join(val_dir, img))
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        path = os.path.join(self.val_dir, filename)
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
    



class ImageNet:
    def __init__(self, root_train='/workspace/data/local/imagenet/train',
                 root_eval='/workspace/data/local/imagenet/val',
                 label_csv_eval='/workspace/data/local/imagenet/LOC_val_solution.csv',
                 batch_size=32, subset_ratio=0.001, shuffle=False, subset_shuffle=True, num_workers=16, prefetch_factor=4, pin_memory=True, persistent_workers=True):

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Train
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
        self.train_subset_loader = DataLoader(self.train_subset_dataset, batch_size=batch_size, shuffle=subset_shuffle, num_workers=num_workers)

        # Eval
        self.eval_dataset = ImageNetValDataset(val_dir=root_eval, label_csv=label_csv_eval, transform=self.transform)
        self.eval_loader = DataLoader(self.eval_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


    def get_train_loader(self):
        return self.train_loader

    def get_train_subset_loader(self):
        return self.train_subset_loader

    def get_eval_loader(self):
        return self.eval_loader