import os
import json
import torch
import pandas as pd
from PIL import Image
from typing import List, Dict, Optional
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ---------- Helpers ----------

def load_imagenet100_labelmap(json_path: str):
    """
    Expects JSON like: {"n01440764": "tench, Tinca tinca", ...} for 100 classes.
    Returns:
      whitelist_synsets: sorted list of synset ids (stable order)
      synset_to_name: dict synset -> human readable name
    """
    with open(json_path, "r") as f:
        synset_to_name: Dict[str, str] = json.load(f)
    whitelist_synsets: List[str] = sorted(synset_to_name.keys())
    return whitelist_synsets, synset_to_name


class FilteredImageFolder(datasets.ImageFolder):
    """
    Wraps torchvision.datasets.ImageFolder and filters it down to a whitelist of synsets (folder names).
    Remaps targets to [0..len(whitelist)-1] and updates classes/class_to_idx accordingly.
    """

    def __init__(self, root: str, whitelist_synsets: List[str], transform=None):
        super().__init__(root=root, transform=transform)

        # classes in the original ImageFolder (folder names = synsets)
        original_classes: List[str] = self.classes
        original_class_to_idx: Dict[str, int] = self.class_to_idx

        # keep only classes that exist both in whitelist and on disk
        allowed_classes = [c for c in whitelist_synsets if c in original_class_to_idx]
        if len(allowed_classes) < len(whitelist_synsets):
            missing = sorted(set(whitelist_synsets) - set(allowed_classes))
            if missing:
                print(f"[FilteredImageFolder] Warning: {len(missing)} classes from whitelist not found on disk (e.g. {missing[:5]} ...)")

        # Build new mapping 0..K-1
        new_class_to_idx = {c: i for i, c in enumerate(allowed_classes)}
        new_samples = []
        new_targets = []

        for path, target in self.samples:
            cls_name = original_classes[target]
            if cls_name in new_class_to_idx:
                new_samples.append((path, new_class_to_idx[cls_name]))
                new_targets.append(new_class_to_idx[cls_name])

        # Overwrite attributes to reflect filtered subset
        self.classes = allowed_classes
        self.class_to_idx = new_class_to_idx
        self.samples = new_samples
        self.targets = new_targets


class ImageNetValSubsetDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        val_dir: str,
        label_csv: str,
        whitelist_synsets: List[str],
        synset_order: Optional[List[str]] = None,
        transform=None,
    ):
        self.val_dir = val_dir
        self.labels_df = pd.read_csv(label_csv)

        self.transform = transform or transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        image_to_synset_all = {
            f"{row['ImageId']}.JPEG": str(row['PredictionString']).split()[0]
            for _, row in self.labels_df.iterrows()
        }

        self.classes = list(synset_order) if synset_order is not None else sorted(whitelist_synsets)
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        whitelist_set = set(whitelist_synsets)

        self.samples = []
        for img, syn in image_to_synset_all.items():
            if syn in whitelist_set:
                p = os.path.join(val_dir, img)
                if os.path.exists(p):
                    self.samples.append((img, self.class_to_idx[syn]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        path = os.path.join(self.val_dir, filename)
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label



class ImageNet100:
    """
    Train/Eval loaders for ImageNet-100 subset driven by a JSON label map.
    """

    def __init__(
        self,
            label_json_path: str = '/root/git/Pruning-for-Calibration/src/Calprune/datasets/ImageNet-100-Label.json',
            root_train: str = '/workspace/data/local/imagenet/train',
            root_eval: str = '/workspace/data/local/imagenet/val',
            label_csv_eval: Optional[str] = '/workspace/data/local/imagenet/LOC_val_solution.csv',
            use_val_csv: bool = True,
            batch_size: int = 32,
            subset_ratio: float = 0.001,
            shuffle: bool = False,
            subset_shuffle: bool = True,
            num_workers: int = 16,
            prefetch_factor: int = 4,
            pin_memory: bool = True,
            persistent_workers: bool = True,
    ):
        self.whitelist_synsets, self.synset_to_name = load_imagenet100_labelmap(label_json_path)
        self.num_classes = len(self.whitelist_synsets)

        self.classes = list(self.whitelist_synsets)
        self.class_to_idx = {s: i for i, s in enumerate(self.classes)}

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        self.train_dataset = FilteredImageFolder(
            root=root_train,
            whitelist_synsets=self.whitelist_synsets,
            transform=self.transform
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )

        subset_size = max(1, int(subset_ratio * len(self.train_dataset))) if subset_ratio > 0 else len(self.train_dataset)
        random_indices = torch.randperm(len(self.train_dataset))[:subset_size]
        self.train_subset_dataset = Subset(self.train_dataset, random_indices)
        self.train_subset_loader = DataLoader(
            self.train_subset_dataset,
            batch_size=batch_size,
            shuffle=subset_shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=False,
        )

        if use_val_csv:
            if not label_csv_eval:
                raise ValueError("use_val_csv=True requires label_csv_eval path.")
            self.eval_dataset = ImageNetValSubsetDataset(
                val_dir=root_eval,
                label_csv=label_csv_eval,
                whitelist_synsets=self.whitelist_synsets,
                synset_order=self.classes,
                transform=self.transform
            )
        else:
            self.eval_dataset = FilteredImageFolder(
                root=root_eval,
                whitelist_synsets=self.whitelist_synsets,
                transform=self.transform
            )

        self.eval_loader = DataLoader(
            self.eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=False,
        )

    def get_train_loader(self):
        return self.train_loader

    def get_train_subset_loader(self):
        return self.train_subset_loader

    def get_eval_loader(self):
        return self.eval_loader
