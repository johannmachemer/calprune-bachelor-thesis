from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import FakeData

class FakeDataSet:
    def __init__(self, length=32, image_size=(3, 224, 224), num_classes=10, batch_size=32, shuffle=False):
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Train dataset and loader
        self.train_dataset = FakeData(size=length, image_size=image_size, num_classes=num_classes, transform=self.transform)
        self.train_loader = DataLoader(self.train_dataset, batch_size=batch_size, shuffle=shuffle)

        # Eval dataset and loader
        self.eval_dataset = FakeData(size=length, image_size=image_size, num_classes=num_classes, transform=self.transform)
        self.eval_loader = DataLoader(self.eval_dataset, batch_size=batch_size, shuffle=False)

    def get_train_loader(self):
        return self.train_loader

    def get_eval_loader(self):
        return self.eval_loader
