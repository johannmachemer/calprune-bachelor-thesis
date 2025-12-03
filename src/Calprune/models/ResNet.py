import torch.nn as nn
from torchvision import models
import torch.nn.functional as F
import timm
import json
from pathlib import Path
import torch

class ResNet18(nn.Module):
    def __init__(self, pretrained=False, index = 0):
        super().__init__()
        self.model = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)

    def forward(self, x):
        return self.model(x)
    
class CUBResNet18(nn.Module):
    def __init__(self, pretrained = True, index = 0, num_classes = 200):
        super().__init__()
        model = ResNet18()
        in_features = model.model.fc.in_features
        model.model.fc = nn.Sequential(
            nn.Linear(in_features, 200)
        )
        model.load_state_dict(torch.load("./models/ResNet18_CUB.pth"))
        self.model = model
    def forward(self,x):
        return self.model(x)


class ResNet34(nn.Module):
    def __init__(self, pretrained=False, index = 0):
        super().__init__()
        self.model = models.resnet34(weights='IMAGENET1K_V1' if pretrained else None)

    def forward(self, x):
        return self.model(x)

class ResNet50(nn.Module):
    def __init__(self, pretrained=False, index = 0, num_classes=1000):
        super().__init__()

        if(index == 0):
            self.model = models.resnet50(weights='IMAGENET1K_V2' if pretrained else None)
        elif index == 1:
            self.model = timm.create_model("resnet50.a1_in1k", pretrained=True)
        elif index == 2:
            self.model = timm.create_model("resnet50.a2_in1k", pretrained=True)

        if num_classes != 1000:
            backbone = getattr(self.model, "model", self.model)

            # Open chosen classes
            sel_path = Path("/root/git/Pruning-for-Calibration/src/Calprune/datasets/ImageNet-100-Label.json")
            sel = json.load(open(sel_path, "r"))

            # stable order
            target_wnids = sorted(sel.keys())

            with open("/root/git/Pruning-for-Calibration/src/Calprune/datasets/ImageNet-class-index.json", "r") as f:
                class_index = json.load(f)
            
            # build dicts
            idx2wnid = {int(k): v[0] for k, v in class_index.items()}
            wnid2idx = {v: k for k, v in idx2wnid.items()}

            # compute target indices
            keep = torch.tensor([wnid2idx[w] for w in target_wnids], dtype=torch.long)

            # get target weights
            old_fc = backbone.fc  # Linear(in_features, 1000)
            in_dim = old_fc.in_features

            with torch.no_grad():
                W = old_fc.weight[keep].clone()  # (100, in_dim)
                b = old_fc.bias[keep].clone()    # (100,)

            # insert weights
            backbone.fc = torch.nn.Linear(in_dim, len(keep))
            with torch.no_grad():
                backbone.fc.weight.copy_(W)
                backbone.fc.bias.copy_(b)


    def forward(self, x):
        return self.model(x)


class ResNet101(nn.Module):
    def __init__(self, pretrained=False, index = 0):
        super().__init__()
        self.model = models.resnet101(weights='IMAGENET1K_V2' if pretrained else None)

    def forward(self, x):
        return self.model(x)

class ResNet152(nn.Module):
    def __init__(self, pretrained=False, index = 0):
        super().__init__()
        self.model = models.resnet152(weights='IMAGENET1K_V2' if pretrained else None)

    def forward(self, x):
        return self.model(x)