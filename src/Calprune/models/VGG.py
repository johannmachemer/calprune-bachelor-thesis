import torch.nn as nn
from torchvision import models
from torchvision.models import VGG16_Weights
import timm
import detectors
import torch

class VGG16(nn.Module):
    def __init__(self, pretrained=False, index = 0):
        super().__init__()
        self.model = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None)

    def forward(self, x):
        return self.model(x)
    
class CUBVGG16(nn.Module):
    def __init__(self, pretrained = True, index = 0, num_classes = 200):
        super().__init__()
        model = VGG16()
        in_features = model.model.classifier[6].in_features
        model.model.classifier[6] = nn.Linear(in_features, 200)
        model.load_state_dict(torch.load("./models/VGG16_CUB.pth"))
        self.model = model
    def forward(self,x):
        return self.model(x)
    
def CifarVGG16(pretrained = False, index = 0, num_classes = 10):
    if(num_classes == 10):
        if(index == 0):
            model = timm.create_model("vgg16_bn_cifar10", pretrained=pretrained, num_classes=10)
        else:
            raise NotImplementedError("Only index 0 is supported for CifarVGG16")
    elif(num_classes == 100):
        if(index == 0):
            model = timm.create_model("vgg16_bn_cifar100", pretrained=pretrained, num_classes=100)
        else:
            raise NotImplementedError("Only index 0 is supported for CifarVGG16")
        
    return model
