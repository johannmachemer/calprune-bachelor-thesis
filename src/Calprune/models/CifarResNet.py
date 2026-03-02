import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import detectors


def CifarResNet18(pretrained=False, index = 0, num_classes=10):
    if(num_classes == 10):
        if(index == 0):
            model = timm.create_model("resnet18_cifar10", pretrained=pretrained, num_classes=10)
        elif(index == 1):
            model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=True)
        else:
            raise NotImplementedError("Only index 0 and 1 are supported for CifarResNet18")
    elif(num_classes == 100):
        if(index == 0):
            model = timm.create_model("resnet18_cifar100", pretrained=pretrained, num_classes=100)
        elif(index == 1):
            model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar100_resnet20", pretrained=pretrained)
        else:
            raise NotImplementedError("Only index 0 and 1 are supported for CifarResNet18")
        
    return model


def CifarResNet50(pretrained=False, index = 0, num_classes=10):
    if(num_classes == 10):
        if(index == 0):
            model = timm.create_model("resnet50_cifar10", pretrained=pretrained, num_classes=10)
        elif(index == 1):
            model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet56", pretrained=True)
        else:
            raise NotImplementedError("Only index 0 and 1 are supported for CifarResNet50")
    elif(num_classes == 100):
        if(index == 0):
            model = timm.create_model("resnet50_cifar100", pretrained=pretrained, num_classes=100)
        elif(index == 1):
            model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar100_resnet56", pretrained=pretrained)
        else:
            raise NotImplementedError("Only index 0 and 1 are supported for CifarResNet50")
        

    return model