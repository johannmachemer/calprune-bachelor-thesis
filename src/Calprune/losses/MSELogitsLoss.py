import torch.nn as nn
import torch.nn.functional as F

class MSELogitsLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, output, target):
        if target.dim() != output.dim():
            num_classes = output.size(1)
            target = F.one_hot(target.long(), num_classes).movedim(-1, 1)
        target = target.to(dtype=output.dtype, device=output.device)
        return F.mse_loss(output, target)