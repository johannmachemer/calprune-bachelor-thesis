import torch.nn as nn
from .SbEceLoss import SbEceLoss

class CombinedSbEceLoss(nn.Module):
    def __init__(self, base_loss_fn, lambda_ece=0.1, **kwargs):
        """
        Combines base_loss_fn with SbEceLoss.
        Args:
            base_loss_fn: nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss(), ...
            lambda_ece: weighting factor for the SbEceLoss component.
        """
        super().__init__()
        self.base_loss = base_loss_fn
        self.ece_loss = SbEceLoss(**kwargs)
        self.lambda_ece = lambda_ece

    def forward(self, predictions, targets):
        base = self.base_loss(predictions, targets)
        ece = self.ece_loss(predictions, targets)
        return base + self.lambda_ece * ece
