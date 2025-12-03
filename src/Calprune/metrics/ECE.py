from netcal.metrics import ECE as NetcalECE
from .Metric import Metric
import torch
from torch.nn.functional import softmax

class ECE(Metric):

    def __init__(self, bins):
        """
        Initializes the ECE class with the number of bins.

        Args:
            bins (int): The number of bins to use for calibration.
        """
        super().__init__()
        self.bins = bins

    def calculate(self, model, loader):
        """
        Computes the Expected Calibration Error (ECE) directly from the model and data loader.

        Args:
            model (torch.nn.Module): The model to evaluate.
            loader (torch.utils.data.DataLoader): The data loader for evaluation.
        Returns:
            float: The ECE value.
        """
        model.eval()

        logits_list = []
        labels_list = []

        for inputs, labels in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.no_grad():
                logits = model(inputs)

            logits_list.append(logits.detach().cpu())
            labels_list.append(labels.detach().cpu())

        logits = torch.cat(logits_list, dim=0)
        labels = torch.cat(labels_list, dim=0)

        probs = softmax(logits, dim=1)

        ece_calculator = NetcalECE(bins=self.bins)
        ece_score = ece_calculator.measure(probs.numpy(), labels.numpy())

        return ece_score


