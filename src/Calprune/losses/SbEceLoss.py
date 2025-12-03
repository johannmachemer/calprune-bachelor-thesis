import torch
import torch.nn as nn

class SbEceLoss(nn.Module):
    """
    Soft-binned Expected Calibration Error (SB-ECE) Loss.
    """
    def __init__(self, soft_binning_bins=15, soft_binning_temp=0.01, debug=False):
        super().__init__()
        self.soft_binning_bins = soft_binning_bins
        self.soft_binning_temp = soft_binning_temp
        self.debug = debug

    def forward(self, predictions, labels):

        """
        predictions: either (N,) confidences or (N, num_classes) logits
        labels: ground-truth class indices (int64, shape (N,))
        """

        if predictions.ndim == 2 and predictions.size(1) > 1:
            probs = torch.softmax(predictions, dim=1)
            confidences, predicted = probs.max(dim=1)
            labels = (predicted == labels).float()
            predictions = confidences
        elif predictions.ndim == 1 and labels.ndim == 1:
            labels = labels.float()
        else:
            raise ValueError("Unsupported input shapes for SbEceLoss")
        
        if self.debug:
            print("Predictions shape: ", predictions.shape)
            print("Labels shape: ", labels.shape)

        
        soft_binning_anchors = torch.linspace(
            1.0 / (2.0 * self.soft_binning_bins),
            1.0 - 1.0 / (2.0 * self.soft_binning_bins),
            self.soft_binning_bins,
            device=predictions.device,
            dtype=predictions.dtype
        )

        if self.debug:
            print("Bins center: ", soft_binning_anchors)

        predictions = predictions.view(-1, 1)
        soft_binning_anchors = soft_binning_anchors.view(1, -1)
        labels = labels.view(-1, 1)

        bin_squared_diffs = -((predictions - soft_binning_anchors) ** 2) / self.soft_binning_temp
        bin_membership = torch.softmax(bin_squared_diffs, dim=1)

        if self.debug:
            print("Bin membership shape: ", bin_membership.shape)

        del bin_squared_diffs

        samples_per_bin = torch.sum(bin_membership, dim=0)

        if self.debug:
            print("Samples per bin: ", samples_per_bin)

        confidence_weighted = bin_membership * predictions
        confidence_per_bin = torch.divide(
            torch.sum(confidence_weighted, dim=0),
            samples_per_bin
        )
        del confidence_weighted

        if self.debug:
            print("Confidence per bin: ", confidence_per_bin)

        accuracy_weighted = bin_membership * labels
        acc_per_bin = torch.divide(
            torch.sum(accuracy_weighted, dim=0),
            samples_per_bin
        )
        del accuracy_weighted
        del bin_membership

        if self.debug:
            print("Accuracy per bin: ", acc_per_bin)

        bin_weights = samples_per_bin / samples_per_bin.sum()

        if self.debug:
            print("Bin weights: ", bin_weights)

        bin_diff_squared = (confidence_per_bin - acc_per_bin) ** 2
        weighted_errors = bin_weights * bin_diff_squared
        sb_ece = torch.sqrt(torch.sum(weighted_errors))
        
        del bin_diff_squared, weighted_errors, bin_weights, samples_per_bin

        return sb_ece