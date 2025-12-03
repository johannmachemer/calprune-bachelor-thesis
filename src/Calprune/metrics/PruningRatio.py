from .Metric import Metric


class PruningRatio(Metric):
    """
    Metric for calculating the pruning ratio of a model.

    This class extends ``Metrics`` and computes the percentage of pruned weights in a model.

    Methods:
        calculate(model): Computes the pruning ratio of the given model.
    """

    def __init__(self):
        """
        Initializes the PruningRatio class.

        Inherits from the ``Metrics`` base class and sets the computation device.
        """
        super().__init__()

    def calculate(self, model, loader):
        """
        Computes the pruning ratio of the given model.

        Args:
            model (torch.nn.Module): The neural network model to analyze.

        Returns:
            float: The percentage of pruned weights in the model.
        """

        total_weights = 0
        pruned_weights = 0

        for name, param in model.named_parameters():
            if param.requires_grad:
                if "weight" in name:
                    total_weights += param.numel()
                    epsilon = (
                        0.0
                    )
                    pruned_weights += (param.data.abs() <= epsilon).sum().item()

        pruned_percent = (pruned_weights / total_weights) * 100
        return pruned_percent
