from .Metric import Metric
import torch


class FilterPruningRatio(Metric):
    """
    Metric for calculating the filter pruning ratio of a model.

    This class extends ``Metrics`` and computes the percentage of pruned filters in a model.
    A filter is considered pruned if all its weights are zero.

    Methods:
        calculate(model): Computes the filter pruning ratio of the given model.
    """

    def __init__(self):
        """
        Initializes the FilterPruningRatio class.

        Inherits from the ``Metrics`` base class and sets the computation device.
        """
        super().__init__()

    def calculate(self, model, loader):
        """
        Computes the filter pruning ratio of the given model.

        Args:
            model (torch.nn.Module): The neural network model to analyze.
            loader: Data loader (not used for this metric, but kept for interface consistency).

        Returns:
            float: The percentage of pruned filters in the model.
        """

        total_filters = 0
        pruned_filters = 0

        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):

                num_filters = module.weight.size(0)
                total_filters += num_filters
                
                for filter_idx in range(num_filters):
                    filter_weights = module.weight.data[filter_idx]
                    
                    if torch.all(filter_weights == 0):
                        pruned_filters += 1

        if total_filters == 0:
            return 0.0
            
        pruned_percent = (pruned_filters / total_filters) * 100
        return pruned_percent