from collections import OrderedDict
from .Metric import Metric
import torch


class LayerwiseFilterPruningRatio(Metric):
    """
    Calculates the pruning ratio per convolutional layer.

    Returns an OrderedDict that maps ``layer_name`` to the percentage of filters
    whose weights are entirely zeroed out.
    """

    def __init__(self, return_percent: bool = True):
        super().__init__()
        self.return_percent = return_percent

    def calculate(self, model, loader):
        """
        Args:
            model (torch.nn.Module): Model to inspect.
            loader: Unused, kept for interface compatibility.

        Returns:
            OrderedDict[str, float]: Mapping of layer names to pruning percentage.
        """
        ratios = OrderedDict()
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    weights = module.weight.detach()
                    num_filters = weights.size(0)
                    if num_filters == 0:
                        ratios[name] = 0.0
                        continue
                    pruned_mask = torch.all(weights.view(num_filters, -1) == 0, dim=1)
                    pruned_count = int(pruned_mask.sum().item())
                    ratio = pruned_count / float(num_filters)
                    if self.return_percent:
                        ratio *= 100.0
                    ratios[name] = float(ratio)
        return ratios
