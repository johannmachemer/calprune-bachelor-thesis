import copy
import math
import torch
import torch.nn as nn

from .PruningMethod import PruningMethod


class MagnitudePrune(PruningMethod):
    """Magnitude-based pruning method"""

    def __init__(self, loader, ft_loader, pruning_type: str = "structured"):
        super().__init__()
        self.loader = loader
        self.ft_loader = ft_loader
        self.pruning_type = pruning_type
        self.fine_tune_loss = nn.CrossEntropyLoss()

    def prune(self, model, iterations, pruning_ratio_per_iteration, ft_epochs=10, ft_lr=1e-2, **_):
        if self.pruning_type == "unstructured":
            raise NotImplementedError("Unstructured magnitude pruning is not implemented anymore.")
        return self._prune_structured(model, iterations, pruning_ratio_per_iteration, ft_epochs, ft_lr)

    def _prune_structured(self, model, iterations, pruning_ratio_per_iteration, ft_epochs, ft_lr):
        model = copy.deepcopy(model).to(self.device).eval()
        state_dicts = [copy.deepcopy(model.state_dict())]

        for iteration in range(iterations):
            print(f"\n=== PRUNING ITERATION {iteration + 1}/{iterations} (Magnitude) ===")
            to_prune = self._collect_local_prune_targets(model, pruning_ratio_per_iteration)
            if not to_prune:
                print("Keine aktiven Filter mehr zum Prunen vorhanden.")
                break

            self._apply_structured_pruning(model, to_prune)
            self.fine_tune(model, self.ft_loader, self.fine_tune_loss, epochs=ft_epochs, lr=ft_lr)
            state_dicts.append(copy.deepcopy(model.state_dict()))

            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

        return state_dicts

    def _collect_local_prune_targets(self, model: nn.Module, pruning_ratio_per_iteration: float):
        """Local pruning: select k smallest-magnitude filters per layer."""
        to_prune = []
        eps = 1e-12

        for name, module in model.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue

            weights = module.weight.data
            l1_scores = weights.view(weights.size(0), -1).abs().mean(dim=1)
            alive = (l1_scores > eps).nonzero(as_tuple=False).squeeze(1)
            if alive.numel() == 0:
                continue

            layer_entries = []
            for idx in alive.tolist():
                layer_entries.append((float(l1_scores[idx].item()), name, idx))

            N_layer = len(layer_entries)
            k = max(1, min(int(math.ceil(pruning_ratio_per_iteration * N_layer)), N_layer))
            layer_entries.sort(key=lambda t: t[0])
            to_prune.extend(layer_entries[:k])

        return to_prune

    def _apply_structured_pruning(self, model: nn.Module, entries):
        if not entries:
            return

        name_to_module = dict(model.named_modules())
        with torch.no_grad():
            for _, layer_name, filter_idx in entries:
                module = name_to_module[layer_name]
                module.weight.data[filter_idx] = 0
                if module.bias is not None:
                    module.bias.data[filter_idx] = 0

