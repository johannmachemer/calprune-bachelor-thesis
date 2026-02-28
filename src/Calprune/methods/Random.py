import copy
import math
import random
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .PruningMethod import PruningMethod


class RandomPrune(PruningMethod):
    """Prunes random convolutional filters in each iteration."""

    def __init__(self, loader, ft_loader, seed: Optional[int] = None):
        self.loader = loader
        self.ft_loader = ft_loader
        self._rng = random.Random(seed)
        self._fine_tune_loss = nn.CrossEntropyLoss()

    def prune(
        self,
        model,
        iterations,
        pruning_ratio_per_iteration,
        ft_epochs: int = 10,
        ft_lr: float = 1e-2,
    ):
        model = copy.deepcopy(model).to(self.device).eval()
        state_dicts = [copy.deepcopy(model.state_dict())]

        for iteration in range(iterations):
            print(f"\n=== PRUNING ITERATION {iteration + 1}/{iterations} (Random) ===")

            selected = self._collect_local_random_targets(model, pruning_ratio_per_iteration)
            if not selected:
                print("No active filters remaining")
                break

            self._apply_pruning(model, selected)
            self.fine_tune(
                model,
                self.ft_loader,
                self._fine_tune_loss,
                epochs=ft_epochs,
                lr=ft_lr,
            )
            state_dicts.append(copy.deepcopy(model.state_dict()))

            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

        return state_dicts

    def _collect_local_random_targets(self, model: nn.Module, pruning_ratio_per_iteration: float) -> List[Tuple[str, int]]:
        """Local pruning: randomly select k filters per layer."""
        to_prune: List[Tuple[str, int]] = []
        eps = 1e-12

        for name, module in model.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue

            weights = module.weight.data
            l1_scores = weights.view(weights.size(0), -1).abs().sum(dim=1)
            alive_idx = (l1_scores > eps).nonzero(as_tuple=False).squeeze(1)
            if alive_idx.numel() == 0:
                continue

            layer_entries = [(name, int(idx.item())) for idx in alive_idx]
            N_layer = len(layer_entries)
            k = max(1, min(int(math.ceil(pruning_ratio_per_iteration * N_layer)), N_layer))
            to_prune.extend(self._rng.sample(layer_entries, k))

        return to_prune

    def _apply_pruning(self, model: nn.Module, entries: List[Tuple[str, int]]):
        if not entries:
            return

        name_to_module = dict(model.named_modules())
        with torch.no_grad():
            for layer_name, filter_idx in entries:
                module = name_to_module[layer_name]
                module.weight.data[filter_idx] = 0
                if module.bias is not None:
                    module.bias.data[filter_idx] = 0
