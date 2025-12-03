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

            alive_filters = self._collect_alive_filters(model)
            if not alive_filters:
                print("No active filters remaining")
                break

            total_alive = len(alive_filters)
            k = max(
                1,
                min(int(math.ceil(pruning_ratio_per_iteration * total_alive)), total_alive),
            )
            selected = self._rng.sample(alive_filters, k)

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

    def _collect_alive_filters(self, model: nn.Module) -> List[Tuple[str, int]]:
        entries: List[Tuple[str, int]] = []
        eps = 1e-12

        for name, module in model.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue

            weights = module.weight.data
            l1_scores = weights.view(weights.size(0), -1).abs().sum(dim=1)
            alive_idx = (l1_scores > eps).nonzero(as_tuple=False).squeeze(1)
            entries.extend((name, int(idx.item())) for idx in alive_idx)

        return entries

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
