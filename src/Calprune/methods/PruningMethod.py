from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class PruningMethod(ABC):

    """
    Abstract base class for pruning methods.

    This class provides a structure for implementing different pruning strategies.
    """

    @abstractmethod
    def __init__(self):
        pass


    @abstractmethod
    def prune(self):
        """Abstract method for pruning logic, to be implemented by subclasses."""
        pass

    def to(self, device):
        self.device = device
        return self
    

    def fine_tune( self,model, loader, loss_func, epochs = 10, lr = 1e-2, weight_decay = 5e-4, momentum = 0.9):
        print("Start fine tuning with device: ", self.device)

        pruned_masks = {}
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    w = module.weight.data
                    alive = (w.view(w.size(0), -1).abs().sum(dim=1) > 0)
                    pruned_masks[name] = alive.to(dtype=w.dtype, device=w.device)

        optimizer = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )

        model.train()

        for i in range(epochs):
            print("Start fine tuning epoch: ", i+1)

            for x,y in loader:
                x,y = x.to(self.device), y.to(self.device)

                logits = model(x)

                loss = loss_func(logits, y)

                optimizer.zero_grad(set_to_none=True)

                loss.backward()

                with torch.no_grad():
                    for name, module in model.named_modules():
                        if isinstance(module, nn.Conv2d) and name in pruned_masks:
                            
                            # get pruning mask for layer
                            mask = pruned_masks[name].to(module.weight.device)

                            # mask gradient for pruned filter
                            if module.weight.grad is not None:
                                module.weight.grad.mul_(mask.view(-1, 1, 1, 1))
                            if module.bias is not None and module.bias.grad is not None:
                                module.bias.grad.mul_(mask)


                            for param, is_weight in (
                                (module.weight, True),
                                (module.bias, False) if module.bias is not None else (None, False),
                            ):
                                if param is None:
                                    continue
                                state = optimizer.state.get(param, None)
                                if state is not None and 'momentum_buffer' in state:
                                    mb = state['momentum_buffer']
                                    if is_weight:
                                        mb.mul_(mask.view(-1, 1, 1, 1))
                                    else:
                                        mb.mul_(mask)
                
                optimizer.step()

                 # 6) Hard-Enforcement: set pruned filters to zero again after training
                with torch.no_grad():
                    for name, module in model.named_modules():
                        if isinstance(module, nn.Conv2d) and name in pruned_masks:
                            mask = pruned_masks[name].to(module.weight.device)
                            dead = (mask == 0)
                            if dead.any():
                                module.weight.data[dead] = 0
                                if module.bias is not None:
                                    module.bias.data[dead] = 0

        print("End fine tuning")

        # recalibrate BN
        seen = 0
        for x, _ in loader:
            x = x.to(self.device)
            _ = model(x)
            seen += 1
            if seen >= 50:
                break
        
        model.eval()
        return model