import copy
import torch
import gc
import torch.nn as nn
import math

from .PruningMethod import PruningMethod

class MinScore(PruningMethod):

    def __init__(self, loader, ft_loader, pruning_loss_func):
        self.loader = loader
        self.ft_loader = ft_loader
        self.pruning_loss_func = pruning_loss_func


    def prune(self, model, iterations, pruning_ratio_per_iteration, ft_epochs = 10, ft_lr = 1e-2, ):
            

            model = copy.deepcopy(model).to(self.device).eval()
            

            state_dicts = []
            state_dicts.append(copy.deepcopy(model.state_dict()))
            

            for iteration in range(iterations):
                print(f"\n=== PRUNING ITERATION {iteration + 1}/{iterations} ===")
                                
                loss_func = self.pruning_loss_func

                model.train()

                if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                
                # Accumulator for filter gradients
                filter_gradients = {}
                num_batches = 0

                for x,y in self.loader:

                    x = x.to(self.device)
                    y = y.to(self.device)

                    out = model(x)

                    loss = loss_func(out,y)

                    model.zero_grad()
                    loss.backward()

                    # average gradient per filter
                    for name, module in model.named_modules():
                        if isinstance(module, torch.nn.Conv2d) and module.weight.grad is not None:
                            # Signed average gradient per Filter
                            scores =(module.weight.grad * module.weight.data).mean(dim=(1, 2, 3))

                            alive = (module.weight.data.view(module.out_channels, -1).abs().sum(dim=1) > 0)
                            scores = scores[alive]
                            
                            if name not in filter_gradients:
                                filter_gradients[name] = scores.detach().clone()
                            else:
                                filter_gradients[name] += scores.detach().clone()

                    num_batches += 1

                # Average over all batches
                for name in filter_gradients:
                    filter_gradients[name] /= num_batches
                

                # save filters in entries to compare
                entries = []  # (score, layer_name, filter_index)

                for name, module in model.named_modules():
                    if isinstance(module, torch.nn.Conv2d) and module.weight.grad is not None and name in filter_gradients:
                        w = module.weight.data
                        # identifie not pruned filters
                        alive = (w.view(module.out_channels, -1).abs().sum(dim=1) > 0)
                        alive_idx = torch.nonzero(alive, as_tuple=False).squeeze(1)

                        # get scores for not pruned filters
                        s = filter_gradients[name].to(w.device)

                        # build global list of entries
                        for j in range(s.numel()):
                            entries.append((float(s[j].item()), name, int(alive_idx[j].item())))


                # Choose k smallest filter
                N = len(entries)
                k = max(1, min(int(math.ceil(pruning_ratio_per_iteration * N)), N))
                entries.sort(key=lambda t: t[0])
                to_prune = entries[:k]

                # Prune
                with torch.no_grad():
                    name2mod = dict(model.named_modules())
                    for _, lname, fidx in to_prune:
                        m = name2mod[lname]
                        m.weight.data[fidx] = 0
                        if m.bias is not None:
                            m.bias.data[fidx] = 0


                # fine tune
                self.fine_tune(model, self.ft_loader, nn.CrossEntropyLoss(), ft_epochs, ft_lr)

                # save checkpoint
                state_dicts.append(copy.deepcopy(model.state_dict()))
                
                
                # memory cleanup
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                gc.collect()  # Python Garbage Collection
                

            return state_dicts