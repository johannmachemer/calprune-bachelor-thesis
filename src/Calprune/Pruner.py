class Pruner:
    def __init__(self, model):
        """
        Initializes the Pruner with a model.

        Args:
            model (torch.nn.Module): The model to be pruned.
        """
        self.model = model
        self.device = "CPU"

    def prune(self, method, iterations=5, pruning_ratio_per_iteration=0.001, ft_epochs = 10, ft_lr = 1e-2):
        """
        Applies the specified pruning method to the model.

        Args:
            method (PruningMethod): The pruning method to be applied.
            iterations (int): The number of iterations for pruning.
            pruning_ratio_per_iteration (float): The ratio of parameters to prune in each iteration.

        Returns:
            list: A list of model states after each pruning iteration.
        """
        method.to(self.device)
        self.state_dicts = method.prune(model=self.model, iterations=iterations,
                            pruning_ratio_per_iteration=pruning_ratio_per_iteration, ft_epochs=ft_epochs, ft_lr=ft_lr)
        

    def evaluate(self, metrics, loader):
        """
        Evaluates the model using the specified metrics.

        Args:
            metrics (list): A list of metric instances to evaluate.
            loader (torch.utils.data.DataLoader): The data loader for evaluation.

        Returns:
            dict: A dictionary containing the evaluation results for each metric.
        """
        results = {}
        for metric in metrics:
            metric.to(self.device)
            results[metric.__class__.__name__] = metric.calculate(model=self.model, loader=loader)
        return results
    

    def evaluate_all(self, metrics, loader):
        all_results = []

        for (i, state_dict) in enumerate(self.state_dicts):
            print("Evaluating state dict: ", i + 1)
            self.model.load_state_dict(state_dict)
            results = self.evaluate(metrics, loader)
            all_results.append(results)

        return all_results

    def to(self, device):
        """
        Moves everithing for pruning to the specified device.

        Args:
            device (torch.device): The device to move everything to.

        Returns:
            self: The Pruner instance with the everithing moved to the specified device.
        """
        self.device = device
        self.model.to(self.device)
        return self
    
    def get_state_dicts(self):
        """
        Returns the state dictionaries of the model after pruning.

        Returns:
            list: A list of state dictionaries after each pruning iteration.
        """
        return self.state_dicts
    
    def set_model(self, model):
        """
        Sets a new model for the pruner.

        Args:
            model (torch.nn.Module): The new model to be pruned.
        """
        self.model = model
        if(self.device != None):
            self.model.to(self.device)
    


    