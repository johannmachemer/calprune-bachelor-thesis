import torch
from torch.optim import SGD
from Calprune.models.ResNet import ResNet18
from Calprune.models.VGG import VGG16
import torch.nn as nn


class Trainer:
    def __init__(self, model, loss_fn, optimizer=None, scheduler=None):
        """
        Initializes the Trainer with a model, optimizer, and loss function.

        Args:
            model (torch.nn.Module): The model to be trained.
            optimizer (torch.optim.Optimizer): The optimizer for training.
            loss_fn (callable): The loss function for training.
        """
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = "cpu"
        self.scheduler = scheduler

    def train(self, loader, epochs=1):
        """
        Trains the model using the specified data loader.

        Args:
            loader (torch.utils.data.DataLoader): The data loader for training.
            epochs (int): The number of epochs for training.

        Returns:
            list: A list of loss values for each epoch.
        """
        self.model.to(self.device)
        self.model.train()

        epoch_losses = []
        for epoch in range(epochs):
            total_loss = 0.0
            for batch in loader:
                inputs, targets = batch
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            if self.scheduler is not None:
                self.scheduler.step()

            epoch_losses.append(total_loss / len(loader))

        return epoch_losses

    def evaluate(self, loader, metrics):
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

    def to(self, device):
        """
        Moves the model, optimizer, and loss function to the specified device.

        Args:
            device (torch.device): The device to move everything to.

        Returns:
            self: The Trainer instance with everything moved to the specified device.
        """
        self.device = device
        return self
    
    def transfer_learning(self, dataset, epochs, num_classes):
        def accuracy(logits, targets):
            preds = logits.argmax(dim=1)
            return (preds == targets).float().mean().item()

        def train_one_epoch(model, loader, optimizer, criterion, device):
            model.train()
            total_loss, total_acc, total_n = 0.0, 0.0, 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                bs = x.size(0)
                total_loss += loss.item() * bs
                total_acc  += accuracy(logits, y) * bs
                total_n    += bs
            return total_loss/total_n, total_acc/total_n

        def eval_one_epoch(model, loader, criterion, device):
            model.eval()
            total_loss, total_acc, total_n = 0.0, 0.0, 0
            with torch.no_grad():
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    loss = criterion(logits, y)

                    bs = x.size(0)
                    total_loss += loss.item() * bs
                    total_acc  += accuracy(logits, y) * bs
                    total_n    += bs
            return total_loss/total_n, total_acc/total_n
        
        if(model.__class__ == ResNet18):
            in_features = model.model.fc.in_features
            model.model.fc = nn.Sequential(
                nn.Linear(in_features, num_classes)
            )
        elif(model.__class__ == VGG16):
            in_features = model.model.classifier[6].in_features
            model.model.classifier[6] = nn.Linear(in_features, 200)
        else:
            raise NotImplementedError("No other model implemented than VGG16 and ResNet18")

        model = model.to(self.device)
        

        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = SGD(filter(lambda p: p.requires_grad, model.parameters()),
                        lr=1e-2, momentum=0.9, weight_decay=5e-4)

        train_loader = dataset.get_train_loader()
        test_loader = dataset.get_eval_loader()

        for epoch in range(epochs):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, self.device)
            va_loss, va_acc = eval_one_epoch(model, test_loader, criterion, self.device)
            print(f"Epoch {epoch+1:02d} | train: {tr_acc:.3f} acc, {tr_loss:.4f} loss | "
                f"val: {va_acc:.3f} acc, {va_loss:.4f} loss")