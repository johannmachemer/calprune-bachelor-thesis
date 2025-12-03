from ignite.engine import create_supervised_evaluator
from ignite.metrics import Accuracy as ignite_Accuracy
from .Metric import Metric


class Accuracy(Metric):
    """
    Accuracy metric implementation.

    This class extends the ``Metrics`` class and calculates the accuracy of a given model
    on a specified dataset.

    Methods:
        calculate(model, dataset, batch_size): Computes the accuracy of the model on the dataset.
    """

    def __init__(self):
        """
        Initializes the Accuracy class.
        """

        super().__init__()




    def calculate(self, model, loader):
        """
        Computes the accuracy of the given model on the specified dataset.

        Args:
            model: The model to evaluate.
            loader: The dataset loader used for evaluation.

        Returns:
            float: The accuracy of the model on the dataset.
        """

        evaluator = create_supervised_evaluator(
            model,
            {
                "acc": ignite_Accuracy(device=self.device)
            },
            device=self.device
        )


        evaluator.run(loader)

        return evaluator.state.metrics["acc"]
