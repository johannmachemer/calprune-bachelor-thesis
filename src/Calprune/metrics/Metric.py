from abc import ABC, abstractmethod


class Metric(ABC):
    """
    Abstract base class for evaluation metrics.

    This class serves as a blueprint for different metric implementations.
    Subclasses must implement the ``calculate`` method.
    """

    @abstractmethod
    def __init__(self):
        """
        Initializes the Metrics class.
        """
        pass

    @abstractmethod
    def calculate():
        """
        Abstract method for calculating the metric.

        This method must be implemented by subclasses.
        """
        pass

    def to(self, device):
        """
        Moves the metric to the specified device.

        Args:
            device (torch.device): The device to move the metric to.
        """
        self.device = device
        return self
