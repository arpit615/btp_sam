# src/federated/client.py

from typing import List, Tuple, Dict, Any
from typing import Optional
import flwr as fl
import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import cast
from collections.abc import Sized
from src.models.hybrid_resnet_vit import HybridResNetViT
from src.training.train_centralized import train_one_epoch, evaluate


def get_model(num_classes: int = 4, device: torch.device = torch.device("cpu")) -> torch.nn.Module:
    """
    Construct a fresh HybridResNetViT model and move it to the given device.
    """
    model = HybridResNetViT(num_classes=num_classes)
    model.to(device)
    return model


def get_optimizer(model: torch.nn.Module, lr: float = 1e-3) -> torch.optim.Optimizer:
    """
    Standard Adam optimizer for local client training.
    """
    return torch.optim.Adam(model.parameters(), lr=lr)


def get_criterion() -> torch.nn.Module:
    """
    Cross-entropy loss for multi-class classification.
    """
    return torch.nn.CrossEntropyLoss()


def get_parameters_from_model(model: torch.nn.Module) -> List[np.ndarray]:
    """
    Convert model.state_dict() to a list of NumPy arrays for Flower.
    """
    # Ensure on CPU for conversion
    state_dict = model.state_dict()
    return [v.detach().cpu().numpy() for _, v in state_dict.items()]


def set_model_params_from_list(model: torch.nn.Module, params: List[np.ndarray]) -> None:
    """
    Load parameters (list of NumPy arrays) back into model.state_dict().
    The order of params must match model.state_dict().values().
    """
    state_dict = model.state_dict()
    new_state_dict = {}
    for (key, _), array in zip(state_dict.items(), params):
        new_state_dict[key] = torch.tensor(array)
    model.load_state_dict(new_state_dict, strict=True)


class OasisFlowerClient(fl.client.NumPyClient):
    """
    Flower NumPyClient for a single Oasis client.

    It receives:
      - a model instance
      - a train DataLoader
      - a val DataLoader (optional, can be None)
      - device
    and performs local training when fit() is called.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        device: torch.device,
        local_epochs: int = 1,
        lr: float = 1e-3,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.local_epochs = local_epochs
        self.criterion = get_criterion()
        self.optimizer = get_optimizer(self.model, lr=lr)

    # ---- Flower interface methods ---- #

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        """
        Return the current model parameters (for initialization).
        """
        return get_parameters_from_model(self.model)

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """
        Perform local training on this client's data.

        Flower passes in the current global parameters; we:
          1) load them into the local model
          2) train for self.local_epochs
          3) return the updated parameters + num_examples + optionally metrics
        """
        # 1) Load global parameters into local model
        set_model_params_from_list(self.model, parameters)
        self.model.to(self.device)

        # 2) Local training
        total_examples = 0
        total_loss = 0.0
        total_acc = 0.0

        for _ in range(self.local_epochs):
            epoch_loss, epoch_acc = train_one_epoch(
                self.model,
                self.train_loader,
                self.optimizer,
                self.criterion,
                self.device,
            )
            total_loss += epoch_loss
            total_acc += epoch_acc

            # total_examples += len(self.train_loader.dataset)
            # ^^^ OLD LINE (PyCharm complains: expects Sized, sees Dataset)
            dataset_sized = cast(Sized, self.train_loader.dataset)
            total_examples += len(dataset_sized)

        avg_loss = total_loss / self.local_epochs
        avg_acc = total_acc / self.local_epochs

        # 3) Return updated parameters and stats
        new_params = get_parameters_from_model(self.model)
        metrics: Dict[str, Any] = {
            "loss": float(avg_loss),
            "accuracy": float(avg_acc),
        }
        return new_params, total_examples, metrics

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[float, int, Dict[str, Any]]:
        """
        Optional client-side evaluation.

        For simplicity, we usually do server-side central evaluation,
        but here's a local eval if you want it.
        """
        if self.val_loader is None:
            # No local validation set
            return 0.0, 0, {}

        set_model_params_from_list(self.model, parameters)
        self.model.to(self.device)

        val_loss, val_acc = evaluate(
            self.model,
            self.val_loader,
            self.criterion,
            self.device,
        )

        # num_examples = len(self.val_loader.dataset)
        # ^^^ OLD LINE, same complaint as above
        dataset_sized = cast(Sized, self.val_loader.dataset)
        num_examples = len(dataset_sized)

        metrics: Dict[str, Any] = {
            "val_loss": float(val_loss),
            "val_accuracy": float(val_acc),
        }

        return float(val_loss), num_examples, metrics
