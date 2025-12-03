# main_federated.py

import os
from typing import Dict, Any, List
from typing import Optional
import flwr as fl
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from typing import cast
from src.datasets.oasis_dataset import OasisDataset
from src.utils.transform import get_transforms
from src.federated.partition import create_iid_partitions
from src.federated.client import (
    OasisFlowerClient,
    get_model,
    set_model_params_from_list,
)
from src.training.train_centralized import evaluate


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_datasets(oasis_root: str):
    """
    Load the full Oasis dataset once with appropriate transforms.
    We'll:
      - use one big train dataset for partitioning across clients
      - use a separate val dataset for centralized evaluation
    """
    train_transform = get_transforms(phase="train")
    val_transform = get_transforms(phase="val")

    full_train_dataset = OasisDataset(root_dir=oasis_root, transform=train_transform)
    full_val_dataset = OasisDataset(root_dir=oasis_root, transform=val_transform)

    return full_train_dataset, full_val_dataset


def make_dataloaders_for_client(
    train_dataset: OasisDataset,
    train_indices: List[int],
    batch_size: int = 32,
) -> DataLoader:
    """
    Build a train DataLoader for a particular client's indices.
    """
    train_subset = Subset(train_dataset, train_indices)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,   # bump up if your machine can handle more
        pin_memory=True if torch.cuda.is_available() else False,
    )
    return train_loader


def get_evaluate_fn(
    val_dataset: OasisDataset,
    device: torch.device,
    batch_size: int = 64,
):
    """
    Build a server-side evaluation function for Flower FedAvg.
    This evaluates the global model on a centralized validation set.
    """

    def evaluate_fn(
        server_round: int,
        parameters: fl.common.NDArrays,
        config: Dict[str, Any],
    ) -> tuple[float, Dict[str, float]]:
        """
        Flower will call this at the end of each round.
        """
        # 1) Build a fresh model and load global parameters
        model = get_model(num_classes=4, device=device)
        set_model_params_from_list(model, list(parameters))

        # 2) DataLoader for the full validation dataset
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False,
        )

        criterion = torch.nn.CrossEntropyLoss()
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        metrics = {
            "val_accuracy": float(val_acc),
        }
        print(f"[Server] Round {server_round} - val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        return float(val_loss), metrics

    return evaluate_fn


def main():
    # --------- CONFIG --------- #
    oasis_root = r"C:\Users\Arpit Sreesh Kamath\Downloads\oasis\oasis"  # adjust if needed
    num_clients = 5          # how many virtual clients you want
    num_rounds = 5           # number of FL rounds
    local_epochs = 1         # local epochs per round per client
    batch_size = 32
    lr = 1e-3
    # -------------------------- #

    device = get_device()
    print(f"[Federated] Using device: {device}")

    # Load datasets once
    train_dataset, val_dataset = load_datasets(oasis_root=oasis_root)

    # Create IID client partitions
    client_partitions = create_iid_partitions(train_dataset, num_clients=num_clients, seed=42)
    print(f"[Federated] Created {num_clients} IID client partitions.")

    # Pre-build eval function for server
    eval_fn = get_evaluate_fn(val_dataset=val_dataset, device=device, batch_size=64)

    # ---- client_fn: how to construct a client given a cid ---- #
    def client_fn(cid: str) -> fl.client.Client:
        """
        Construct a single OasisFlowerClient for a given client id (string).
        Flower passes cids like "0", "1", ..., so we convert to int.
        """
        int_cid = int(cid)
        indices_for_client = client_partitions[int_cid]

        # Build DataLoader for this client's local data
        train_loader = make_dataloaders_for_client(
            train_dataset=train_dataset,
            train_indices=indices_for_client,
            batch_size=batch_size,
        )

        # Fresh model for this client
        model = get_model(num_classes=4, device=device)

        # Wrap into a Flower NumPyClient
        client = OasisFlowerClient(
            model=model,
            train_loader=train_loader,
            val_loader=None,   # we do central eval, so no per-client val here
            device=device,
            local_epochs=local_epochs,
            lr=lr,
        )
        return cast(fl.client.Client, client)


    # ---- Strategy: standard FedAvg with central evaluation ---- #
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,        # use all clients each round
        fraction_evaluate=0.0,   # we are using central eval, so no client eval
        min_fit_clients=num_clients,
        min_evaluate_clients=0,
        min_available_clients=num_clients,
        evaluate_fn=eval_fn,     # central eval
    )

    # ---- Start simulation ---- #
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
