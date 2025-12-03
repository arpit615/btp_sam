# src/federated/partition.py

from typing import Dict, List
from collections.abc import Sized

import numpy as np


def create_iid_partitions(
    dataset: Sized,
    num_clients: int,
    seed: int = 42,
) -> Dict[int, List[int]]:
    """
    Create IID partitions of a dataset for federated learning.
    Returns a dict: {client_id_int: [indices]}.

    `dataset` just needs to implement __len__ (Sized), which
    is true for torch.utils.data.Dataset and Subset.
    """

    num_samples = len(dataset)
    all_indices = np.arange(num_samples)

    rng = np.random.default_rng(seed)
    rng.shuffle(all_indices)

    # Split into roughly equal chunks
    splits = np.array_split(all_indices, num_clients)

    client_partitions: Dict[int, List[int]] = {}
    for cid, split in enumerate(splits):
        client_partitions[cid] = split.tolist()

    return client_partitions
