"""Prepare one FashionMNIST split. Edit SEED here before running this script."""

if __package__:
    from .prepare_common import load_vision, run_dataset
else:
    from prepare_common import load_vision, run_dataset


NAME = "FashionMNIST"
SEED = 100
NUM_CLIENTS = 20
CLUSTER_TARGETS = {0: 33, 17: 29, 42: 31}


def load_raw(raw_dir):
    from torchvision.datasets import FashionMNIST

    return load_vision(FashionMNIST, raw_dir)


if __name__ == "__main__":
    run_dataset(NAME, load_raw, CLUSTER_TARGETS, seed=SEED, num_clients=NUM_CLIENTS)
