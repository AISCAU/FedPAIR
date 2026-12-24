"""Prepare one CIFAR10 split. Edit SEED here before running this script."""

if __package__:
    from .prepare_common import load_vision, run_dataset
else:
    from prepare_common import load_vision, run_dataset


NAME = "CIFAR10"
SEED = 100
NUM_CLIENTS = 20
CLUSTER_TARGETS = {0: 27, 17: 31, 42: 32}


def load_raw(raw_dir):
    from torchvision.datasets import CIFAR10

    return load_vision(CIFAR10, raw_dir)


if __name__ == "__main__":
    run_dataset(NAME, load_raw, CLUSTER_TARGETS, seed=SEED, num_clients=NUM_CLIENTS)
