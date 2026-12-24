"""Prepare one MNIST split. Edit SEED here before running this script."""

if __package__:
    from .prepare_common import load_vision, run_dataset
else:
    from prepare_common import load_vision, run_dataset


NAME = "MNIST"
SEED = 100
NUM_CLIENTS = 20
CLUSTER_TARGETS = {}


def load_raw(raw_dir):
    from torchvision.datasets import MNIST

    return load_vision(MNIST, raw_dir)


if __name__ == "__main__":
    run_dataset(NAME, load_raw, CLUSTER_TARGETS, seed=SEED, num_clients=NUM_CLIENTS)
