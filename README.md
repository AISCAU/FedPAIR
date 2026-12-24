# FedPAIR

## Environment Setup

If you need Conda, follow the [Miniconda installation guide](https://www.anaconda.com/docs/getting-started/installation). Open a terminal in the repository root, where `config.yaml` and `requirements.txt` are located. Create and activate a [Conda environment](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html) with Python 3.11.

```sh
conda create -n fedpair python=3.11 pip -y
conda activate fedpair
```

### NVIDIA GPU setup

Install the [CUDA 11.8 builds of PyTorch and torchvision](https://pytorch.org/get-started/previous-versions/#v271) before the remaining dependencies. If you already created the environment with CPU-only PyTorch, stop training, run `conda activate fedpair`, and start here.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.7.1+cu118 torchvision==0.22.1+cu118
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
```

The last command should print `2.7.1+cu118`, `11.8` and your GPU name. Keep `device: cuda` in [config.yaml](config.yaml). If the check fails, follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for your GPU and driver before training. FedPAIR falls back to the CPU when CUDA is unavailable.

In each new terminal, run `conda activate fedpair` before preparing data or training.

### Dependencies

[requirements.txt](requirements.txt) specifies minimum versions. The GPU setup above selects the CUDA builds explicitly.

## Quick Start

For this example, set `dataset: MNIST` in [config.yaml](config.yaml). Skip the first command if you have already prepared MNIST.

```sh
python dataset/prepare_mnist.py
python system/main.py
```

All datasets share the training settings in [config.yaml](config.yaml). To switch datasets, change only `dataset` to a value in the table below. After preparing the data, run `python system/main.py` for any dataset.

## Data Preparation

Run the preparation command for your dataset. The preparation scripts run independently of the training YAML. Each client receives two classes.

| `dataset` in `config.yaml` | Preparation command                       |
| ------------------------------ | ------------------------------------------ |
| `MNIST`                      | `python dataset/prepare_mnist.py`        |
| `CIFAR10`                    | `python dataset/prepare_cifar10.py`      |
| `FashionMNIST`               | `python dataset/prepare_fashionmnist.py` |
| `iWildCam`                   | `python dataset/prepare_iwildcam.py`     |

Only the preparation scripts download or partition data. They save each split under `dataset/<dataset>/` and reuse a matching split if it exists.

**iWildCam inputs.** If you already have the ten-species `train.npz` and `test.npz` files, place them in `dataset/raw/iwildcam2020_top10/`. Otherwise, put the four files below in `dataset/raw/`. The iWildCam script converts the images and prepares the client splits in one run. Use `--convert-only` to create just the two NPZ files.

- [Images](https://www.kaggle.com/datasets/qitvision/iwildcam2020-256/versions/1) — `iwildcam2020_256.zip`
- [Competition metadata](https://huggingface.co/datasets/anngrosha/iWildCam2020) — `iwildcam2020_train_annotations.json` and `iwildcam2020_test_information.json`
- [WCS annotations](https://storage.googleapis.com/public-datasets-lila/wcs/wcs_camera_traps.json.zip) — `wcs_camera_traps.json.zip`
