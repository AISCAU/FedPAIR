import torch
from torch import nn
from torch.nn import functional as F


def _conv(in_channels, out_channels, bias=True):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=bias),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class VGG8(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            _conv(in_channels, 56), _conv(56, 56), nn.MaxPool2d(2),
            _conv(56, 96), _conv(96, 128), nn.MaxPool2d(2),
            _conv(128, 224), _conv(224, 256), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.fc(self.features(x))


class SmallCNN(nn.Module):
    """Optional lightweight BM adapted from the PFLlib image CNN."""

    def __init__(self, in_channels, num_classes, image_size):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, 32, 5), nn.ReLU(), nn.MaxPool2d(2))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, 5), nn.ReLU(), nn.MaxPool2d(2))
        side = ((image_size - 4) // 2 - 4) // 2
        self.fc1 = nn.Sequential(nn.Linear(64 * side * side, 512), nn.ReLU())
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.conv2(self.conv1(x))
        return self.fc(self.fc1(x.flatten(1)))


class FeatureExtractor(nn.Sequential):
    def __init__(self, in_channels):
        super().__init__(
            _conv(in_channels, 17, bias=False), nn.MaxPool2d(2),
            _conv(17, 34, bias=False), nn.MaxPool2d(2),
            _conv(34, 68, bias=False), _conv(68, 68, bias=False),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(272, 256),
        )


class ModulePair(nn.Module):
    def __init__(self, num_classes, *, dropout):
        super().__init__()
        self.pm = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )
        # Keep logits for numerically stable BCE during both LAR updates.
        self.lar = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def score(self, h):
        return self.lar(h).squeeze(-1).sigmoid()


def contrastive_loss(a, b):
    """Match each row of a to its counterpart in b against all other rows of a."""
    a, b = F.normalize(a), F.normalize(b)
    logits = a @ a.T
    logits.diagonal().copy_((a * b).sum(1))
    return F.cross_entropy(logits, torch.arange(len(a), device=a.device))


def _augment(x, crop_padding, flip_prob):
    """Independent random padded crops and horizontal flips for a batch."""
    n, _, height, width = x.shape
    pad = int(min(height, width) * crop_padding)
    if pad:
        padded = F.pad(x, (pad,) * 4, mode="reflect")
        crops = padded.unfold(2, height, 1).unfold(3, width, 1)
        rows, cols = torch.randint(2 * pad + 1, (2, n), device=x.device)
        x = crops[torch.arange(n, device=x.device), :, rows, cols]
    flip = torch.rand(n, 1, 1, 1, device=x.device) < flip_prob
    return torch.where(flip, x.flip(-1), x)


def pretrain_fext(fext, images, epochs, batch_size, *, lr, weight_decay, crop_padding, flip_prob):
    if epochs and (len(images) < 2 or batch_size < 2):
        raise ValueError("Contrastive pretraining needs at least two images per batch.")
    device = next(fext.parameters()).device
    projection = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128))
    encoder = nn.Sequential(fext, projection.to(device))
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=weight_decay)
    images = images.to(device)
    for _ in range(epochs):
        for idx in torch.randperm(len(images), device=device).split(batch_size):
            if len(idx) < 2:
                continue
            x = images[idx]
            views = [_augment(x, crop_padding, flip_prob) for _ in range(2)]
            a, b = encoder(torch.cat(views)).chunk(2)
            loss = contrastive_loss(a, b)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return fext.eval().requires_grad_(False)
