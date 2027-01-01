"""MNIST / Fashion-MNIST / OOD データローダ。"""

from __future__ import annotations

from typing import Iterator

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

from mnist_pyro.config import BATCH_SIZE, DATA_DIR, MNIST_MEAN, MNIST_STD, NUM_WORKERS, SEED


def mnist_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )


def get_mnist_loaders(
    batch_size: int = BATCH_SIZE,
    val_ratio: float = 0.1,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """学習 / 検証 / テスト DataLoader を返す。"""
    transform = mnist_transform()
    train_full = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)

    n_val = int(len(train_full) * val_ratio)
    n_train = len(train_full) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = torch.utils.data.random_split(
        train_full, [n_train, n_val], generator=generator
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    return train_loader, val_loader, test_loader


def get_fashion_mnist_loader(batch_size: int = BATCH_SIZE) -> DataLoader:
    transform = mnist_transform()
    ds = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)


def get_noise_loader(n: int = 2000, batch_size: int = BATCH_SIZE, seed: int = SEED) -> DataLoader:
    """正規化後スケールのランダムノイズ画像。"""
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(n, 1, 28, 28, generator=g)
    labels = torch.full((n,), -1, dtype=torch.long)
    return DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )


def get_rotated_mnist_loader(
    degrees: float = 90.0,
    batch_size: int = BATCH_SIZE,
    n: int | None = 2000,
    seed: int = SEED,
) -> DataLoader:
    """テストMNISTを回転させた分布外サンプル。"""
    transform = transforms.Compose(
        [
            transforms.RandomRotation(degrees=(degrees, degrees)),
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    ds = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    if n is not None and n < len(ds):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(ds), generator=g)[:n].tolist()
        ds = Subset(ds, idx)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)


def iter_batches(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    yield from loader
