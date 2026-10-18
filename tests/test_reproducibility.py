import os
import random

import albumentations as A
import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from aic.engine import seed_worker
from aic.reproducibility import configure_determinism, seed_epoch


class RandomDataset(Dataset):
    def __init__(self):
        self.image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        self.augs = A.Compose([A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=1)], seed=999)

    def __len__(self):
        return 12

    def __getitem__(self, index):
        return dict(index=index, python=random.random(), numpy=float(np.random.random()),
                    torch=torch.rand(()), image=torch.from_numpy(self.augs(image=self.image)["image"]))


def make_loader(num_workers=0):
    dataset = RandomDataset()
    sampler = WeightedRandomSampler(torch.ones(len(dataset)), len(dataset), replacement=True)
    return DataLoader(dataset, batch_size=4, sampler=sampler, num_workers=num_workers,
                      worker_init_fn=seed_worker, persistent_workers=False)


def read_epoch(loader, seed, epoch):
    seed_epoch(loader, seed, epoch)
    batches = list(loader)
    return {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}


@pytest.fixture(autouse=True)
def restore_runtime():
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.get_num_threads(), cv2.getNumThreads(), torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic, torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32, os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    yield
    enabled, warn_only, threads, cv_threads, benchmark, deterministic, matmul_tf32, cudnn_tf32, cublas = previous
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    torch.set_num_threads(threads)
    cv2.setNumThreads(cv_threads)
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_tf32
    if cublas is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = cublas


def test_configure_determinism_seeds_global_rng_and_strict_algorithms():
    configure_determinism(42)
    expected = (random.random(), np.random.random(), torch.rand(()))
    configure_determinism(42)
    actual = (random.random(), np.random.random(), torch.rand(()))
    assert expected == actual
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


@pytest.mark.parametrize("num_workers", [0, 2])
def test_epoch_reseeds_sampler_workers_and_augmentations(num_workers):
    loader = make_loader(num_workers)
    first = read_epoch(loader, seed=42, epoch=2)
    read_epoch(loader, seed=42, epoch=9)
    second = read_epoch(loader, seed=42, epoch=2)
    for key in first:
        assert torch.equal(first[key], second[key]), key


def test_resumed_epoch_matches_uninterrupted_sampling_and_augmentation():
    uninterrupted = make_loader()
    first = read_epoch(uninterrupted, seed=42, epoch=0)
    expected = read_epoch(uninterrupted, seed=42, epoch=1)
    resumed = make_loader()
    actual = read_epoch(resumed, seed=42, epoch=1)
    for key in expected:
        assert torch.equal(expected[key], actual[key]), key
    assert not torch.equal(first["image"], expected["image"])


def test_persistent_workers_cannot_claim_epoch_reproducibility():
    loader = DataLoader(RandomDataset(), num_workers=1, persistent_workers=True)
    with pytest.raises(ValueError, match="persistent_workers=False"):
        seed_epoch(loader, 42, 0)
