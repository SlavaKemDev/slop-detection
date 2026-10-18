"""Deterministic training from epoch boundaries on the same runtime and hardware."""

import os

import cv2
import torch

from .engine import set_seed


def configure_determinism(seed: int) -> None:
    """Configure before constructing the model or initializing CUDA."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def seed_epoch(loader, seed: int, epoch: int) -> None:
    """Reset sampling, main-process augmentation and newly spawned workers for an epoch."""
    if loader.num_workers and loader.persistent_workers:
        raise ValueError("Deterministic epochs require persistent_workers=False")
    epoch_seed = (seed + epoch) % 2**32
    set_seed(epoch_seed)
    if loader.generator is None:
        loader.generator = torch.Generator()
    loader.generator.manual_seed(epoch_seed)
    sampler = loader.sampler
    if hasattr(sampler, "generator"):
        if sampler.generator is None:
            sampler.generator = torch.Generator()
        sampler.generator.manual_seed(epoch_seed)
    augs = getattr(loader.dataset, "augs", None)
    if augs is not None:
        augs.set_random_seed(epoch_seed)
