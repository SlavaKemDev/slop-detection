"""Portable resolution of explicit or automatically downloaded train data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .bootstrap import ensure_dataset, find_train_root
from .paths import ProjectPaths
from .prepare import prepare_index


@dataclass(frozen=True)
class ResolvedTrainData:
    image_root: Path
    mask_root: Path
    index_path: Path
    paths: ProjectPaths


def resolve_train_data(
    *,
    project_root: str | Path = ".",
    data_root: str | Path = "data",
    image_root: str | Path | None = None,
    mask_root: str | Path | None = None,
    index_path: str | Path | None = None,
    no_auto_data: bool = False,
    download_workers: int = 12,
    extract_workers: int = 8,
    prepare_workers: int = 8,
    keep_archives: bool = False,
) -> ResolvedTrainData:
    """Resolve an explicit dataset or idempotently download and index stage1."""
    paths = ProjectPaths.from_root(project_root, data=data_root)
    paths.create()
    explicit = image_root is not None or index_path is not None or mask_root is not None
    if explicit:
        if image_root is None or index_path is None:
            raise ValueError(
                "explicit data requires both image_root and index_path; "
                "mask_root is optional"
            )
        images = Path(image_root).expanduser().resolve()
        index = Path(index_path).expanduser().resolve()
        masks = Path(mask_root).expanduser().resolve() if mask_root else images
    else:
        if no_auto_data:
            raise ValueError(
                "data paths are absent while automatic dataset download is disabled"
            )
        ensure_dataset(
            paths, ("train",), download_workers=download_workers,
            extract_workers=extract_workers, keep_archives=keep_archives,
        )
        images, _ = find_train_root(paths.raw)
        masks = images
        index = prepare_index(images, paths.index, prepare_workers)

    if not images.is_dir():
        raise FileNotFoundError(f"image root does not exist: {images}")
    if not masks.is_dir():
        raise FileNotFoundError(f"mask root does not exist: {masks}")
    if not index.is_file():
        raise FileNotFoundError(f"training index does not exist: {index}")
    return ResolvedTrainData(images, masks, index, paths)
