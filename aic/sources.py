"""Единый доступ к файлам данных в локальной папке или ZIP-архиве."""

from __future__ import annotations

import threading
import zipfile
from pathlib import Path
from typing import Protocol


class DataSource(Protocol):
    """Отдаёт содержимое файла по пути из csv."""

    def read(self, path: str) -> bytes: ...


class LocalSource:
    """Файлы распакованы в каталог; пути из csv — относительно него."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def read(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    def exists(self, path: str) -> bool:
        return (self.root / path).exists()


class MultiRootSource:
    """Read one relative namespace split across several local roots."""

    def __init__(self, roots: list[str | Path]):
        if not roots:
            raise ValueError("multi-root source requires at least one root")
        self.roots = [Path(root) for root in roots]

    def read(self, path: str) -> bytes:
        for root in self.roots:
            candidate = root / path
            if candidate.exists():
                return candidate.read_bytes()
        joined = ", ".join(str(root) for root in self.roots)
        raise FileNotFoundError(f"{path} not found in multi-root source: {joined}")

    def exists(self, path: str) -> bool:
        return any((root / path).exists() for root in self.roots)


class ZipSource:
    """Локальный zip-архив. Дескриптор — свой на поток, zipfile не потокобезопасен."""

    def __init__(self, zip_path: str | Path, prefix: str = ""):
        self.zip_path = Path(zip_path)
        self.prefix = prefix
        self._tls = threading.local()
        with zipfile.ZipFile(self.zip_path) as z:
            self._names = set(z.namelist())

    @property
    def _zf(self) -> zipfile.ZipFile:
        zf = getattr(self._tls, "zf", None)
        if zf is None:
            zf = zipfile.ZipFile(self.zip_path)
            self._tls.zf = zf
        return zf

    def read(self, path: str) -> bytes:
        return self._zf.read(self.prefix + path)

    def exists(self, path: str) -> bool:
        return (self.prefix + path) in self._names


def make_source(spec: str | Path, prefix: str = "") -> DataSource:
    """Собрать источник по строке: путь к папке или локальному ZIP."""
    if isinstance(spec, str) and spec.startswith("multi:"):
        roots = [part for part in spec[6:].split(",") if part]
        return MultiRootSource(roots)
    p = Path(spec)
    if p.suffix == ".zip":
        return ZipSource(p, prefix)
    return LocalSource(p)
