"""Единый доступ к файлам данных: локальная папка, локальный zip или удалённый zip.

Один и тот же код обучения запускается и на кластере (данные распакованы),
и на Kaggle (zip рядом), и локально (чтение по HTTP Range без загрузки архива).
"""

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


class RemoteZipSource:
    """Удалённый zip на HuggingFace, чтение по HTTP Range.

    Годится для smoke-запусков и разведки; для полноценного обучения слишком
    медленно из-за задержек сети на каждую картинку.
    """

    def __init__(self, archive: str, prefix: str = ""):
        from hfzip import open_archive  # локальный модуль репозитория

        self.z = open_archive(archive)
        self.prefix = prefix

    def read(self, path: str) -> bytes:
        return self.z.read(self.prefix + path)

    def exists(self, path: str) -> bool:
        return (self.prefix + path) in self.z.entries


def make_source(spec: str, prefix: str = "") -> DataSource:
    """Собрать источник по строке: путь к папке, путь к .zip или ``hf:<имя архива>``."""
    if spec.startswith("hf:"):
        return RemoteZipSource(spec[3:], prefix)
    p = Path(spec)
    if p.suffix == ".zip":
        return ZipSource(p, prefix)
    return LocalSource(p)
