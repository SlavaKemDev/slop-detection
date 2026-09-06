"""Единая структура каталогов проекта.

Все пользовательские точки входа используют этот модуль, поэтому данные,
чекпоинты, логи и сабмиты больше не расползаются между ``artifacts`` и
случайными рабочими каталогами.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data: Path
    checkpoints: Path
    logs: Path
    submissions: Path

    @classmethod
    def from_root(
        cls,
        root: str | Path,
        *,
        data: str | Path = "data",
        checkpoints: str | Path = "checkpoints",
        logs: str | Path = "logs",
        submissions: str | Path = "submissions",
    ) -> "ProjectPaths":
        root_path = Path(root).expanduser().resolve()

        def resolve(value: str | Path) -> Path:
            path = Path(value).expanduser()
            return path.resolve() if path.is_absolute() else (root_path / path).resolve()

        return cls(
            root=root_path,
            data=resolve(data),
            checkpoints=resolve(checkpoints),
            logs=resolve(logs),
            submissions=resolve(submissions),
        )

    @property
    def downloads(self) -> Path:
        return self.data / "downloads"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def index(self) -> Path:
        return self.data / "index"

    def create(self) -> None:
        for path in (
            self.data,
            self.downloads,
            self.raw,
            self.index,
            self.checkpoints,
            self.logs,
            self.submissions,
        ):
            path.mkdir(parents=True, exist_ok=True)

