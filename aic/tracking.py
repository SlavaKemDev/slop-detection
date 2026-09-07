"""Тонкая опциональная обёртка над Comet ML."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class CometTracker:
    def __init__(
        self,
        *,
        enabled: bool | None,
        project_name: str,
        workspace: str | None,
        experiment_name: str,
        mode: str,
        run_dir: Path,
        tags: list[str] | None = None,
        resume_existing: bool = False,
    ) -> None:
        self.experiment: Any | None = None
        self.run_dir = run_dir
        api_key = os.environ.get("COMET_API_KEY")
        workspace = workspace or os.environ.get("COMET_WORKSPACE")
        should_enable = bool(api_key) if enabled is None else enabled
        if not should_enable or mode == "disabled":
            print("Comet ML отключён", flush=True)
            return
        if mode == "online" and not api_key:
            raise RuntimeError("для online Comet задайте COMET_API_KEY")
        try:
            import comet_ml
        except ImportError as exc:
            raise RuntimeError("установите зависимости из requirements.txt для Comet ML") from exc

        state_path = run_dir / "comet.json"
        previous_key = None
        if resume_existing and state_path.is_file():
            previous_key = json.loads(state_path.read_text(encoding="utf-8")).get("experiment_key")
        online = mode != "offline"
        if not online:
            offline_dir = run_dir / "comet-offline"
            offline_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("COMET_OFFLINE_DIRECTORY", str(offline_dir))
        kwargs: dict[str, Any] = {
            "project_name": project_name,
            "online": online,
        }
        if workspace:
            kwargs["workspace"] = workspace
        if previous_key and online:
            kwargs["experiment_key"] = previous_key
        self.experiment = comet_ml.start(**kwargs)
        if hasattr(self.experiment, "set_name"):
            self.experiment.set_name(experiment_name)
        for tag in tags or []:
            self.experiment.add_tag(tag)
        key = self.experiment.get_key() if hasattr(self.experiment, "get_key") else None
        state_path.write_text(json.dumps({
            "experiment_key": key,
            "mode": mode,
            "project": project_name,
            "workspace": workspace,
            "name": experiment_name,
        }, indent=2), encoding="utf-8")
        print(f"Comet ML: {mode}, experiment={experiment_name}, key={key}", flush=True)

    @property
    def enabled(self) -> bool:
        return self.experiment is not None

    def log_parameters(self, values: dict[str, Any]) -> None:
        if self.experiment is not None:
            self.experiment.log_parameters(values)

    def log_metrics(
        self, values: dict[str, float], *, step: int | None = None,
        epoch: int | None = None, prefix: str | None = None,
    ) -> None:
        if self.experiment is not None:
            self.experiment.log_metrics(values, step=step, epoch=epoch, prefix=prefix)

    def log_asset(self, path: Path, *, name: str | None = None) -> None:
        if self.experiment is not None and path.is_file():
            self.experiment.log_asset(str(path), file_name=name)

    def log_image(
        self, image_data: Any, *, name: str, step: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self.experiment is not None:
            self.experiment.log_image(
                image_data=image_data, name=name, step=step,
                metadata=metadata, overwrite=False,
            )

    def end(self) -> None:
        if self.experiment is not None:
            self.experiment.end()
