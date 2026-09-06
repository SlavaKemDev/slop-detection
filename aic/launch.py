"""Единый YAML-launcher: данные → индекс → стадии обучения → submission."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from .bootstrap import download_public_file, ensure_dataset, find_test_root, find_train_root
from .paths import ProjectPaths
from .prepare import prepare_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_best.yaml")
    parser.add_argument("--root", default=".")
    parser.add_argument("--no-submission", action="store_true")
    return parser.parse_args()


def _arguments(values: dict) -> list[str]:
    result: list[str] = []
    for key, value in values.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        result.append(flag)
        if value is True:
            continue
        if isinstance(value, (list, tuple)):
            result.extend(str(item) for item in value)
        else:
            result.append(str(value))
    return result


def _run(command: list[str], root: Path, log_path: Path | None = None) -> None:
    print("+ " + " ".join(command), flush=True)
    if log_path is None:
        subprocess.run(command, cwd=root, check=True)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def _prepare_warm_start(value: object, root: Path) -> Path | None:
    """Разобрать старый path или новый {path, url, download_workers} config."""
    if not value:
        return None
    if isinstance(value, str):
        path_value, url, workers = value, None, 8
    elif isinstance(value, dict):
        path_value = value.get("path")
        url = value.get("url")
        workers = int(value.get("download_workers", 8))
        if not path_value:
            raise ValueError("warm_start.path обязателен")
    else:
        raise TypeError("warm_start должен быть строкой или mapping")

    candidate = Path(str(path_value)).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if candidate.is_file():
        print(f"warm-start уже загружен: {candidate}", flush=True)
        return candidate
    if url:
        print(f"скачиваем warm-start checkpoint в {candidate}", flush=True)
        return download_public_file(str(url), candidate, workers=workers)
    print(f"warm-start отсутствует, обучение начнётся с pretrained: {candidate}", flush=True)
    return None


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = root / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    path_cfg = config.get("paths", {})
    paths = ProjectPaths.from_root(
        root,
        data=path_cfg.get("data", "data"),
        checkpoints=path_cfg.get("checkpoints", "checkpoints"),
        logs=path_cfg.get("logs", "logs"),
        submissions=path_cfg.get("submissions", "submissions"),
    )
    paths.create()
    run_name = config.get("run_name", "maxvit576-combined")
    run_log = paths.logs / run_name
    run_log.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_log / "launcher_config.yaml")

    stages = config.get("stages", [])
    first_last = None
    if stages:
        first_last = paths.checkpoints / run_name / stages[0]["name"] / "last.pth"
    # Fail-fast: на первом запуске сначала проверяем/скачиваем checkpoint, а
    # уже затем начинаем многогигабайтную загрузку датасета.
    warm_start = (_prepare_warm_start(config.get("warm_start"), root)
                  if first_last is None or not first_last.is_file() else None)

    data_cfg = config.get("data", {})
    create_submission = config.get("submission", {}).get("enabled", True) and not args.no_submission
    targets = ("train", "test") if create_submission else ("train",)
    ensure_dataset(
        paths, targets,
        download_workers=int(data_cfg.get("download_workers", 12)),
        extract_workers=int(data_cfg.get("extract_workers", 8)),
        keep_archives=bool(data_cfg.get("keep_archives", False)),
    )
    train_root, _ = find_train_root(paths.raw)
    train_index = prepare_index(
        train_root, paths.index, int(data_cfg.get("prepare_workers", 8))
    )

    common: dict = {}
    for section in ("model", "training", "loss", "validation"):
        common.update(config.get(section, {}))
    tracking = config.get("comet", {})
    if tracking.get("enabled") is True:
        common["comet"] = True
    elif tracking.get("enabled") is False:
        common["no_comet"] = True
    for source, target in (
        ("project", "comet_project"), ("workspace", "comet_workspace"),
        ("mode", "comet_mode"), ("tags", "comet_tags"),
        ("log_checkpoints", "comet_log_checkpoints"),
        ("samples_per_class", "comet_samples_per_class"),
    ):
        if source in tracking:
            common[target] = tracking[source]

    previous_best: Path | None = None
    stage_records = []
    for stage_number, stage in enumerate(stages, start=1):
        stage_name = stage["name"]
        stage_dir = paths.checkpoints / run_name / stage_name
        stage_log = paths.logs / run_name / stage_name
        values = {**common, **{key: value for key, value in stage.items() if key != "name"}}
        values.update({
            "data": str(train_root),
            "index": str(train_index),
            "out": str(stage_dir),
            "log_dir": str(stage_log),
            "run_name": f"{run_name}-{stage_name}",
            "comet_name": f"{run_name}/{stage_name}",
        })
        last = stage_dir / "last.pth"
        if last.is_file():
            values["resume"] = str(last)
        elif previous_best is not None:
            values["init_from"] = str(previous_best)
        elif warm_start:
            values["init_from"] = str(warm_start)
            values["init_relaxed"] = True
        command = [sys.executable, "-m", "aic.train", *_arguments(values)]
        _run(command, root, stage_log / "train.log")
        previous_best = stage_dir / "best.pth"
        if not previous_best.is_file():
            raise FileNotFoundError(f"стадия не создала {previous_best}")
        stage_records.append({"stage": stage_number, "name": stage_name,
                              "checkpoint": str(previous_best)})

    if previous_best is None:
        raise ValueError("в конфигурации нет stages")
    (run_log / "stages.json").write_text(
        json.dumps(stage_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if create_submission:
        test_root, test_csv = find_test_root(paths.raw)
        output = paths.submissions / run_name
        submission_cfg = config.get("submission", {})
        command = [
            sys.executable, "-m", "aic.predict",
            "--data", str(test_root), "--test-csv", str(test_csv),
            "--checkpoint", str(previous_best), "--out", str(output),
            "--path-prefix", str(submission_cfg.get("path_prefix", "")),
            "--batch-size", str(submission_cfg.get("batch_size", 16)),
            "--num-workers", str(submission_cfg.get("num_workers", 8)),
            "--zip",
        ]
        _run(command, root, run_log / "predict.log")
        print(f"готово: {output}.zip", flush=True)


if __name__ == "__main__":
    main()
