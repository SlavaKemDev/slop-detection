"""Возобновляемая параллельная загрузка и распаковка конкурсных данных."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import requests
from filelock import FileLock
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

from .paths import ProjectPaths

HF_BASE = "https://huggingface.co/datasets/QwertyNice/Digital_Detective_AIC2026/resolve/main"
YANDEX_TEST_PUBLIC = "https://disk.360.yandex.ru/d/kSp6umzs1IMOBA"
ARCHIVES = {
    "train": "train_stage1.zip",
    "test": "test_stage1.zip",
}


def _hf_url(filename: str) -> str:
    return f"{HF_BASE}/{filename}?download=true"


def yandex_download_url(public_url: str) -> str:
    """Разрешить публичную ссылку Яндекс.Диска в краткоживущий прямой URL."""
    response = requests.get(
        "https://cloud-api.yandex.net/v1/disk/public/resources/download",
        params={"public_key": public_url},
        timeout=30,
    )
    response.raise_for_status()
    return str(response.json()["href"])


def archive_urls(kind: str) -> list[str]:
    filename = ARCHIVES[kind]
    override = os.environ.get(f"AIC_{kind.upper()}_URL")
    urls = [override] if override else [_hf_url(filename)]
    if kind == "test":
        # Яндекс — зеркало только test. При ошибке резолва HF будет использован.
        try:
            urls.insert(0, yandex_download_url(YANDEX_TEST_PUBLIC))
        except requests.RequestException as exc:
            print(f"зеркало Яндекса недоступно ({exc}); используем HuggingFace", flush=True)
    return urls


def _session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5, connect=5, read=5, backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
    )
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=2))
    session.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=2))
    return session


def _remote_info(url: str) -> tuple[int, bool]:
    """Вернуть размер и поддержку byte ranges, не скачивая файл целиком."""
    with _session() as session, session.get(
        url, headers={"Range": "bytes=0-0"}, stream=True,
        allow_redirects=True, timeout=60,
    ) as response:
        response.raise_for_status()
        content_range = response.headers.get("Content-Range", "")
        if response.status_code == 206 and "/" in content_range:
            return int(content_range.rsplit("/", 1)[1]), True
        length = response.headers.get("Content-Length")
        if length is None:
            raise RuntimeError("сервер не сообщил размер файла")
        return int(length), False


def _download_range(
    url: str,
    part: Path,
    start: int,
    end: int,
    progress: tqdm,
    progress_lock: threading.Lock,
    max_attempts: int = 8,
) -> None:
    expected = end - start + 1
    current = part.stat().st_size if part.exists() else 0
    if current > expected:
        part.rename(part.with_suffix(part.suffix + ".invalid"))
        current = 0
    if current == expected:
        with progress_lock:
            progress.update(expected)
        return
    if current:
        with progress_lock:
            progress.update(current)

    for attempt in range(1, max_attempts + 1):
        if current == expected:
            return
        headers = {"Range": f"bytes={start + current}-{end}"}
        try:
            with _session() as session, session.get(
                url, headers=headers, stream=True, allow_redirects=True,
                timeout=(30, 120),
            ) as response:
                if response.status_code != 206:
                    raise RuntimeError(
                        "сервер перестал поддерживать Range: "
                        f"HTTP {response.status_code}"
                    )
                with part.open("ab") as output:
                    for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if not chunk:
                            continue
                        output.write(chunk)
                        current += len(chunk)
                        with progress_lock:
                            progress.update(len(chunk))
            if current != expected:
                raise IOError(
                    f"неполная часть {part.name}: {current}/{expected} байт"
                )
            return
        except (requests.RequestException, OSError, RuntimeError) as exc:
            # urllib3 retries connection setup and HTTP status codes, but a
            # streamed response can still end with ChunkedEncodingError after
            # hundreds of megabytes. The completed prefix is already durable;
            # reconnect with a new Range starting at its exact current size.
            current = part.stat().st_size if part.exists() else 0
            if current > expected:
                raise IOError(
                    f"часть {part.name} выросла сверх ожидаемого размера: "
                    f"{current}/{expected} байт"
                ) from exc
            if attempt == max_attempts:
                raise
            delay = min(30, 2 ** (attempt - 1))
            with progress_lock:
                print(
                    f"{part.name}: соединение оборвалось на {current}/{expected}, "
                    f"повтор {attempt + 1}/{max_attempts} через {delay} с",
                    flush=True,
                )
            time.sleep(delay)


def _download_stream(url: str, destination: Path) -> None:
    current = destination.stat().st_size if destination.exists() else 0
    headers = {"Range": f"bytes={current}-"} if current else {}
    with _session() as session, session.get(
        url, headers=headers, stream=True, allow_redirects=True,
        timeout=(30, 120),
    ) as response:
        mode = "ab"
        if current and response.status_code != 206:
            # Сервер не умеет resume: текущий response уже содержит файл с
            # начала, поэтому атомарный temporary просто перезаписываем.
            current = 0
            mode = "wb"
        response.raise_for_status()
        total = current + int(response.headers.get("Content-Length", 0))
        with destination.open(mode) as output, tqdm(
            total=total or None, initial=current, unit="B", unit_scale=True,
            desc=destination.name,
        ) as progress:
            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    output.write(chunk)
                    progress.update(len(chunk))


def parallel_download(
    urls: list[str], destination: Path, *, workers: int = 12,
    min_part_size: int = 256 * 1024 * 1024,
    validate_zip: bool = True,
) -> Path:
    """Скачать один большой файл диапазонами с resume и fallback по зеркалам."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if validate_zip and destination.is_file() and zipfile.is_zipfile(destination):
        print(f"архив уже загружен: {destination}", flush=True)
        return destination

    errors: list[str] = []
    for url in urls:
        try:
            size, supports_ranges = _remote_info(url)
            if destination.is_file() and destination.stat().st_size == size:
                if not validate_zip or zipfile.is_zipfile(destination):
                    print(f"файл уже загружен: {destination}", flush=True)
                    return destination
            if not supports_ranges or workers <= 1:
                temporary = destination.with_suffix(destination.suffix + ".streaming")
                if temporary.is_file() and temporary.stat().st_size == size:
                    temporary.replace(destination)
                else:
                    if temporary.is_file() and temporary.stat().st_size > size:
                        temporary.rename(temporary.with_suffix(temporary.suffix + ".invalid"))
                    _download_stream(url, temporary)
                    if temporary.stat().st_size != size:
                        raise IOError(f"неверный размер файла: {temporary.stat().st_size}/{size}")
                    temporary.replace(destination)
            else:
                n_parts = max(1, min(workers * 4, math.ceil(size / min_part_size)))
                part_size = math.ceil(size / n_parts)
                part_dir = destination.with_suffix(destination.suffix + ".parts")
                part_dir.mkdir(parents=True, exist_ok=True)
                lock = threading.Lock()
                with tqdm(total=size, unit="B", unit_scale=True,
                          desc=destination.name) as progress:
                    with ThreadPoolExecutor(max_workers=min(workers, n_parts)) as pool:
                        futures = []
                        for number in range(n_parts):
                            start = number * part_size
                            end = min(size - 1, start + part_size - 1)
                            part = part_dir / f"part-{number:05d}"
                            futures.append(pool.submit(
                                _download_range, url, part, start, end, progress, lock
                            ))
                        for future in as_completed(futures):
                            future.result()
                temporary = destination.with_suffix(destination.suffix + ".assembling")
                with temporary.open("wb") as output:
                    for number in range(n_parts):
                        with (part_dir / f"part-{number:05d}").open("rb") as source:
                            shutil.copyfileobj(source, output, length=16 * 1024 * 1024)
                if temporary.stat().st_size != size:
                    raise IOError(f"неверный размер файла: {temporary.stat().st_size}/{size}")
                temporary.replace(destination)
                shutil.rmtree(part_dir)

            if validate_zip:
                # Проверяем структуру и central directory без второго полного
                # чтения 40 ГБ. CRC каждого файла проверит сама распаковка.
                if not zipfile.is_zipfile(destination):
                    raise zipfile.BadZipFile("скачанный файл не является ZIP")
                with zipfile.ZipFile(destination) as archive:
                    archive.infolist()
            return destination
        except Exception as exc:  # noqa: BLE001 - нужен fallback на зеркало
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            print(f"загрузка с зеркала не удалась: {errors[-1]}", flush=True)
    raise RuntimeError("не удалось скачать файл:\n" + "\n".join(errors))


def public_download_urls(public_url: str) -> list[str]:
    """Получить реальные download URL для обычной или публичной Yandex-ссылки."""
    parsed = urlparse(public_url)
    hostname = (parsed.hostname or "").lower()
    if hostname.endswith("yandex.ru") and parsed.path.startswith("/d/"):
        return [yandex_download_url(public_url)]
    return [public_url]


def download_public_file(
    public_url: str,
    destination: str | Path,
    *,
    workers: int = 8,
) -> Path:
    """Скачать произвольный публичный файл атомарно, параллельно и с resume."""
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(destination.with_suffix(destination.suffix + ".lock")))
    with lock:
        if destination.is_file() and destination.stat().st_size > 0:
            print(f"файл уже существует: {destination}", flush=True)
            return destination
        result = parallel_download(
            public_download_urls(public_url), destination,
            workers=max(1, workers), min_part_size=64 * 1024 * 1024,
            validate_zip=False,
        )
        marker = destination.with_suffix(destination.suffix + ".download.json")
        marker.write_text(json.dumps({
            "source": public_url,
            "size": result.stat().st_size,
            "workers": workers,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def _safe_members(archive: zipfile.ZipFile, destination: Path) -> list[str]:
    root = destination.resolve()
    result = []
    for info in archive.infolist():
        pure = PurePosixPath(info.filename)
        if pure.is_absolute() or ".." in pure.parts:
            raise ValueError(f"небезопасный путь в ZIP: {info.filename}")
        target = (root / Path(*pure.parts)).resolve()
        if root not in target.parents and target != root:
            raise ValueError(f"путь выходит из каталога данных: {info.filename}")
        result.append(info.filename)
    return result


def parallel_extract(archive_path: Path, destination: Path, *, workers: int = 8) -> None:
    """Распаковать ZIP несколькими независимыми readers."""
    workers = max(1, workers)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = _safe_members(archive, destination)
        files = [name for name in members if not archive.getinfo(name).is_dir()]
    # Создание общих родителей из worker threads вызывает race в os.makedirs.
    # Директории дешёво создаём заранее, параллелим только чтение/запись файлов.
    for name in members:
        target = destination / Path(*PurePosixPath(name).parts)
        (target if name.endswith("/") else target.parent).mkdir(parents=True, exist_ok=True)
    partitions = [files[i::workers] for i in range(workers)]

    def extract_partition(names: list[str]) -> int:
        with zipfile.ZipFile(archive_path) as archive:
            for name in names:
                target = destination / Path(*PurePosixPath(name).parts)
                with archive.open(name) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=4 * 1024 * 1024)
        return len(names)

    with tqdm(total=len(files), desc=f"распаковка {archive_path.name}") as progress:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([
                pool.submit(extract_partition, names) for names in partitions if names
            ]):
                progress.update(future.result())


def _dataset_ready(raw: Path, kind: str) -> bool:
    if kind == "train":
        candidates = (
            (raw / "stage1/train.csv", raw / "stage1/train/img", raw / "stage1/train/mask"),
            (raw / "train_stage1/stage1/train.csv", raw / "train_stage1/stage1/train/img",
             raw / "train_stage1/stage1/train/mask"),
        )
    else:
        candidates = (
            (raw / "test_stage1/test.csv", raw / "test_stage1/img"),
            (raw / "test_stage1/test.csv", raw / "test_stage1/test_stage1/img"),
            (raw / "test.csv", raw / "img"),
            (raw / "test.csv", raw / "test_stage1/img"),
        )
    return any(all(path.exists() for path in candidate) for candidate in candidates)


def ensure_dataset(
    paths: ProjectPaths,
    targets: tuple[str, ...] = ("train",),
    *,
    download_workers: int = 12,
    extract_workers: int = 8,
    keep_archives: bool = False,
) -> None:
    """При необходимости скачать и распаковать выбранные архивы ровно один раз."""
    paths.create()
    for kind in targets:
        if kind not in ARCHIVES:
            raise ValueError(f"неизвестный набор данных: {kind}")
        if _dataset_ready(paths.raw, kind):
            print(f"{kind}: данные уже готовы в {paths.raw}", flush=True)
            continue
        filename = ARCHIVES[kind]
        lock_path = paths.downloads / f".{filename}.lock"
        with FileLock(str(lock_path)):
            if _dataset_ready(paths.raw, kind):
                continue
            archive_path = parallel_download(
                archive_urls(kind), paths.downloads / filename,
                workers=download_workers,
            )
            required = 0
            with zipfile.ZipFile(archive_path) as archive:
                required += sum(item.file_size for item in archive.infolist())
            required = round(required * 1.05)
            free = shutil.disk_usage(paths.data).free
            if free < required:
                raise OSError(
                    f"недостаточно места: свободно {free / 2**30:.1f} ГБ, "
                    f"нужно примерно {required / 2**30:.1f} ГБ"
                )
            parallel_extract(archive_path, paths.raw, workers=extract_workers)
            if not _dataset_ready(paths.raw, kind):
                raise FileNotFoundError(f"после распаковки не найден набор {kind}")
            marker = paths.raw / f".{filename}.json"
            marker.write_text(json.dumps({
                "archive": filename,
                "size": archive_path.stat().st_size,
                "download_workers": download_workers,
                "extract_workers": extract_workers,
            }, indent=2), encoding="utf-8")
            if not keep_archives:
                archive_path.unlink()


def find_train_root(raw: Path) -> tuple[Path, Path]:
    for csv_path in (raw / "stage1/train.csv", raw / "train_stage1/stage1/train.csv"):
        if csv_path.is_file():
            root = raw if csv_path == raw / "stage1/train.csv" else raw / "train_stage1"
            return root, csv_path
    raise FileNotFoundError(f"не найден train.csv внутри {raw}")


def find_test_root(raw: Path) -> tuple[Path, Path]:
    for csv_path in (raw / "test_stage1/test.csv", raw / "test.csv"):
        if csv_path.is_file():
            return csv_path.parent, csv_path
    raise FileNotFoundError(f"не найден test.csv внутри {raw}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", nargs="?", default="all", choices=["train", "test", "all"])
    parser.add_argument("--root", default=".")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--extract-workers", type=int, default=8)
    parser.add_argument("--keep-archives", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths.from_root(args.root, data=args.data_dir)
    targets = ("train", "test") if args.target == "all" else (args.target,)
    ensure_dataset(
        paths, targets,
        download_workers=args.download_workers,
        extract_workers=args.extract_workers,
        keep_archives=args.keep_archives,
    )


if __name__ == "__main__":
    main()
