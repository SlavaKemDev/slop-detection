"""Получение токенов в разных окружениях.

Kaggle-секреты живут только в UI: в API и SDK нет ни одного поля для них, а
``kernels push`` перезаписывает настройки ноутбука из ``kernel-metadata.json``,
где секретов нет. При частых push-ах привязка теряется. Поэтому основной канал —
приватный датасет, подключаемый через ``dataset_sources``: он описан в
метаданных и потому переживает любой push.
"""

from __future__ import annotations

import os
from pathlib import Path

# Приватный датасет с токенами, подключается как обычный источник данных.
# Путь монтирования не зашиваем: Kaggle раскладывает датасеты по-разному,
# поэтому файл ищется рекурсивно по имени.
KAGGLE_INPUT = Path("/kaggle/input")
TOKEN_FILENAMES = {"HF_WRITE_TOKEN": "hf_token.txt"}


def get_secret(name: str) -> str | None:
    """Найти секрет: приватный датасет, затем Kaggle-секреты, .env и окружение."""
    filename = TOKEN_FILENAMES.get(name, f"{name.lower()}.txt")
    if KAGGLE_INPUT.exists():
        for candidate in sorted(KAGGLE_INPUT.rglob(filename)):
            value = candidate.read_text().strip()
            if value:
                return value

    try:
        from kaggle_secrets import UserSecretsClient

        value = UserSecretsClient().get_secret(name)
        if value:
            return value
    except Exception as exc:  # noqa: BLE001 — отсутствие секретов не должно ронять запуск
        print(f"kaggle_secrets недоступен: {type(exc).__name__}: {exc}", flush=True)

    # Локальный запуск: файл рядом с проектом или переменная окружения
    for path in (Path(".hftok"), Path(__file__).resolve().parents[2] / ".hftok"):
        if name == "HF_WRITE_TOKEN" and path.exists():
            value = path.read_text().strip()
            if value:
                return value

    try:
        from dotenv import dotenv_values

        value = dotenv_values(".env").get(name)
        if value:
            return value
    except Exception:
        pass

    return os.environ.get(name)


def require_secret(name: str) -> str:
    value = get_secret(name)
    if not value:
        raise RuntimeError(
            f"секрет {name} не найден: подключите приватный датасет aic-secrets "
            f"через dataset_sources или задайте переменную окружения"
        )
    return value
