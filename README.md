# Digital Detective AIC 2026 — финальный этап

Действующее условие — [STATEMENT.md](STATEMENT.md), правила работы с репозиторием —
[AGENTS.md](AGENTS.md). Условие основного этапа сохранено в
[STATEMENT_STAGE1.md](STATEMENT_STAGE1.md). Общие условия и инструкции обновляются
в ветке `main`.

Ветка `slava-stage2-eda-moe` содержит отдельное решение финала. Его
[EDA](EDA_FINDINGS_STAGE2.md), [реестр экспериментов](reports/final_experiments.md)
и [инструкция подготовки, обучения и воспроизведения submission](reports/reproduce_stage2.md)
описывают фактический stage2 pipeline и замороженное групповое разбиение.
Рецепт с отдельной forensic-веткой описан в [fusion_recipe.md](reports/fusion_recipe.md).
Полные данные и обучение выполняются на согласованном сервере; на Mac —
только небольшие smoke-примеры, отчёты, готовые weights и submission ZIP.
Исторические команды основного этапа ниже не заменяют эту финальную инструкцию.

Финал сохраняет бинарную сегментацию и AIC Score, но добавляет более тонкие и
маленькие изменения и расширенную проверку ложных тревог на чистых фото.
Обучающие данные основного этапа разрешены вместе с финальными; внешние датасеты
запрещены. Test используется только для финального инференса, включая запрет
подбора порогов на нём.

Для финала требуются ссылка на веса, воспроизведение submission без обучения,
демо проверки изображений/видео с теми же весами, отдельный ZIP исходников
интерфейса и скринкаст. Полный комплект материалов и критерии оценки — в условии.

Архивы stage2 уже скачаны пользователем в `~/slupy`; эта папка доступна для
чтения. Для подготовки собственной Dataset-репы используются оригинальные
[ссылки Яндекс Диска](STATEMENT.md#данные). Отдельные изображения, маски и CSV
опубликованы с согласованного сервера в приватной
[SlavaKemDev/slop-detection](https://huggingface.co/datasets/SlavaKemDev/slop-detection).
Инструкция решения этой экспериментальной ветки приведена выше.

Существующий пайплайн и `solution.ipynb` относятся к основному этапу.
`scripts/download_data.sh` скачивает архивы stage1; место больших скачиваний и вычислений нужно согласовать
заранее. Проверка FLOPs не подтверждает лимит 50 мс на H100 80 GB.

## Данные финального этапа

Полный реестр stage1, stage2 и nanobanana, схемы колонок и порядок разработки решения описаны в [STATEMENT.md](STATEMENT.md#дополнение-проекта-все-доступные-данные-и-порядок-разработки).

HF-репа оформлена со стандартными сплитами `train` (21 275 строк) и `test`
(1 890 строк). Для приватной репы нужен вход в HF с правом чтения:

```python
from datasets import load_dataset

dataset = load_dataset("SlavaKemDev/slop-detection", token=True)
train, test = dataset["train"], dataset["test"]
```

Можно выбрать один сплит через `split="train"` или `split="test"`; для
последовательного чтения добавьте `streaming=True`. Колонки `image`, `mask`
и `original_image` имеют тип `Image` и читают отдельные файлы по мере обращения.
В test колонки `mask` и `original_image` равны `None`; `img_path` сохраняет
исходный идентификатор из конкурсного test.csv для формирования сабмита.

Изображения и маски лежат в `train/images/<префикс>/`, `train/originals/`,
`train/masks/` и `test/images/`. Два небольших `metadata.parquet` содержат
ссылки и определение колонок; сами изображения остаются отдельными файлами.
`train/train.csv` содержит обновлённые пути от корня датасета. Оригинальные
`test/test.csv` и `test/submission.csv` сохранены побайтно; их пути — конкурсные
идентификаторы, фактические файлы на HF находятся в `test/images/`.

Для скачивания конкретных файлов также доступен `snapshot_download` с
`allow_patterns`, например `train/images/00/*`. Изображения и маски сохраняются
без изменения байтов. Полный набор занимает около 16.4 GB, место больших
скачиваний нужно согласовать заранее.

## Дополнительные данные основного этапа

В [QwertyNice/Digital_Detective_AIC2026](https://huggingface.co/datasets/QwertyNice/Digital_Detective_AIC2026/tree/main) доступны `train_stage1.zip` (около 39 GB), `test_stage1.zip` (592 MB) и `nanobanana.zip` (16.9 GB). Stage1 train можно использовать вместе со stage2 train. Nanobanana содержит пары исходник/изменённое изображение и промпты, но не GT-маски. Test обоих этапов используется только для финального инференса.

Наша HF-репа содержит только stage2; stage1/nanobanana пока представлены ZIP-архивами. Локальное наличие stage1 и старые HSE-пути не подтверждают готовый источник для запуска. Перед полным скачиванием нужно согласовать площадку. Подробные пути, схемы и ограничения — в актуальном условии выше.

## Пайплайн основного этапа

Решение задачи сегментации изменённых областей изображения. Лучший сохранённый
эксперимент — MaxViT-T + UNet при 512×512: validation AIC **0.9045**, Dice
**0.8390**, FPR **0.0189**. Это локальная валидация, а не score тестового
лидерборда.

## Что делает решение

Модель одновременно предсказывает пиксельную маску и вероятность того, что на
кадре вообще есть изменение. На инференсе маска обнуляется, если
классификационная голова считает кадр чистым или площадь предсказания слишком
мала. Порог маски, порог классификатора и минимальная площадь подбираются
совместно по AIC на validation.

В обучение входят официальные positive/negative из stage1 и уникальные
оригиналы `src/` как дополнительные negative. Разбиение групповое: изображения
с общей маской или общим оригиналом не могут попасть в разные части.

## Требования

- Python 3.10 или 3.11;
- Linux/macOS для подготовки данных;
- для полного обучения рекомендуется одна NVIDIA GPU с 32 ГБ памяти;
- около 70 ГБ для распакованных train/test и подготовленных данных.

Обычное окружение:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Для V100 и Linux со старым glibc используется отдельный, явно названный профиль:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r environments/requirements-v100.txt
```

## Полное воспроизведение

Все команды запускаются из корня репозитория. Первый шаг скачивает десятки
гигабайт, поэтому выбирайте диск с достаточным местом. Скрипт умеет продолжать
прерванную загрузку.

```bash
bash scripts/download_data.sh all
```

Архивы временно сохраняются в `data_raw/archives`, проверяются, распаковываются
в `data_raw/extracted` и удаляются для экономии места. Для сохранения ZIP задайте
`KEEP_ARCHIVES=1`. Чтобы использовать другой диск:

```bash
DATA_DIR=/path/to/aic-data bash scripts/download_data.sh all
```

Подготовьте train в точности для лучшего рецепта: квадрат 576×576, JPEG quality
100 без chroma subsampling, бинарные маски и расширенный `stage1/train.csv`.

```bash
python -m aic.prepare \
  --raw-data data_raw/extracted \
  --out data_576 \
  --size 576 \
  --workers 8
```

Запустите обе стадии обучения и инференс:

```bash
bash scripts/train_best.sh
```

Скрипт выполняет:

1. MaxViT-T + UNet, 12 эпох, LR `2e-4`;
2. новый cosine schedule от лучшего checkpoint, 19 эпох, LR `1e-4`;
3. инференс EMA-модели с порогами из лучшего checkpoint;
4. сборку `artifacts/submissions/final.zip`.

Запуск возобновляемый: при наличии `last.pth` соответствующая стадия продолжится
с сохранёнными optimizer, scheduler и scaler.

Пути и размеры батчей меняются переменными окружения:

```bash
TRAIN_DATA=/data/train-576 \
TEST_DATA=/data/test_stage1 \
ARTIFACTS=/data/aic-output \
BATCH_SIZE=12 PREDICT_BATCH_SIZE=16 WORKERS=4 \
bash scripts/train_best.sh
```

Внутри уже выделенной SLURM allocation можно добавить `USE_SRUN=1`. Никаких
жёстко заданных путей конкретного кластера в основном пайплайне нет.

## Отдельные команды

Полный локальный smoke-тест не требует конкурсных данных, GPU или доступа к
сети. Он создаёт временный синтетический stage1, обучает маленький
ResNet18 + UNet без pretrained-весов, запускает validation и инференс, затем
проверяет ZIP, размеры и бинарность масок:

```bash
python scripts/smoke_test.py
```

Чтобы сохранить временные данные и checkpoint для разбора:

```bash
python scripts/smoke_test.py --work-dir artifacts/smoke
```

Инференс существующего checkpoint:

```bash
python -m aic.predict \
  --data data_raw/extracted/test_stage1 \
  --test-csv data_raw/extracted/test_stage1/test.csv \
  --checkpoint artifacts/runs/maxvit_final/best.pth \
  --out artifacts/submissions/final --path-prefix "" --zip
```

Проверка строгих FLOPs:

```bash
python -m aic.flops_check --sizes 512 --stem
```

По проведённому измерению итоговая MaxViT-T + UNet занимает 91.2 строгих
GFLOPs и проходит лимит 100 GFLOPs. Latency на целевой H100 необходимо замерять
в окружении проверки командой с `--latency`.

## Структура

- `aic/prepare.py` — подготовка официального train и вычисление метаданных;
- `aic/index.py`, `aic/data.py` — выборка, групповое разбиение и аугментации;
- `aic/model.py`, `aic/losses.py` — модель и функция потерь;
- `aic/train.py`, `aic/engine.py` — обучение, validation и подбор порогов;
- `aic/predict.py` — PNG-маски, submission.csv и ZIP;
- `scripts/` — только переносимые пользовательские точки входа;
- `environments/` — аппаратно-зависимые наборы зависимостей;
- `solution.ipynb` — тот же полный пайплайн в формате конкурсного ноутбука.

Экспериментальные выводы и сравнение архитектур находятся в `FINDINGS.md` и
`EDA_FINDINGS.md`.
