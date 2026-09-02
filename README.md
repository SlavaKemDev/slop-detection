# Digital Detective AIC 2026

Решение задачи сегментации изменённых областей изображения. Исторический
эксперимент MaxViT-T + UNet при 512×512 дал validation AIC **0.9045**, Dice
**0.8390**, FPR **0.0189**. Текущий рецепт исправляет обнаруженные расхождения
train/test и потому требует нового полного обучения; старое число приведено как
контроль, а не как уже измеренный результат новой конфигурации.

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
- около 45 ГБ для распакованных train/test; копия изображений не создаётся.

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

Постройте расширенный индекс. Изображения и маски не копируются и не
перекодируются: train и test проходят ровно один model-specific resize перед
моделью.

```bash
python -m aic.prepare \
  --raw-data data_raw/extracted \
  --out data_index \
  --workers 8
```

Запустите обе стадии обучения и инференс:

```bash
bash scripts/train_best.sh
```

Скрипт выполняет:

1. MaxViT-T + SCSE-UNet, forensic fusion в decoder, 12 эпох, LR `2e-4`;
2. новый cosine schedule от лучшего checkpoint, 19 эпох, LR `1e-4`;
3. Focal+Dice, auxiliary multi-scale/edge supervision и EMA;
4. инференс с порогами, подобранными после resize в исходный размер;
5. сборку `artifacts/submissions/final.zip`.

Запуск возобновляемый: при наличии `last.pth` соответствующая стадия продолжится
с сохранёнными optimizer, scheduler и scaler.

Пути и размеры батчей меняются переменными окружения:

```bash
TRAIN_DATA=/data/raw-extracted \
TRAIN_CSV=/data/index/stage1/train.csv \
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
  --checkpoint artifacts/runs/maxvit_v2_final/best.pth \
  --out artifacts/submissions/final --path-prefix "" --zip
```

Проверка строгих FLOPs:

```bash
python -m aic.flops_check --sizes 512 --stem
```

Текущая конфигурация занимает **91.439 строгих GFLOPs**. Auxiliary heads
работают только во время обучения и не входят в inference FLOPs. Latency на
целевой H100 необходимо замерять в окружении проверки командой с `--latency`.

Несколько совместимых checkpoint можно объединить без ансамбля на инференсе:

```bash
python -m aic.soup \
  --checkpoints artifacts/runs/seed42/best.pth artifacts/runs/seed43/best.pth \
  --data data_raw/extracted --index data_index/stage1/train.csv \
  --out artifacts/runs/maxvit_soup.pth
```

По умолчанию checkpoint добавляются greedily только при улучшении exact
validation AIC. `--uniform` усредняет все переданные модели.

Checkpoint старого рецепта архитектурно несовместимы с `v2`: изменились место
forensic fusion и входная нормализация. Поэтому новые запуски сохраняются в
`maxvit_v2_*`, а попытка случайно продолжить старый checkpoint завершится
понятной ошибкой до начала обучения.

## Структура

- `aic/prepare.py` — подготовка официального train и вычисление метаданных;
- `aic/index.py`, `aic/data.py` — выборка, групповое разбиение и аугментации;
- `aic/model.py`, `aic/losses.py` — модель и функция потерь;
- `aic/train.py`, `aic/engine.py` — обучение, validation и подбор порогов;
- `aic/predict.py` — PNG-маски, submission.csv и ZIP;
- `aic/soup.py` — greedy/uniform усреднение совместимых checkpoint;
- `scripts/` — только переносимые пользовательские точки входа;
- `environments/` — аппаратно-зависимые наборы зависимостей;
- `solution.ipynb` — тот же полный пайплайн в формате конкурсного ноутбука.

Экспериментальные выводы и сравнение архитектур находятся в `FINDINGS.md` и
`EDA_FINDINGS.md`.
