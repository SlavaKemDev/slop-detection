# Digital Detective AIC 2026

Объединённое решение веток `slava-fix1` и `tiom4eg-sota`: MaxViT-T при
576×576, облегчённый UNet decoder, отдельная forensic-ветка, soft GT,
Lovász/Dice, loss под устройство AIC, EMA и точная validation в исходном
разрешении.

## Быстрый запуск

Нужны Python 3.10/3.11, NVIDIA GPU и примерно 90 ГБ свободного места на момент
распаковки train. После удаления архива останется около 50 ГБ.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
bash scripts/train_best.sh
```

Это одна полная команда. Если данных нет, launcher сам:

1. скачает warm-start checkpoint Тимура по ссылке из YAML;
2. скачает `train_stage1.zip` и `test_stage1.zip` параллельными HTTP Range;
3. продолжит недокачанные части после перезапуска;
4. проверит целостность ZIP и распакует его несколькими workers;
5. построит grouped индекс без копирования/перекодирования изображений;
6. обучит base и low-LR Lovász fine-tune стадии;
7. возобновит прерванную стадию из `last.pth`;
8. создаст `submissions/maxvit576-combined.zip`.

Train и test скачиваются с HuggingFace. Для test первым пробуется зеркало
Яндекс.Диска, затем автоматически HuggingFace. Количество потоков задаётся в
[`configs/train_best.yaml`](configs/train_best.yaml).

На V100 используйте окружение:

```bash
python -m pip install -r environments/requirements-v100.txt
```

## Структура каталогов

```text
data/
  downloads/                 временные ZIP и возобновляемые части
  raw/                       исходные распакованные данные
  index/                     расширенный grouped train.csv
checkpoints/<run>/<stage>/    best.pth, last.pth, history.json
logs/<run>/<stage>/           config, train/val split, Comet state
submissions/<run>/            submission.csv и PNG
submissions/<run>.zip         готовая посылка
```

Каталоги можно перенести на другой диск в секции `paths` YAML. Абсолютные пути
тоже поддерживаются.

## Checkpoint Тимура

Checkpoint автоматически скачивается при первом запуске. Источник и путь
задаются только в `configs/train_best.yaml`, в коде ссылка не зашита:

```yaml
warm_start:
  path: checkpoints/pretrained/tiom4eg-sota.pth
  url: https://disk.360.yandex.ru/d/7qva61QBvb8-dg
  download_workers: 8
```

Публичная ссылка разрешается через API Яндекс.Диска, затем файл скачивается
параллельными HTTP Range-запросами с resume и атомарной финализацией. При наличии
`path` сеть не используется; при наличии `last.pth` warm-start вообще не нужен.
Launcher загружает все совместимые тензоры (`relaxed load`) и переинициализирует
новые компоненты объединённой архитектуры.

## Comet ML

Интеграция использует актуальный `comet_ml.start` и включается автоматически,
если задан API key:

```bash
export COMET_API_KEY='ваш-api-key'
export COMET_WORKSPACE='имя-workspace'  # необязательно
bash scripts/train_best.sh
```

Workspace можно задать также в `configs/train_best.yaml`. API key в YAML и git
класть нельзя. Проект по умолчанию называется `aic-digital-detective`.

В Comet отправляются:

- полная конфигурация запуска и git state;
- train losses, throughput и LR каждые 20 шагов;
- AIC, Dice, FPR, thresholds и компоненты loss после каждой эпохи;
- одни и те же positive/negative-примеры из train и validation/test после
  каждой эпохи: input, GT и текущая prediction;
- `best.json` и `history.json`.

Под `test` в именах Comet-графики понимается отложенная размеченная validation
часть train. Конкурсный test не имеет GT, поэтому выбирать в нём достоверные
positive/negative и использовать его во время обучения нельзя. Число фиксированных
примеров каждого класса задаётся `samples_per_class` (по умолчанию `1`). Их пути
записываются в `logs/<run>/<stage>/fixed_samples.json`.

Большой `.pth` по умолчанию не загружается в Comet. Для этого включите
`log_checkpoints: true`. На вычислительном узле без интернета задайте в YAML
`mode: offline`; offline-архивы окажутся в `logs/<run>/<stage>/comet-offline`.
Полностью отключить интеграцию: `enabled: false`.

Официальная документация: [создание experiment](https://www.comet.com/docs/v2/guides/experiment-management/create-an-experiment/)
и [логирование метрик](https://www.comet.com/docs/v2/guides/experiment-management/log-data/metrics-and-parameters/).

## Настройка обучения

Все параметры находятся в [`configs/train_best.yaml`](configs/train_best.yaml):

- модель, decoder channels и рабочее разрешение;
- sampler, augmentation и loss;
- обе стадии обучения;
- директории и число download/extract workers;
- Comet и автоматическая сборка submission.

Запуск другого конфига:

```bash
CONFIG=configs/my_experiment.yaml bash scripts/train_best.sh
```

Только обучение, без скачивания test и сборки submission:

```bash
bash scripts/train_best.sh --no-submission
```

Ручная параллельная подготовка данных при необходимости:

```bash
DOWNLOAD_WORKERS=16 EXTRACT_WORKERS=8 bash scripts/download_data.sh all
```

## Что объединено

- MaxViT-T пересобирается под `img_size=576`;
- лёгкий decoder `(128,64,32,16,8)` освобождает FLOPs под разрешение;
- encoder получает корректную model-specific нормализацию;
- forensic SRM/Bayar видит raw RGB и применяет `abs` до pooling;
- classification head по умолчанию не распространяет градиент в маску;
- исходные полутона GT сохраняются, resize маски выполняется через area;
- positive обучаются BCE/Dice/Lovász/boundary, negative — classifier + area hinge;
- доступны `no_freq`, `mild_freq`, generator holdout и раздельный LR;
- validation буквально повторяет native-resolution submission path;
- model soup пересчитывает BatchNorm statistics после averaging.

## Проверки

Локальный end-to-end smoke без сети и конкурсных данных:

```bash
python scripts/smoke_test.py
```

Строгие FLOPs и batch-1 latency:

```bash
python -m aic.flops_check --sizes 576 --latency
```

Перед финальным submit конфигурация обязана пройти `<100 strict GFLOPs` и
`<50 ms/image` на H100. Два полных forward, TTA и прямой ансамбль запрещены
ресурсным лимитом.

## Отдельный inference

```bash
python -m aic.predict \
  --data data/raw/test_stage1 \
  --test-csv data/raw/test_stage1/test.csv \
  --checkpoint checkpoints/maxvit576-combined/lovasz-finetune/best.pth \
  --out submissions/maxvit576-combined --path-prefix '' --zip
```

Несколько одинаковых по архитектуре seed-run можно объединить одним forward:

```bash
python -m aic.soup \
  --checkpoints checkpoints/seed42/final/best.pth checkpoints/seed43/final/best.pth \
  --data data/raw --index data/index/stage1/train.csv \
  --out checkpoints/soup/best.pth --bn-batches 200
```
