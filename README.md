# Digital Detective AIC 2026

Репозиторий содержит объединённое решение `slava-fix1` + `tiom4eg-sota`:
MaxViT-T при 576×576, облегчённый UNet, SRM/Bayar forensic stream, soft GT,
AIC-aware loss, EMA и подбор порогов в исходном размере prediction.

- Устройство модели и точный аудит scored-запуска: [`SOLUTION.md`](SOLUTION.md).
- Следующие эксперименты: [`IMPROVEMENT_RECOMMENDATIONS.md`](IMPROVEMENT_RECOMMENDATIONS.md).
- Условия соревнования: [`STATEMENT.md`](STATEMENT.md).

## Важно: два разных сценария запуска

В репозитории существуют два data path, и они не являются побитово одинаковыми.

1. **Scored HSE recipe** читает готовый кэш `data_q98`: train `img/src` заранее
   приведены PIL Bicubic к 576×576 и сохранены как JPEG q98 4:4:4. Именно этот
   путь дал hidden score `0.9412230411210415` на snapshot эпохи 6.
2. **Portable online recipe** сам скачивает архивы и обучается на оригинальных
   файлах из `data/raw`, выполняя один bicubic resize в Dataset. Он воспроизводит
   архитектуру и параметры обучения, но не точный pixel preprocessing scored-run.

Если задача — продолжить текущий лучший запуск на HSE, используйте первый
сценарий. Если задача — развернуть проект с нуля на машине с интернетом,
используйте второй.

## Запуск текущего scored recipe на HSE

Compute nodes кластера считаются offline: на них нельзя запускать downloader,
online Comet или загрузку pretrained weights. Для них предназначен только
[`scripts/train_hse_offline.sbatch`](scripts/train_hse_offline.sbatch).

### 1. Подключение и обновление репозитория

```bash
ssh hse-hpc
cd /scratch/ws/aaturevich-aic/slop-detection
git pull --ff-only origin slava-fix1
```

Перед `git pull` текущие локальные изменения должны быть сохранены владельцем
репозитория. Скрипт ничего не клонирует и не скачивает.

### 2. Проверка обязательных файлов

```bash
test -x /scratch/ws/aaturevich-aic/slop-detection/.venv/bin/python
test -f /scratch/ws/aaturevich-aic/work/meta/train_full.csv
test -f /scratch/ws/aaturevich-aic/slop-detection/checkpoints/pretrained/tiom4eg-sota.pth
test -d /scratch/ws/aaturevich-aic/data_q98/stage1/train/img
test -d /scratch/ws/aaturevich-aic/data_q98/stage1/train/src
test -d /scratch/ws/aaturevich-aic/data/stage1/train/mask
mkdir -p /scratch/ws/aaturevich-aic/slop-detection/cluster-logs
```

### 3. Проверка, что тот же run ещё не запущен

```bash
squeue -u "$USER" -o '%.18i %.10T %.24j %.10M %R'
```

Не отправляйте второй `combined-maxvit`, если первый уже находится в `RUNNING`
или `PENDING`.

### 4. Отправка задачи

```bash
cd /scratch/ws/aaturevich-aic/slop-detection
sbatch scripts/train_hse_offline.sbatch
```

Не добавляйте `--mem`: на этом кластере SLURM не квотирует память обычным
способом, и любой `--mem` приводит к `Memory specification can not be satisfied`.

Скрипт запускает:

- base: 12 эпох, LR `2e-4`, encoder scale `0.2`, cosine + 5% warmup;
- low-LR fine-tune: 4 эпохи, LR `2e-5`, encoder scale `0.5`, constant schedule;
- 50 000 sampled images на эпоху, batch 12, 8 workers, seed 42;
- FP16 на V100, channels-last, EMA `0.999`;
- без сети и без Comet.

Если задача оборвалась, повторная отправка того же sbatch возобновляет текущую
стадию из `last.pth`.

### 5. Мониторинг

После `sbatch` сохраните напечатанный job ID:

```bash
squeue -j JOB_ID
tail -f cluster-logs/train-JOB_ID.out
```

### 6. Артефакты HSE-run

```text
checkpoints/maxvit576-combined/base/
  best.pth
  last.pth
  best.json
  history.json
  validation_stats.npz

checkpoints/maxvit576-combined/lovasz-finetune/
  best.pth
  last.pth
  best.json
  history.json
  validation_stats.npz
```

`best.pth` — лучший checkpoint внутри конкретной стадии, `last.pth` — последняя
эпоха для resume. Файл `best.pth` перезаписывается при новом локальном рекорде;
он не хранит все исторические snapshots.

Snapshot эпохи 6, давший hidden score `0.9412230411210415`, был позднее заменён
в `base/best.pth` эпохой 7 с более высоким local AIC. Поэтому текущий
`base/best.pth` — локально лучший, но не тот же самый файл, который был отправлен
на hidden test.

## Выбор checkpoint и ручной inference

Сначала сравните метрики обеих стадий:

```bash
cd /scratch/ws/aaturevich-aic/slop-detection
cat checkpoints/maxvit576-combined/base/best.json
cat checkpoints/maxvit576-combined/lovasz-finetune/best.json
```

Не выбирайте fine-tune только по названию стадии. Текущий launcher автоматически
делает submission из `lovasz-finetune/best.pth`, но этот файл не обязательно
лучше `base/best.pth`. Для финальной посылки укажите победивший checkpoint явно:

```bash
cd /scratch/ws/aaturevich-aic/slop-detection
PYTHON="$PWD/.venv/bin/python"
CHECKPOINT="$PWD/checkpoints/maxvit576-combined/base/best.pth"

"$PYTHON" -m aic.predict \
  --data /scratch/ws/aaturevich-aic/data/test_stage1 \
  --test-csv /scratch/ws/aaturevich-aic/data/test_stage1/test.csv \
  --checkpoint "$CHECKPOINT" \
  --out "$PWD/submissions/maxvit576-combined" \
  --path-prefix '' \
  --batch-size 16 \
  --num-workers 8 \
  --zip
```

Пороги по умолчанию берутся из `checkpoint["best"]`. `aic.predict` использует
EMA-веса, делает один forward, растягивает probability map в исходные `H×W`,
после чего применяет pixel threshold, classification gate и minimum-area gate.

Готовый архив:

```text
submissions/maxvit576-combined.zip
```

## Portable online-запуск с нуля

Этот сценарий требует интернета и около 90 ГБ свободного места во время
скачивания и распаковки. Не запускайте его внутри HSE compute job.

### 1. Окружение

Создайте окружение:

```bash
cd /path/to/slop-detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Затем выберите один набор зависимостей. Для V100 используйте закреплённую CUDA
12.1 сборку:

```bash
python -m pip install -r environments/requirements-v100.txt
```

Для другой совместимой Linux/CUDA-машины:

```bash
python -m pip install -r requirements.txt
```

### 2. Comet через `.env` — необязательно

Launcher сам `.env` не загружает. Если файл используется, он должен лежать в
корне клонированного репозитория — рядом с `README.md` — и иметь, например,
такое содержимое:

```dotenv
COMET_API_KEY=...
COMET_WORKSPACE=...
```

Перед запуском переменные нужно экспортировать в окружение:

```bash
set -a
source .env
set +a
```

`COMET_WORKSPACE` — workspace/имя аккаунта, не project. Project задаётся в
`configs/train_best.yaml` и по умолчанию равен `aic-digital-detective`.
`HF_WRITE_TOKEN` для обучения и Comet не нужен; он используется только
необязательной ручной выгрузкой checkpoint при заданном `--hf-repo`.

### 3. Полный запуск

```bash
bash scripts/train_best.sh
```

Если данные отсутствуют, launcher:

1. скачает warm-start checkpoint по URL из `configs/train_best.yaml`;
2. скачает train и test параллельными HTTP Range-запросами с resume;
3. проверит ZIP и параллельно распакует архивы;
4. построит grouped train index без копирования изображений;
5. запустит base и fine-tune с resume из `last.pth`;
6. создаст submission из `best.pth` последней стадии.

Train скачивается с HuggingFace. Для test сначала пробуется зеркало Яндекс.Диска,
затем HuggingFace. Число потоков и пути задаются в
[`configs/train_best.yaml`](configs/train_best.yaml).

Только обучение, без скачивания test и без submission:

```bash
bash scripts/train_best.sh --no-submission
```

Другой YAML:

```bash
CONFIG=configs/my_experiment.yaml bash scripts/train_best.sh
```

Важно: этот launcher читает original/native train из `data/raw` и не создаёт
q98 576-кэш scored HSE-run. До переноса q98-preprocessing в репозиторий online
команда не является точным воспроизведением hidden score `0.941223`.

## Ручная загрузка данных

```bash
DOWNLOAD_WORKERS=16 EXTRACT_WORKERS=8 bash scripts/download_data.sh all
```

Допустимые targets: `train`, `test`, `all`. Для сохранения ZIP после распаковки:

```bash
KEEP_ARCHIVES=1 bash scripts/download_data.sh all
```

Warm-start хранится по пути и URL из YAML, а не из `.env`:

```yaml
warm_start:
  path: checkpoints/pretrained/tiom4eg-sota.pth
  url: https://disk.360.yandex.ru/d/7qva61QBvb8-dg
  download_workers: 8
```

При существующем checkpoint повторная загрузка не выполняется.

## Структура каталогов portable pipeline

```text
data/
  downloads/                 временные ZIP и resume-части
  raw/                       распакованные официальные данные
  index/                     grouped train index и manifest
checkpoints/<run>/<stage>/    best/last checkpoints и JSON-метрики
logs/<run>/<stage>/           config, split, train log, Comet state
submissions/<run>/            submission.csv и PNG-маски
submissions/<run>.zip         готовая посылка
```

Каталоги можно перенести в секции `paths` YAML; поддерживаются абсолютные пути.

## Comet logging

При доступной сети и `COMET_API_KEY` логируются:

- конфигурация запуска;
- train losses, LR и throughput;
- AIC, Dice, FPR и выбранные thresholds после каждой эпохи;
- Dice по площади GT и complete-miss rate;
- неизменные positive/negative из train и validation на каждой эпохе;
- `best.json` и `history.json`.

`test` в именах Comet samples означает размеченный validation split из train,
а не конкурсный test. Настоящий test во время обучения не читается.

Для offline Comet без API key нужно явно включить tracker и выбрать offline mode:

```yaml
comet:
  enabled: true
  mode: offline
```

Полностью отключить интеграцию:

```yaml
comet:
  enabled: false
```

HSE offline sbatch всегда отключает Comet независимо от `.env`.

## Проверки

Локальный end-to-end smoke без сети и конкурсных данных:

```bash
python scripts/smoke_test.py
```

Строгий FLOPs count текущей архитектуры:

```bash
python -m aic.flops_check \
  --sizes 576 \
  --encoder tu-maxvit_tiny_tf_512.in1k \
  --decoder unet \
  --decoder-channels 128 64 32 16 8 \
  --stem \
  --forensic-activation abs
```

Ожидаемое значение: **98.929518144 strict GFLOPs**. Это почти весь лимит 100;
запас составляет около 1.0705 GFLOPs. `thop`, `fvcore` и `ptflops` обычно
показывают MACs, которые для сравнения с условием нужно умножать на два.

Перед финальным submit отдельно измерьте batch-1 latency полного pipeline на
H100: ограничение соревнования — 50 ms на изображение.

Проверка синтаксиса без запуска обучения:

```bash
python -m compileall -q aic scripts
bash -n scripts/train_best.sh
bash -n scripts/download_data.sh
bash -n scripts/train_hse_offline.sbatch
```

## Model soup

Несколько checkpoint одной architecture version можно объединить в один набор
весов без дополнительного inference forward:

```bash
python -m aic.soup \
  --checkpoints checkpoints/seed42/final/best.pth checkpoints/seed43/final/best.pth \
  --data data/raw \
  --index data/index/stage1/train.csv \
  --out checkpoints/soup/best.pth \
  --bn-batches 200
```

Скрипт проверяет совместимость, усредняет EMA-веса и пересчитывает BatchNorm
statistics. Прямой ансамбль или TTA текущей модели недопустимы: один forward
уже стоит 98.93 strict GFLOPs.

## Исторические документы

`FINDINGS.md`, `EDA_FINDINGS.md` и `FIXES.md` фиксируют предыдущие итерации
решения. В них встречаются старые архитектуры, `architecture_version=2`,
512×512, SCSE, Focal loss и старые FLOPs. Они не являются инструкцией запуска
текущего `architecture_version=3`; актуальные источники — этот README,
`SOLUTION.md`, `configs/train_best.yaml` и `scripts/train_hse_offline.sbatch`.
