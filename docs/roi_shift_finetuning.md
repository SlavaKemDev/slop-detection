# Дообучение B384 с согласованностью при сдвиге

Рецепт дообучает `runs_omp/soup_sel/B.pth`: два соседних кропа одного изображения должны давать близкие вероятности для общих пикселей. A448 остаётся фиксированной частью конкурсного ROI-пайплайна. Результат эксперимента нужно оценивать по сохранённой валидации; улучшение качества заранее не предполагается.

## Зафиксированные входы

Ветка эксперимента — `roi-shift-consistency`. Исходники и настройки находятся в Git, исторический каталог `work_omp/code` для запуска этого рецепта не используется.

| Артефакт | Путь относительно `/scratch/ws/aaturevich-aic` | SHA256 |
|---|---|---|
| Фиксированная A448 | `runs_omp/soup_sel/A.pth` | `59a95cf2e297cba62fd9ecede304c1c6fafee578e7a1bc27ac3a20efa2895300` |
| Начальные EMA-веса B384 | `runs_omp/soup_sel/B.pth` | `11fdbf83071234897bac924a66d8dcb6f0b98022f4c7df9a19d7265392f76e7b` |
| Исходный индекс донора | `work_omp/meta/final_index_nano.csv` | `fe9a3ba4b7cb7919ea0174334f1532aba3960b105975301d2dd2b0d64dc86e4a` |
| Развёрнутый train | `runs_omp/logs/roiB384_nano/train_split.csv` | `c51c19a1fb8606f7a3d479126bbca64053e457bf0a81f81a9941b158256345ca` |
| Развёрнутый validation | `runs_omp/logs/roiB384_nano/val_split.csv` | `53913fe2bdb7f1050c412ad5f8e6db58144e0b55a891afedabe316e9dd408a61` |

Побайтовая копия исходного индекса сохранена в `configs/roi_shift/final_index_nano.csv.gz`; время в заголовке gzip равно нулю. `dataset_manifest.json` фиксирует хеши сжатого и распакованного файла, источники и размеры. Перед обучением launcher восстанавливает CSV, заново вызывает `aic.index.build_index` и проверяет SHA256 обеих развёрнутых выборок.

Состав данных сохраняется по указанию пользователя: **208 501 строка train и 2 619 строк validation**, с исходными группами и повторениями. Используются разрешённые stage1 train, stage2 train и дополнительные официальные пары nanobanana. Из 19 948 nano-пар исторический рецепт оставил 16 731 пару и повторил каждую трижды; их маски получены из разницы исходника и редактирования, это псевдоразметка. Её рецепт и связь сохранённых nano-номеров с исходными именами записаны в manifest и `nano_source_map.csv.gz`. В индекс не добавляются внешние сгенерированные наборы, конкурсный test и пользовательские изображения.

SOUP состоит из 15 arms. У всех одинаковый validation; 12 использовали `final_index_nano.csv`, а `syn`, `rsz`, `rsz2` — `final_index.csv` без nano. В чекпоинте SOUP поле `args` унаследовано от первого nano-arm; новый запуск следует именно этому сохранённому nano-индексу. Полный список arms, их весов и настроек находится в `parent_config.json`.

RGB читается из `data_native`, затем `data_stage2`; маски — из `data`, затем `data_stage2`. Сохраняется исходный порядок разрешения относительных путей. Launcher на сервере хеширует содержимое всех файлов, на которые ссылаются train и validation, и записывает `data_files.jsonl`. Это отдельная проверка фактических данных поверх хешей CSV.

## Настройки обучения

Единственный исполняемый рецепт — `configs/roi_shift/train.json`:

| Параметр | Значение |
|---|---|
| Размер каждого входа B | 384 × 384 |
| Эпохи / learning rate | 4 / `1e-5` |
| Batch | 6 пар, то есть 12 видов за один forward |
| Выборка за эпоху | 12 500 пар, около 25 000 видов; `drop_last=True` оставляет 24 996 видов |
| Сдвиг второй рамки | целые `dy, dx` от −4 до +4, без пары `(0, 0)` |
| Consistency loss | L1 между sigmoid-вероятностями общих пикселей, вес `1.0` |
| Исключаемая граница каждого кропа | 16 пикселей |
| Optimizer / scheduler / EMA | AdamW, cosine с warmup `0.05`, EMA `0.999` |
| Доля отрицательных / stage2 в sampler | `0.20` / `0.75` |
| Seed / sampler seed | 42 / 42 |

Оба вида получают GT-сегментацию и существующий supervised loss. Consistency сравнивает карты после точного целочисленного совмещения; интерполяция для совмещения не нужна. JPEG, отражения и фотометрические преобразования применяются к общей области **до** выделения двух кропов. Общая область имеет размер **392 × 392**: 384 плюс запас по 4 пикселя с каждой стороны. Этот режим не меняет масштаб RGB; маленький кадр дополняется отражением. Сохранённое поле `augmentation_size=1024` в режиме native crop не определяет размер этой области.

B инициализируется EMA-весами SOUP. Во время парного обучения статистики BatchNorm фиксированы, Dropout и DropPath выключены. Обучаемые параметры B продолжают получать градиенты. A используется для ROI-валидации с фиксированными весами.

## Окружение и проверка воспроизводимости

На HSE используется существующее окружение `/scratch/ws/aaturevich-aic/venv_s2`: Python **3.10.15**, PyTorch **2.5.1+cu121**, torchvision **0.20.1+cu121**, timm **1.0.24**, NumPy **2.2.6**, pandas **2.3.3**. Полный проверяемый список находится в `runtime_versions.json`, прямые зависимости — в `runtime-requirements.txt`. Исторический `requirements.txt` содержит другие версии и не описывает это окружение.

SLURM-скрипт выделяет одну V100, включает строгие детерминированные алгоритмы, фиксирует настройки cuBLAS и запускает `scripts/smoke_shift_gpu.py` **до** полного обучения. Smoke использует искусственные RGB/GT-тензоры для проверки реального B384: повтор первого шага и продолжение со следующей эпохи должны дать побитово равные model, optimizer, EMA, scheduler и scaler. Также проверяются конечные loss и неизменность BatchNorm-статистик. При ошибке smoke обучение не начинается.

Каждая эпоха получает собственный воспроизводимый seed для sampler, worker-процессов и аугментаций. Чекпоинты содержат model, optimizer, EMA, scheduler, scaler и историю. Resume поддерживается **на границах эпох** при том же коммите, данных, runtime и V100. Побитовая идентичность на другом GPU, CUDA или наборе библиотек не заявляется.

В строгом CUDA-режиме префиксные суммы бинарных меток Lovász считаются в целых числах. Bilinear resize forensic-признаков сохраняет исходный forward, а его backward использует детерминированные матричные произведения вместо атомарного накопления. Параметры модели и инференс не меняются. ROI-валидация использует исходные OpenCV-декодирование и FP16 CUDA graphs; для неё создаётся отдельная копия B, поэтому EMA остаётся FP32.

## Commit, push и запуск на hse-hpc

Сначала зафиксировать локальные изменения в ветке `roi-shift-consistency`, проверить состав коммита и отправить его. В коммит должны входить код рецепта, тесты, эта инструкция и `configs/roi_shift`; веса и персональные ключи не требуются.

```bash
git switch roi-shift-consistency
git status --short
# После добавления относящихся к рецепту файлов:
git diff --cached --stat
git commit -m "Add reproducible B384 shift-consistency fine-tuning"
git push -u origin roi-shift-consistency
git rev-parse HEAD
```

Затем в SSH-сессии на сервере создать отдельный Git checkout либо обновить уже созданный. Проверить, что полученный commit совпадает с локальным:

```bash
ssh hse-hpc
W=/scratch/ws/aaturevich-aic
if [ ! -d "$W/slop-detection-roi-shift-consistency/.git" ]; then
  git clone --single-branch --branch roi-shift-consistency \
    git@github-slop-detection:SlavaKemDev/slop-detection.git \
    "$W/slop-detection-roi-shift-consistency"
fi
cd "$W/slop-detection-roi-shift-consistency"
git status --short
test -z "$(git status --porcelain)"
git switch roi-shift-consistency
git pull --ff-only origin roi-shift-consistency
git rev-parse HEAD

RUN=roiB384_shift_v1 sbatch scripts/slurm/finetune_roi_shift.sbatch
```

Для нового запуска нужен свободный `RUN`: launcher отказывается перезаписывать существующую папку. Скрипт запрашивает одну V100 в partition `rocky`, 8 CPU и до 8 часов. Учёт RAM на HSE выключен, используется значение partition по умолчанию. SLURM-лог записывается в `/scratch/ws/aaturevich-aic/logs/roi-shift-ft-<JOBID>.out`.

Перед первым optimizer step launcher проверяет чистоту Git, runtime, веса A/B, исходный индекс, развёрнутые train/val и содержимое файлов датасета. Проверка содержимого проходит по всему разрешённому train/validation и может занять заметное время. Во время неё в логе выводится `Data content SHA256: …`.

Продолжить тот же запуск после последней сохранённой эпохи:

```bash
cd /scratch/ws/aaturevich-aic/slop-detection-roi-shift-consistency
RESUME=1 RUN=roiB384_shift_v1 sbatch scripts/slurm/finetune_roi_shift.sbatch
```

Для resume нужны `runs_shift/roiB384_shift_v1/last.pth` и прежний `reproducibility.json`. Launcher повторно проверяет commit и хеш содержимого датасета. Прерванная несохранённая эпоха выполняется заново.

## Валидация и артефакты

Выбор `best.pth` использует **ROI AIC на исходных 2 353 stage2 validation-примерах**: 1 921 изменённое изображение и 432 чистых исходника. Сохраняются A448, выбор ROI `mass`, замена области предсказанием B384, пороги **0.65 внутри ROI / 0.55 снаружи**, без классификационного gate. Порогов по test или пользовательским изображениям нет. Дополнительные shift-метрики оцениваются на фиксированном подмножестве этой же validation; они не заменяют ROI AIC при выборе эпохи.

Результаты находятся в `/scratch/ws/aaturevich-aic/runs_shift/<RUN>/`:

- `reproducibility.json`, `data_files.jsonl`, `pip-freeze.txt`, `hardware.txt` — commit, входы, среда и содержимое данных;
- `index.csv`, `train_split.csv`, `val_split.csv`, копии конфигураций и `command.json` — точные входы и команда;
- `initial_validation.json`, `history.json`, `best.json` — исходная оценка и метрики эпох;
- `last.pth`, `epoch_XX.pth`, `best.pth` — полное состояние последней эпохи, сохранённые эпохи и выбранный checkpoint.

Сравнивать нужно исходную и дообученную B с одной и той же A и политикой. `best.pth` означает лучшую завершённую эпоху этого запуска; само наличие файла не подтверждает улучшение относительно исходного SOUP.

## Сабмит дообученной модели

Запуск `roi_shift_soup_sel_v1` завершил 4 эпохи; лучшая — четвёртая, ROI AIC **0.9236688** против исходных **0.9151222** на прежней validation. Веса A448 остаются исходными; новый B384 загружается из `best.pth`, используется его EMA. Для теста сохраняется исходный конкурсный инференс с CUDA graphs, без Advanced и без смены порогов.

`configs/roi_shift/submission_policy.json` фиксирует оба checkpoint, их SHA256, тестовый CSV, runtime и параметры. Для независимости от старых каталогов исходная A448 сохранена как `runs_shift/roi_shift_soup_sel_v1/A.pth` с тем же SHA256 `59a95cf2e297…`. После коммита локальных изменений и `git pull --ff-only` на hse-hpc:

```bash
cd /scratch/ws/aaturevich-aic/slop-detection-roi-shift-consistency
POLICY_JSON=configs/roi_shift/submission_policy.json \
POLICY=roi_gateA_nogate NAME=roi_shift_soup_sel_v1_nogate \
  sbatch --partition=rocky --gpus=v100:1 scripts/slurm/predict_roi.sbatch
```

Результат — `/scratch/ws/aaturevich-aic/submissions_omp/roi_shift_soup_sel_v1_nogate.zip`. Скрипт проверяет все 1 890 масок: соответствие шаблону, размеры исходных кадров, одноканальный PNG, значения 0/255 и точный состав ZIP. Соседний `.manifest.json` содержит commit инференса, версии зависимостей, SHA256 весов и архива. При повторном запуске нужен новый `NAME`: существующие результаты не перезаписываются. В конкурс загружается только ZIP.

## Ограничение исходной валидации

Аудит выявил 23 nano source ID, совпадающих с активными validation-группами, включая 10 stage2-групп. В развёрнутой validation это 144 строки, из них 131 stage2. Связь установлена по сохранённым исходным именам и принятому командному правилу canonical ID; точное совпадение RGB проверить не удалось, поскольку исходный nano ZIP и source-изображения в проверенных каталогах не сохранились.

Эти связи уже присутствовали при обучении SOUP. По указанию пользователя новый рецепт сохраняет тот же индекс, train и validation; диагностический список `parent_nano_overlap_groups` ничего не удаляет. Значение ROI AIC остаётся сопоставимым с исходным рецептом, но его нельзя описывать как оценку на новом независимом holdout. История stage1-предобучения и все возможные переименованные либо перекодированные дубликаты отдельно не переаудированы. Конкурсные test-наборы в этот процесс не входят.
