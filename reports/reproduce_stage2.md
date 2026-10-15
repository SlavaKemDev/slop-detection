# Воспроизведение stage2: замороженные веса → submission

Инструкция для ветки `slava-stage2-eda-moe`, актуальна на 15 октября 2026.
Повторный инференс использует существующий `best.pth` без обучения и без
скачивания encoder weights. Общий текущий кандидат — single-warm с рецептом
на 6 эпох; **окончательный выбор решения ещё не зафиксирован**. Поэтому ниже
`RUN_DIR` задаётся явно после выбора по разрешённой train-validation.
SHA весов не подставляется заранее: его вычисляют для реально выбранного файла.

Архивы, подготовка полных данных, обучение и полный test-инференс выполняются
на согласованном GPU-сервере. На Mac эти команды не запускать: локально
допустимы bounded smoke и чтение малых отчётов. Эта инструкция сама ничего
не скачивает. Для воспроизведения инференса не нужны train RGB/GT и `.env`.

## Входные файлы и окружение

Нужны checkout этого кода, доверенный замороженный checkpoint, уже имеющийся
официальный `test_stage2.zip` и его исходный `test_stage2/test.csv`, сохранённый
отдельным файлом. Архив RGB распаковывать не требуется. `img_path` в CSV имеет
конкурсный вид `test_stage2_img/<name>.jpg`; внутри ZIP читается
`test_stage2/` + `img_path`. Подготовленные HF-пути `test/images/...`
в этот CSV не подставляются.

Снимок **только metadata-версий** текущего сервера `56007062`; получение
версий не импортировало модели и не использовало GPU, данные или `.env`:

| Компонент | Версия |
|---|---|
| Python | 3.11.10 |
| torch | 2.5.1+cu124 |
| torchvision | 0.20.1+cu124 |
| segmentation-models-pytorch | 0.5.0 |
| timm | 1.0.15 |
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| Pillow | 11.1.0 |
| albumentations | 2.0.8 |
| opencv-python-headless | 4.10.0.84 |
| comet_ml | 3.58.8 |

Это снимок выбранных Python-пакетов, не полный lock ОС, драйвера и backend.
Базовые зависимости находятся в корневом `requirements.txt`; исторический
V100-профиль не заменяет приведённый снимок окружения.

## Инференс и проверка формата

Команды ниже выполняются из корня репозитория на сервере с готовыми входами.
Заменить `SELECTED_FROZEN_RUN` на каталог выбранного завершённого run.
Выход должен быть новым: `aic.predict` сам не защищает существующую папку.

```bash
set -euo pipefail
RUN_DIR=/workspace/final-runs/SELECTED_FROZEN_RUN
CHECKPOINT="$RUN_DIR/best.pth"
TEST_ARCHIVE=/workspace/test_stage2.zip
TEST_CSV=/workspace/test.csv
OUT=/workspace/submissions/frozen-stage2
MANIFEST_SHA=2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329
export OMP_NUM_THREADS=4 NO_ALBUMENTATIONS_UPDATE=1
[[ -f "$CHECKPOINT" && -f "$TEST_ARCHIVE" && -f "$TEST_CSV" ]]
[[ ! -e "$OUT" && ! -e "$OUT.zip" ]]
mkdir -p "$(dirname "$OUT")"

# Проверка metadata checkpoint на CPU, без построения модели.
python - "$CHECKPOINT" "$MANIFEST_SHA" <<'PY'
import json, math, sys, torch
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert checkpoint["manifest_sha256"] == sys.argv[2]
state = checkpoint.get("ema") or checkpoint["model"]
assert state, "Expected frozen weights"
assert all(math.isfinite(checkpoint["best"][k]) and 0 <= checkpoint["best"][k] <= 1
           for k in ("threshold", "cls_threshold", "min_area"))
print(json.dumps({"epoch": checkpoint["epoch"], "best": checkpoint["best"],
                  "weight_source": "ema" if checkpoint.get("ema") else "model",
                  "amp_dtype": checkpoint.get("amp_dtype"),
                  "channels_last": checkpoint["args"].get("channels_last", False)}, indent=2))
PY

python -m aic.predict \
  --data "$TEST_ARCHIVE" --test-csv "$TEST_CSV" --path-prefix test_stage2/ \
  --checkpoint "$CHECKPOINT" --use-ema --batch-size 1 --num-workers 4 \
  --out "$OUT" --zip

python scripts/validate_final_submission.py \
  --submission "$OUT.zip" --test-csv "$TEST_CSV" \
  --data "$TEST_ARCHIVE" --path-prefix test_stage2/ \
  > "$OUT.validation.json"

sha256sum "$CHECKPOINT" "$TEST_ARCHIVE" "$TEST_CSV" "$OUT.zip" \
  > "$OUT.inputs-and-output.sha256"
```

`--path-prefix test_stage2/` обязателен: исторический default `aic.predict`
равен `test_stage1/`. Пороги `--threshold`, `--cls-threshold`, `--min-area`
не переопределяются: берутся `checkpoint["best"]`, выбранные на stage2
train-validation. `--use-ema` берёт `checkpoint["ema"]`, если оно есть,
иначе `checkpoint["model"]`, как реализовано в `aic.predict`. У checkpoint
из `scripts/evaluate_final_experts.py` экспортированная frozen policy уже
содержит EMA-derived веса в `model`, а `ema=None`; повторное обучение не нужно.
Для такого экспорта `RUN_DIR` — каталог выбранной policy с её `best.pth`.
Проверка выше принимает оба формата. Отдельный
`best.json` не является входом `aic.predict`, authoritative значения находятся
в самом `.pth`.

Архитектура, input size, число heads и `channels_last` восстанавливаются из
`checkpoint["args"]`. В текущих B4 run используется NHWC и CUDA autocast BF16;
код выбирает BF16, когда сохранён `amp_dtype=bfloat16`, иначе FP16. На CPU
autocast отключён. На вход модели передаётся только нормализованное RGB.
Для MoE маршрут выбирает RGB-router, без GT, original или source-family.

Вероятности маски сначала линейно увеличиваются до native-размера RGB,
затем применяются сохранённые mask threshold, class gate и min-area gate.
Результат — отдельный одноканальный PNG mode `L`, значения только 0/255,
в `predictions/<stem>_pred.png`. В корне ZIP находится `submission.csv`
с колонками `img_path,prediction_path`, исходными идентификаторами и порядком
всего официального CSV. Валидатор проверяет полное покрытие без лишних файлов,
уникальный путь маски для каждой строки, PNG/L/0–255 и native-размер;
для последнего нельзя опускать `--data`. Никакого GT он не использует.

Для регистрации готового ZIP в **существующем** Comet run после успешной
проверки, только на сервере с уже настроенным `.env`:

```bash
bash scripts/run_comet.sh scripts/log_final_submission.py \
  --run-dir "$RUN_DIR" --submission "$OUT.zip" --validation "$OUT.validation.json"
```

Logger читает именно `$RUN_DIR/best.pth` и `$RUN_DIR/comet.json`, сохраняет
SHA весов/ZIP и выбранные параметры; `CHECKPOINT` выше должен указывать на
этот же файл. Готовый wrapper `scripts/prepare_final_submission.sh RUN_DIR NAME`
выполняет predict → validate → Comet с теми же batch1/workers4 и prefix;
он требует `comet.json` и готовые файлы, ничего не скачивает.

## Подготовка источников и обучение: только сервер

Инференс выше не требует повторной подготовки или обучения. Для отдельного
воспроизведения экспериментов нужны разрешённые `train_stage1.zip` и
оригинальный `train_stage2.zip`, уже полученные на GPU-сервере по реестру
в [STATEMENT.md](../STATEMENT.md). Полные архивы на Mac не скачиваются.
Пример подготовки из существующих серверных архивов:

```bash
export FINAL_DATA_DIR=/workspace/final-data
export FINAL_RUN_DIR=/workspace/final-runs
python scripts/prepare_final_data.py --out "$FINAL_DATA_DIR" \
  --stage1 /workspace/train_stage1.zip --stage2-archive /workspace/train_stage2.zip \
  --seed 42 --val-ratio 0.08 --stage1-train-limit 12000 \
  --stage1-val-limit 512 --stage1-val-neg-limit 256 \
  --download --allow-full-download --workers 16
printf '%s  %s\n' "$MANIFEST_SHA" "$FINAL_DATA_DIR/index.csv" | sha256sum -c -
```

Полные метаданные обоих этапов группируются **до** ограничения stage1:
нормализованные scene ID, связанные original/edit и общий GT-путь связываются
в компоненту; один group получает один fold по seed42/hash. Stage2 остаётся
полным. Original clean-негатив наследует fold связанных edits; stage1 src-negatives
пережимаются q100 при чтении, stage2 originals не пережимаются. GT бинаризуется
как `>128`. Один недекодируемый предоставленный stage1 original исключается
только из clean-строк, не удаляя edits и не меняя группы. Pixel-SHA audit
originals останавливает подготовку при exact RGB между fold; все выбранные
val-edits строго декодируются. Полученный `index.csv` содержит 44 596 строк;
его ожидаемый SHA задан `MANIFEST_SHA` выше. При несовпадении не продолжать
эксперимент с новым split. `--prepared-index` заставляет trainer использовать
сохранённые fold, без повторного случайного разбиения.

Архив stage2 сопоставляется с pinned train-метаданными; создание источников
из локальных архивов не требует HF-запросов по каждому изображению. Подготовка
идёт на CPU серверного узла, обучение — на его GPU. Train `.env` содержит
Comet credentials; launcher загружает их на сервере, не печатая значения.
Проект всех запусков — `aiijc26-slava-stage2-eda-moe`.

| Launcher | Смысл и команда на сервере |
|---|---|
| `scripts/train_final.sh` | Исходные single/MoE B4@768, 10×12 000, batch8, LR2e-4, EMA0.99, 75% stage2/30% clean, base/NHWC. Только пустой run root: скрипт также может скачать полные train-архивы при отсутствии index и не защищает уже существующие pilot outputs. |
| `bash scripts/train_final_warm_moe.sh 1` / `2` | Single-control / MoE от одного baseline EMA, 6×12 000, LR5e-5; `1` даёт `b4-768-single-warm`. Проверяется zero-step native val при parent-порогах. |
| `bash scripts/train_final_warm_officialneg.sh` | Warm-single; единственное изменение — 50% official negatives внутри stage1 clean-страты. |
| `bash scripts/train_final_lightfreq.sh 1` / `2` | Scratch-контроль выбранной архитектуры: только stage2 frequency aug заменяется на JPEG85–100 p0.2. |
| `bash scripts/train_final_maxvit.sh` | MaxViT-T@512 single, ImageNet encoder, без stage1-trained ancestor; прочие controls исходного B4 pilot сохранены. |
| `bash scripts/resume_final_moe.sh` | Продолжение конкретного MoE `last.pth` с optimizer/scheduler, не новый scratch-run. Известный численный сбой resume описан в [диагностике](resume_nan_diagnostic.md); этот launcher не нужен для инференса. |

Warm/MaxViT/lightfreq launchers защищают существующий output. Первичные pilot
запуски и обучение с ImageNet initialization могут скачивать encoder weights:
их запускают только на согласованном сервере. Исторический
`scripts/train_best.sh` не является рецептом финального этапа.

## Границы воспроизводимости

Freeze включает код, checkpoint EMA либо экспортированной policy, сохранённые пороги, размер, AMP/layout и
исходный CSV. Test используется только для финального инференса и проверки
формата; ни GT test, ни public score, ни распределения test-предсказаний не
используются для обучения, выбора весов или порогов. В этой документационной
задаче выполнены только локальные `--help` для predict/validate/prepare/train
и чтение server package metadata; инференс и обучение не запускались.

ZIP timestamps могут менять SHA контейнера при повторной упаковке даже
одинаковых предсказаний. Для сравнения результата проверяют имена и bytes
PNG/CSV entries внутри ZIP, а не только SHA всего архива. Побитовое равенство
PNG между разными GPU/backend не обещается: near-threshold арифметика может
различаться.
Сохранять исходные freeze-артефакты, SHA и JSON проверки. Полный end-to-end
лимит 50 ms на H100 80 GB **не измерен по просьбе пользователя не арендовать
дорогой H100**; FLOPs не подтверждают время. Соответствие hardware deadline
этой инструкцией не заявляется.
