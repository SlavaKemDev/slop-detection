# Эксперимент slava-stage2-eda-moe

EDA: [EDA_FINDINGS_STAGE2.md](EDA_FINDINGS_STAGE2.md).
Первое сравнение — EfficientNet-B4+UNet @768, один decoder против двух
supervised top-1 experts. Strict model forward 84.016 GFLOPs; требуется отдельный
замер полного инференса на H100. Никакие test-данные не участвуют в обучении.

Локально, без конкурсных данных и скачивания весов:

```bash
.venv/bin/python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 .venv/bin/python scripts/smoke_final.py
```

На согласованном Vast-инстансе с RTX 4090, 24 GB VRAM и 150 GB диска:

```bash
python -m pip install -r requirements.txt
# .env переносится без просмотра; публичный HF-датасет не требует токена.
timeout 6h bash scripts/train_final.sh > /workspace/train.log 2>&1
```

Скрипт читает .env только на сервере, требует COMET_API_KEY/COMET_WORKSPACE,
скачивает stage1 ZIP только на сервер, выбирает 12 000 stage1 train-строк и
до 512 positive/256 official negative val-строк после общего группового split.
Stage2 train используется целиком с выделенной валидацией. Все negative-исходники
наследуют фолд своей сцены. Сохраняются данные, manifest и SHA256 группового split.
`--prepared-index` запрещает пересчитывать split при обучении.
Stage1 ZIP скачивается четырьмя HTTP-потоками по 32 MiB с проверкой Range и CRC;
уже скачанный префикс сохраняется при возобновлении. На локальном Mac этот
downloader не запускается.
Stage2 берётся из официального train-архива Яндекс Диска с проверкой известного
SHA256 и тем же отображением путей, что в HF-репозитории. Это избегает HTTP 429
при массовой анонимной загрузке отдельных HF-файлов. Метаданные и групповой
split остаются теми же; тестовые архивы рецепт не скачивает.

Обе модели: 10 epochs × 12 000 sampled examples, batch8, LR2e-4, cosine/warmup,
EMA0.99, 75% stage2, 30% clean. Seed42 одинаковый. Native-stage2 AIC выбирает
пороги и best checkpoint; per-family Dice, official-stage1 FPR, router quality
логируются отдельно. Это пилотный бюджетный рецепт; итоговое качество устанавливается
фактическим обучением, а не EDA или FLOPs.

После двух пилотов проверяем, помогает ли маршрутизатор: те же stage2 val RGB
прогоняются через RGB top-1, каждый отдельный decoder и средние веса двух
decoder/head (alpha=0.5). Это четыре обычных RGB-решения; GT-маршрутизация
не используется. Общие encoder/stem/classifier сохраняются. Single-head export
совместим с `aic.predict`; если baseline лучше или равен, новый export не создаётся.

```bash
bash scripts/run_comet.sh scripts/evaluate_final_experts.py \
  --checkpoint /workspace/final-runs/b4-768-moe/best.pth \
  --data /workspace/final-data --index /workspace/final-data/index.csv \
  --baseline-result /workspace/final-runs/b4-768-single/best.json \
  --out /workspace/final-runs/expert-comparison
```

Отдельная EDA-гипотеза: stage2 edits имеют очень маленькие GT-области, а в
ограниченной JPEG-выборке обе метки имеют высокое качество сжатия. Сильные
Blur/Noise/Downscale и JPEG q55 могут стирать признаки. Рецепт
`bash scripts/train_final_lightfreq.sh 1` повторяет обучение одиночного B4 с нуля,
меняя только stage2-частотные аугментации на JPEG q85–100 с p=0.2. Stage1,
геометрия/цвет, sampler, split и все hyperparameters сохраняются. Для двух
experts передаётся `2`; размер датасета/валидации не меняется. Преимущество этой
гипотезы устанавливается запуском, а не наличием нового пресета.

Для проверки старта MoE от обученного baseline предусмотрен парный контроль:

```bash
bash scripts/train_final_warm_moe.sh 1  # single control
bash scripts/train_final_warm_moe.sh 2  # cloned family heads
```

Оба запуска берут EMA одного и того же `b4-768-single/best.pth`, обучаются
6 epochs × 12 000 samples, LR5e-5, прежние base-аугментации и sampler.
MoE копирует decoder/head/BN buffers в независимые головы, сохраняя свежий router.
Known positive families получают разные головы; clean routes случайные. Одинаковые
веса на старте не означают одинаковые градиенты. Все tensor keys/shapes/dtypes,
архитектура и manifest проверяются до копирования. До первого update native-val
проход сравнивает AIC с parent при его же порогах: расхождение более 0.01
останавливает запуск (допуск учитывает BF16 вычисления при разных размерах
подбатчей). Initial metrics, parent epoch/EMA/SHA256 записываются в Comet и
`initial.json`. При ухудшении дообучения исходный baseline остаётся кандидатом.

Comet: `aiijc26-slava-stage2-eda-moe`. Конфигурация, split/hash, история и
`best.pth`/`last.pth` лежат в `/workspace/final-runs/<run>`.
После обучения сохранить метрики и best/last лучшего по stage2 AIC запуска,
проверить локальные hashes и удалить Vast-инстанс. Для следующего эксперимента
инстанс с данными можно остановить (оплата только диска), перенести данные через
Vast MCP на новый, проверить копию и удалить старый. Checkpoints проигравшего
MoE можно не переносить на Mac. Лимит всех расходов — $20.

До сдачи выбранный checkpoint проверяется на H100 80 GB:

```bash
bash scripts/run_comet.sh scripts/benchmark_final.py --checkpoint /workspace/final-runs/<run>/best.pth \
  --data /workspace/final-data --index /workspace/final-data/index.csv \
  --out /workspace/final-runs/<run>/benchmark.json
```

Команда требует унаследованные Comet-переменные, скачиваний не делает и проверяет
SHA256 того же manifest. Batch1, три warmup, до 16 held-out stage2 RGB, EMA,
точность и layout checkpoint; замер включает чтение RGB, подготовку, модель,
native-resize, пороги и запись PNG. FLOPs считаются для каждого эксперта отдельно;
отчёт записывает GPU/CPU, версии и p50/p95/max в Comet. Результат на другой GPU
не подтверждает лимит H100; ограниченная выборка также не гарантирует deadline
для каждого возможного размера изображения или другого CPU/диска.

После окончательного выбора весов/порогов финальный инференс запускается на
официальном stage2 test ZIP. Его CSV извлекается как обычные метаданные; модели
нужен только RGB. `img_path` в submission сохраняется из этого CSV:

```bash
python -m aic.predict --data /workspace/test_stage2.zip --test-csv /workspace/test.csv \
  --path-prefix test_stage2/ --checkpoint /workspace/final-runs/<run>/best.pth \
  --batch-size 1 --out /workspace/submission-stage2 --zip
python scripts/validate_final_submission.py --submission /workspace/submission-stage2.zip \
  --test-csv /workspace/test.csv --data /workspace/test_stage2.zip --path-prefix test_stage2/
```

`num_experts`, EMA, точность и validation-пороги восстанавливаются из checkpoint.
Валидатор проверяет точные строки/порядок CSV, отдельные PNG `L` со значениями
0/255, native-размеры RGB и отсутствие лишних/небезопасных файлов ZIP. Он не
читает GT. Полный конкурсный test/submission и demo-комплект готовятся отдельным
финальным шагом на сервере; готовность не следует из синтетического smoke.
