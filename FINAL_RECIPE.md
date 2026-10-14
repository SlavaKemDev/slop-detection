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

Comet: `aiijc26-slava-stage2-eda-moe`. Конфигурация, split/hash, история и
`best.pth`/`last.pth` лежат в `/workspace/final-runs/<run>`.
После обучения сохранить метрики и best/last лучшего по stage2 AIC запуска,
проверить локальные hashes и удалить Vast-инстанс. Для следующего эксперимента
инстанс с данными можно остановить (оплата только диска), перенести данные через
Vast MCP на новый, проверить копию и удалить старый. Checkpoints проигравшего
MoE можно не переносить на Mac. Лимит всех расходов — $20.

До сдачи выбранный checkpoint проверяется на H100 80 GB:

```bash
python scripts/benchmark_final.py --checkpoint /workspace/final-runs/<run>/best.pth \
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

Инференс выбранного checkpoint использует `aic.predict` (num_experts восстанавливается
из checkpoint), только RGB и сохранённые validation-пороги. Полный конкурсный
test/submission и demo-комплект готовятся отдельным финальным шагом на сервере.
