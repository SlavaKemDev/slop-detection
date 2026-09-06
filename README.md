# v5 combined native continuation

Независимый исходный пакет решения, создавшего run
`v5_combined_ep12_native_4x50k` на HSE cHARISMa. Ветка намеренно не наследует
`slava-fix1`: её история начинается с этого experiment bundle.

## Документация

- [`STATEMENT.md`](STATEMENT.md) — условие задачи, метрика и ограничения;
- [`SOLUTION.md`](SOLUTION.md) — устройство именно этого v5-решения;
- [`EDA_FINDINGS.md`](EDA_FINDINGS.md) — состав валидации и разрезы качества;
- [`FINDINGS.md`](FINDINGS.md) — подтверждённые выводы по run;
- [`FIXES.md`](FIXES.md) — изменения, сделанные в v5 pipeline;
- [`IMPROVEMENT_RECOMMENDATIONS.md`](IMPROVEMENT_RECOMMENDATIONS.md) — следующие
  эксперименты без подмены текущего результата;
- [`REVIEW_PACKAGE.md`](REVIEW_PACKAGE.md) — аудит состава immutable bundle.

`AGENTS.md` содержит рабочие правила репозитория и не является описанием модели.

## Результат

- validation AIC: `0.9521260799322314`;
- Dice positive: `0.9107135720935572`;
- FPR official negative: `0.0025157232704402514`;
- лучший pixel threshold: `0.49`;
- лучший classification threshold: `0.80`;
- строгие FLOPs: `98.630919744 GFLOPs`;
- V100 FP16 forward, batch 1: `30.17 ms` в зафиксированном benchmark scope.

Полные конфигурация, история, preflight и provenance находятся в
[`run_metadata/v5_combined_ep12_native_4x50k`](run_metadata/v5_combined_ep12_native_4x50k).

## Что именно сохранено

`code_manifest.sha256` перечисляет побитово неизменный код experiment bundle
`/scratch/ws/aaturevich-aic/work/v5_day_continuations_20260905_r1`. SHA256 самого
manifest — `2221fce27f83e069325961bb62bafcd5c2cdeda90566a3bb2961a71954b8b3ed`;
он совпадает с `launch_provenance.json` обученного run.

Основной arm — `combined`: MaxViT-T + облегчённый UNet при 576×576, отдельный
forensic input, augmentation canvas 1024, soft masks, BCE/Dice/Lovasz,
classification/auxiliary/edge/negative-area losses и EMA.

В manifest также сохранены контрольные wavelet-arm и тесты, поскольку они были
частью неизменяемого проверенного bundle. Они не означают, что итоговый run был
ансамблем: `v5_combined_ep12_native_4x50k` обучался только с arm `combined`.

Проверка целостности:

```bash
sha256sum --check code_manifest.sha256
```

## Воспроизведение на исходном HSE workspace

Код фиксирует абсолютный workspace `/scratch/ws/aaturevich-aic` и намеренно
работает fail-closed. Нужны:

- `data_native` и маски в `data`;
- индекс `work/meta/train_full.csv`;
- donor `slop-detection/checkpoints/maxvit576-combined/base/last.pth`;
- donor SHA256 `f558395a4a45d65172df76a714d23eb592bf1a09b4674e9e1164936d00b94478`;
- donor epoch 12, combined architecture version 3;
- checkout этого bundle по пути
  `/scratch/ws/aaturevich-aic/work/v5_day_continuations_20260905_r1`.

Показать точную команду без запуска обучения:

```bash
python continuation_experiment.py combined --print-command
```

Запуск с preflight на одной V100:

```bash
sbatch --export=ALL,CONTINUATION_ARM=combined run_continuation_train.sbatch
```

Preflight проверяет SHA кода и donor, data provenance, отсутствие group leakage,
равенство выбранного EMA до первого шага, finite forward/backward, строгие FLOPs
и latency. Существующий run/output он не перезаписывает.

## Инференс

Веса намеренно не входят в Git. После получения `best.pth`:

```bash
python -m aic.predict \
  --data /path/to/test_stage1 \
  --test-csv /path/to/test_stage1/test.csv \
  --checkpoint /path/to/best.pth \
  --out submission \
  --path-prefix '' \
  --batch-size 16 \
  --num-workers 8 \
  --zip
```

Пороги берутся из checkpoint. Для зафиксированного run они также записаны в
`run_metadata/v5_combined_ep12_native_4x50k/best.json`.

## Веса и артефакты

Ветка не содержит checkpoint, validation arrays, датасеты, логи или submission
archives. `.gitignore` запрещает `*.pth`, `*.pt`, `*.ckpt`, `*.safetensors`,
`*.onnx`, `*.npz`, `*.npy` и каталоги с runtime-артефактами.
