# Решение v5 combined native

Этот документ относится только к run `v5_combined_ep12_native_4x50k` из ветки
`tiom4eg-v5-combined`. Это самостоятельный experiment bundle, а не продолжение
истории ветки `slava-fix1`.

## Идея

Модель решает две связанные задачи:

1. строит пиксельную маску изменения;
2. отдельной классификационной головой определяет, есть ли изменение на кадре.

Вторая голова нужна непосредственно для AIC Score: на чистых изображениях она
может полностью обнулить маску и тем самым уменьшить FPR, не заставляя
сегментатор подавлять каждый слабый пиксельный отклик.

Основная архитектура — `combined`:

- encoder `tu-maxvit_tiny_tf_512.in1k`;
- облегчённый UNet decoder с каналами `128, 64, 32, 16, 8`;
- RGB-вход и отдельный ненормализованный forensic-вход, оба `576×576`;
- фиксированные SRM-фильтры и обучаемая Bayar-свёртка для high-frequency
  признаков;
- fusion forensic-признаков в последнюю карту декодера;
- train-only deep supervision и edge head;
- EMA весов с decay `0.999`.

Decoder attention отключён. Классификатор работает по признакам encoder
(`classifier_mode=encoder`). Wavelet-код входит в immutable bundle как
контрольный arm, но не является частью обученного combined-run и не участвует в
его инференсе.

## Данные и разбиение

Обучение читает native RGB из `/scratch/ws/aaturevich-aic/data_native`, маски —
из `/scratch/ws/aaturevich-aic/data`, а индекс — из
`/scratch/ws/aaturevich-aic/work/meta/train_full.csv`. Автоматическая подготовка
данных отключена.

Split строится целыми связанными группами, чтобы варианты одной сцены не
попадали одновременно в train и validation. Зафиксировано:

- train: `136778` примеров;
- validation: `9451` примеров;
- official validation: `6953`, из них `6158` positive и `795` official negative;
- дополнительные source-negative в validation: `2498`.

Глобальный seed для split и аугментаций — `42`, отдельный seed sampler — `43`.
Balanced sampler получает `10%` negative; один epoch ограничен `50000`
сэмплами.

## Обучение

Run инициализирован выбранными EMA-весами donor checkpoint epoch 12. Из donor
создан fresh-init checkpoint: в `model` и `ema` записано одно и то же выбранное
EMA-состояние, а optimizer, scaler и scheduler начаты заново. SHA256 donor:
`f558395a4a45d65172df76a714d23eb592bf1a09b4674e9e1164936d00b94478`.

Основные параметры продолжения:

- 4 эпохи по 50 000 сэмплов;
- batch size `12`;
- AdamW, learning rate `1.5e-5`, weight decay `0.01`;
- constant schedule без warmup;
- augmentation canvas `1024`, preset `mild_freq`;
- soft masks и channels-last.

Loss согласован с двумя частями метрики: BCE + Dice + Lovasz на positive,
классификационный BCE, штраф за площадь маски на negative, auxiliary loss и
boundary loss. Точные веса находятся в
[`config.json`](run_metadata/v5_combined_ep12_native_4x50k/config.json).

## Результат

Лучший результат получен после четвёртой эпохи:

| Показатель | Значение |
|---|---:|
| AIC | `0.9521260799322314` |
| Dice positive | `0.9107135720935572` |
| FPR official negative | `0.0025157232704402514` |
| FPR source-negative | `0.009207365892714172` |
| Pixel threshold | `0.49` |
| Classification threshold | `0.80` |

Начальная native validation выбранного EMA до optimizer step дала AIC
`0.9484401497599121`; итоговый прирост составил `0.0036859301723193294`.

## Ограничения ресурсов

Preflight выполнен на `Tesla V100-SXM2-32GB`, job `4305126`:

- строгие FLOPs: `98.630919744 GFLOPs`;
- FP16 forward batch 1: `30.1678 ms`;
- peak memory для finite batch-12 step: `13986.09 MiB`.

Latency измеряет только forward на заранее загруженных GPU tensors. Это не
end-to-end замер на H100: decode, transfer, resize, sigmoid и PNG исключены.

## Воспроизведение и инференс

Точная команда формируется без запуска так:

```bash
python continuation_experiment.py combined --print-command
```

На исходном HSE workspace запускался Slurm launcher:

```bash
sbatch --export=ALL,CONTINUATION_ARM=combined run_continuation_train.sbatch
```

После получения `best.pth` submission создаётся командой:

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

Вероятность маски сначала растягивается до исходного размера изображения, затем
бинаризуется. При вероятности класса ниже `0.80` маска становится пустой. Пороги
по умолчанию читаются из checkpoint.

Веса, датасеты и runtime-артефакты в Git не входят. Проверка кода bundle:

```bash
sha256sum --check code_manifest.sha256
```
