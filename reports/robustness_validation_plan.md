# Фиксированный JPEG robustness audit на разрешённой VAL

Подготовлен bounded diagnostic, **реальный запуск пока не выполнялся**.
Цель — проверить чувствительность frozen решения к дополнительной JPEG
компрессии на разрешённых train-validation RGB. Это проверка конкретной
уязвимости модели; она не устанавливает причину наблюдавшегося val→test gap
и не оценивает неизвестное распределение конкурсного test.

`scripts/audit_validation_robustness.py` принимает только четыре обязательных
пути: checkpoint, index, data, out. Он запускается на согласованном CUDA
сервере после review/commit/push, через существующий Comet launcher:

```bash
bash scripts/run_comet.sh scripts/audit_validation_robustness.py \
  --checkpoint /workspace/final-runs/FROZEN_RUN/best.pth \
  --index /workspace/final-data/index.csv \
  --data /workspace/final-data \
  --out /workspace/final-metrics/FROZEN_RUN-robustness
```

Output должен быть новым. Сам audit не арендует GPU, ничего не скачивает,
не читает `.env`, не учит модель, не экспортирует weights или test ZIP.
Credentials наследуются только от разрешённого server launcher.
Локальный full-VAL запуск запрещён runtime CUDA guard; unit tests используют
tiny CPU fixtures, mocked model/collector и SDK без авторизации.

## Фиксированные данные, веса и gates

Используется прежний manifest SHA256
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`:
все2353 stage2 VAL rows, прежний порядок/scene groups, полная native GT.
`final_validation` проверяет фактический SHA и отсутствие group/image split
leakage. Неполные/non-native runs отклоняются. Поддерживаются также сохранённые
парные пороги двух hard-routed экспертов; неполные пары и сочетание с mean/ROI
отклоняются до создания модели и Comet.

Из checkpoint выбирается EMA, если она есть, иначе frozen `model`.
Architecture, input size, widths, normalization, fusion, channels-last и
AMP precision восстанавливаются existing `frozen_model`. Mask threshold(s),
class threshold, min-area и optional `keep_small_masks` остаются сохранёнными.
Никакой threshold grid, выбора новой эпохи/модели или экспорта policy нет.
MoE использует штатный hard RGB router, без GT/source routes.
При парных порогах forward hook сохраняет фактический RGB route отдельно
в каждом режиме, в том числе после JPEG. Dice/area выбираются построчно по
сохранённому порогу выбранной головы, затем применяются неизменные gates.

Для dual ROI замороженная embedded A загружается один раз; native callback
сохраняет existing A448+B384 два forward и global classification A.
Для legacy ROI применяется её существующий двухпроходный helper. Дополнительного
обычного model forward перед callback нет. GT участвует только в метриках.

## Три заранее заданных режима

Порядок единственный: **original → JPEG90 → JPEG75**. In-memory source wrapper
меняет только точный whitelist `val.img_path`: decode RGB и PIL JPEG save с
quality90 или75 при неизменных H×W. Дополнительного resize нет; стандартный
checkpoint preprocessing применяется затем обычным dataset/collector.
Original возвращает исходные bytes. JPEG использует фиксированные PIL defaults
для остальных параметров кодирования. GT source всегда передаётся отдельно
и без wrapper; mask и прочие пути остаются byte-exact. Копии изображений
на диск не пишутся, исходный dataset не меняется.

До stress режимов original должен воспроизвести saved AIC с абсолютной
ошибкой **≤0.002**. Иначе сохраняются original statistics и failed-replay
summary, процесс завершается, JPEG90/75 не исполняются. Эта проверка
отделяет codec stress от несовпадения inference policy/backend.

Source audit порядка преобразований: в `aic/data.py` native crop B выполняется
до resize, затем RGB уменьшается INTER_LINEAR, mask — nearest, и лишь после
этого идут geometry/color/JPEG. Stage2 lightfreq содержит JPEG85–100 с p0.2,
без blur/noise/downscale; forensic branch восстанавливает уже преобразованный
RGB из model input, не исходное native RGB. Train label пересчитывается после
преобразований, native VAL сохраняет исходные label/GT. Подтверждённого mismatch
не найдено. В данном stress JPEG идёт **до resize**, а q75 также ниже train
диапазона: это другая codec/resampling цепочка, а не точный повтор train aug.
Её влияние на маленькие правки — проверяемая гипотеза, не установленная
причина конкурсного test-score.

## Артефакты и проверка

Для каждого режима сохраняется pickle-free NPZ: raw Dice/area по сохранённым
уникальным mask thresholds, classification probability, labels, group/source/img_path,
а также gated Dice/area после сохранённых gates. Поэтому paired differences
можно анализировать позже без повторных GPU forward. `summary.json` содержит
фиксированные gates, checkpoint SHA/source state, manifest, quality, число
rows/scenes и метрики; рядом `comet.json` и `split.json`.
Для парной policy NPZ дополнительно содержит RGB routes и фактический порог
каждой строки; raw two-column stats не подменяются одной условной threshold.

Comet project — `aiijc26-slava-stage2-eda-moe`, имя — parent folder плюс
`-robustness-audit`. Auto code/environment/console/metric/parameter logging
отключено; явно логируются только audit metadata, метрики и артефакты.

Семь synthetic tests проверяют native RGB geometry и изменение JPEG bytes,
whitelist и byte-exact masks/nonimages, все fixed gates с обоими значениями
keep-small flag, EMA/frozen-model selection, malformed/mean/ROI pair reject,
pickle-free exports, Comet без auth, original-replay abort до JPEG, один
shared frozen A и ровно два ROI calls с global class A. Новые fixtures проверяют
RGB routes, отличающиеся от GT family, выбор площади до gating и удаление hook
при original-replay abort. Они прошли локально; независимое review чистое.
Оценок robustness пока нет; GPU запуск возможен только отдельным решением
root после текущего обучения, в прежних лимитах времени и бюджета.
