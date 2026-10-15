# Ancestry-аудит старых stage1-весов: metadata и пределы вывода

15 октября 2026 года. Проверялись только локальные metadata и исторический
код разбиения. Старые веса, изображения, GT-файлы, test и credentials не
читались; модели не запускались. Цель — установить, могли ли training-сцены
всех предков `light2`/`generalist` пересекаться с нашим frozen final validation.

**Статус: ancestry этих конкретных весов не подтверждена.** Доступность общих
сцен в полном stage1-пуле ещё не доказывает обучение конкретного checkpoint
на них. Она также не позволяет объявить эти веса независимыми от final VAL.
Сильные старые веса нельзя импортировать в оцениваемую линию до подтверждения
actual TRAIN membership каждого обученного предка относительно нашего holdout.

## Подтверждённые локальные metadata

| Источник | Состав / SHA256 |
|---|---|
| `artifacts/final-data/index.csv` | 44 596 выбранных строк; `2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329` |
| `data/final_eda/all_rows.csv` | 124 974 edit-строки обоих этапов, включая все 103 699 stage1; `8c74d507a1926d9cac9c4a7a2db4a9d83971e81fac2d5636c53cf1ad62e6aedd` |
| `logs/maxvit576-combined/train_split.csv` | **16 синтетических smoke-строк**, SHA `fb9a9708c441ccd51af1d0bf4ce71246ad7f959d0939c6bf323241a45f8a5260` |
| `logs/maxvit576-combined/val_split.csv` | **4 синтетические smoke-строки**, SHA `395dd40d3bf881e8c3ad28398cb9a10eb5af3563e0f932e52b0c300da2a87804` |

Последние два CSV содержат имена вида `h00_scene_00_small.jpg` и не являются
реальными training manifests старых моделей. В `checkpoints/slava-moe-v6/`
и `checkpoints/slava-moe-v6-finetune/` найдены `config.json`, указывающие на
`/root/slop-detection/data/index/stage1/train.csv`; самого исторического CSV
локально нет. Их NPZ metadata не содержит путей или row IDs: проверены только
имена ZIP-members, значения старых validation-метрик не использовались.

Из `orgl_img_path` и `chng_img_path` полного `all_rows.csv` построен lookup
через **существующий** `scripts/prepare_final_data.py:canonical_id` в текущий
`group`: **81 915 уникальных aliases**, **0 неоднозначных aliases**.
Все **44 596** строк frozen index сопоставились с ожидаемой группой:
**0 unmapped, 0 group mismatches**. Старые group ID вида `row:N` напрямую
с текущими canonical group ID сравнивать нельзя.

Полный stage1-пул содержит **92 из 156** scene-групп stage2 VAL. На эти группы
приходятся **1 173 positive + 264 clean** строки нашего stage2 VAL и
**93 stage1 edit-строки / 93 уникальных пути GT** из полного metadata-пула.
Глобальное пересечение stage1/stage2 равно 1 152 группам, как в прежней EDA;
92 — его часть, попавшая именно в нынешний final VAL.
Это **pool membership**, а не установленная экспозиция старого TRAIN.
Lookup доказывает соответствие metadata ID; новых pixel-hash/визуальных
проверок этим аудитом не проводилось.

## Почему нельзя восстановить ancestry одним seed

В старом `aic/index.py` из `slava-moe-v6` группы связываются по GT/original/
base ID; затем `.unique()` сохраняет порядок первого появления групп и RNG
переставляет их. Поэтому критичны исходный CSV, его порядок, `is_neg`,
набор source-clean строк, точная версия split-функции и фактически исполненный
config. Текущие `group`/`split` в `all_rows.csv` относятся к **новому** общему
разбиению; они не восстанавливают старый TRAIN.

Есть разные исторические пути: двухчастный `split_index` с val-ratio0.06 и
отдельным official-negative default0.25; v6 использовал трёхчастный
`split_index_three_way` с val/holdout0.06/0.06 и official-negative
val/holdout0.20/0.20. Один seed42 без этих различий недостаточен.
`train_full.csv` обычно означает **полный enriched index**, который ещё
разбивается кодом, а не готовый train-only CSV.

Конкретный доступный git-anchor:
`tiom4eg-v5-combined:run_metadata/v5_combined_ep12_native_4x50k/launch_provenance.json`
указывает на `/scratch/ws/aaturevich-aic/work/meta/train_full.csv` с SHA256
`e057d31303aa672a9f7f06edebcfc1a3dff40f3ecd5f8d41ea248d841b7b86cc`.
Его двухчастный split: seed42, val0.06, official-negative default0.25;
это конкретный provenance anchor, **пока не доказанный предок light2/generalist**.

Попытка in-memory реконструкции старых шести колонок
`orgl_img_path,chng_img_path,gt_path,area_frac,is_neg,source`
из текущего полного stage1 metadata и `artifacts/stage1_all_mask_stats.csv`
дала 103 699 строк, 3 187 negatives, 42 530 originals, но SHA256
`b8e632b9923638fec6d5fcd62c0f60f1859f1c9247651b7e943b516c28b547c5`
**не совпал** с указанным `e057...` anchor. Поэтому реконструкция не принята
как наблюдавшийся исторический index. Причина различия байтов не установлена;
само несовпадение не доказывает ни leakage, ни различие изображений.

## Какие доказательства ещё нужны

Для **каждого** реально обученного ancestor нужны checkpoint identity и
исполненная init/resume-цепочка; затем сохранённый train-only manifest либо
точный enriched index с проверенным hash, порядком строк, `is_neg`, всеми
параметрами и версией split-кода. Последний fine-tune manifest не исключает
обучение более раннего предка на нынешних held-out сценах.

Peer-пути `/scratch/ws/aaturevich-aic/work_mv/meta/train_full.csv` и
`/scratch/ws/aaturevich-aic/work_mv/ckpt/{generalist,light2,...}.pth` известны,
но соответствующие manifests локально пока отсутствуют. SSH root-проверка
`hse-hpc` (`cluster.hpc.hse.ru:2222`) завершилась timeout; metadata с кластера
не получены. Ветка `origin/omp-stage2-transfer` доступна для чтения кода,
но сама по себе не подтверждает исполнение и полный состав предков весов.

После получения actual TRAIN: join его original/edit/image paths через тот же
canonical lookup → frozen final group; отдельно показать unmapped/ambiguous
строки и пересечение TRAIN-групп с final VAL, затронутые positive/clean строки.
Возможные exact path/mask aliases следует проверять дополнительно. До этого
нет оснований делать окончательный вывод о чистоте или утечке конкретных весов.
Текущий split и действующие эксперименты этим read-only аудитом не изменялись.
