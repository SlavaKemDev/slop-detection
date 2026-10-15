# Fixed MaxViT576 control/v5-core weight soup

15 октября 2026 в19:26:37 UTC завершён один posthoc эксперимент:
**равное усреднение полных EMA state двух завершённых six-epoch single-head
children**, control и v5-core. Native VAL AIC **0.8755638412394613**,
positive Dice0.7873037285864959, FPR6/432, gates0.55/0.99/0.
Это ниже текущего calibrated MoE0.8782086519548886; выигрыша нет.
Коэффициент 0.5 фиксирован заранее;
alpha-grid, дообучения и новых экспертов нет.

[Comet](https://www.comet.com/chertan/aiijc26-slava-stage2-eda-moe/92a1c25be27047bb8e7b99fd6f273f42).
Один итоговый ZIP **2834115 bytes**, SHA256
`95b5ec9d74d01c7b352e4ce988eeee919eaca06154b37d5e6333f94b7d563488`,
сохранён вместе с JSON/NPZ в
`artifacts/experiments/maxvit-576-control-v5-core-soup05/`.
Source/local SHA, все1890 native PNG, бинарность, CSV coverage/order и размеры
проверены collector; proof `maxvit_collection_verification.json`.
Веса проигравшего soup на Mac не скачивались.

Оба children должны происходить от одного base EMA **epoch12** с SHA256
`eec0137d859d7ffc301a9fc9c2d079e7811b882df07c4ec59a2ecbaec72db9e3`.
Их adjacent `history.json` обязаны содержать все эпохи1..6; выбранные checkpoint
должны соответствовать фактическому лучшему AIC в полной истории.
Оба источника soup — EMA. Допускается только пара `v5_core_loss=False/True`
с неизменными остальными параметрами фиксированного рецепта:

- MaxViT-T `tu-maxvit_tiny_tf_512.in1k`, UNet576, widths `(64,32,16,8,8)`,
  encoder normalization и forensic fusion, single head, positive-only Dice;
- 6×16000, batch8/workers6, seed42, LR3e-5 всех параметров,
  encoder LR scale1, EMA0.99, channels-last и BF16;
- stage2 fraction0.75, clean fraction0.3, base stage1 / lightfreq stage2,
  одинаковый native/prepared input, без preprocessed-перекодировки;
- исходные BCE/Dice/cls coefficients1/1/0.5, FocalFalse,
  weight decay0.01 и warmup ratio0.05.

Manifest фиксирован:
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
Реальный index проверяется существующим `final_validation`; используются все
2353 native stage2 VAL rows того же fold. MoE, ROI, posthoc parents,
keep-small parent policies, незавершённые runs, другой ancestor или геометрия
отклоняются до создания модели/Comet. Parents не изменяются.

`scripts/evaluate_single_soup.py --checkpoint-a CONTROL/best.pth
--checkpoint-b V5/best.pth --index INDEX --data DATA --out FRESH_OUTPUT
--keep-small-masks` запускается только на согласованном сервере через
`scripts/run_comet.sh`, после commit/push и разрешения root на очередь.
Скрипт не читает `.env`, не скачивает данные/веса и не обращается к test.
Существующий output сохраняется: повторный запуск в ту же папку запрещён.

Усредняются все floating parameters и buffers, включая BN statistics;
integer/bool buffers сохраняются от A. Keys/shapes/dtypes/layouts и finite
values проверяются до averaging, результат проверяется повторно.
Это weight soup в общей basin, а не среднее output двух сетей:
нелинейность модели не гарантирует улучшения или снижения variance.

Модель восстанавливается штатным `frozen_model` с теми же normalization,
fusion, widths, geometry, BF16/channels-last, что и `aic.predict`.
Проводится один проход RGB-only inference с native probability resize,
затем фиксированная сетка **23 mask thresholds**:
0.05..0.95 с шагом0.05 плюс 0.975/0.99/0.995/0.999,
существующие13 class thresholds и min-area0. Для этой MaxViT-пары обязателен
`--keep-small-masks`: class gate сохраняет candidate masks строго меньше1%
площади; boundary и min-area gate общие с inference. Выбор порогов повторно
использует прежний holdout и сохраняет риск selection optimism.

Comet project `aiijc26-slava-stage2-eda-moe`, run
`maxvit-576-control-v5-core-soup05`: parent hashes/epochs/source EMA,
ancestor initialization, fixed manifest, alpha, architecture, выбранные
metrics/gates и JSON/NPZ assets. Автоматические env/code/console/git logs
выключены. `validation_stats.npz` pickle-free: thresholds/dice/area/label/
cls_prob плюс aligned group/img_path/source/kind/GT-area для paired bootstrap.

Экспорт `best.pth` содержит полный soup в `model`, `ema=None`, saved
`keep_small_masks=True`, реальные выбранные gates и posthoc provenance.
Epoch — только parent-A anchor, обучение soup не имитируется;
optimizer/last checkpoint отсутствуют. Сохраняются best/summary/comet/split
JSON. После завершённой оценки root может создать **один best ZIP** штатным
submission helper, без test-подбора параметров.

Одна inference-модель сохраняет архитектурную стоимость
**93.005325888 GFLOPs**; усреднение происходит до deployment и не добавляет
второй forward. Это model-only FLOPs существующего CPU profile,
**50 мс на H100 не измерены**. Старый B4 default сохраняет сетку19 и legacy
class gate; новое расширение не меняет его averaging или scalar policy.
