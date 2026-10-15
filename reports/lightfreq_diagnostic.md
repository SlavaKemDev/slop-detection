# Lightfreq: CPU-аудит состояния после epoch2

15 октября 2026, Vast `56007062`. В сохранённом lightfreq checkpoint **не
найдена катастрофа Bayar, BatchNorm или Adam**, которая объясняла бы раннюю
просадку. Это отрицательный результат ограниченного аудита, не доказательство
стабильности всех предыдущих шагов и не причинный вывод о frequency augmentation.
По решению родительского агента run продолжается до исходных 10 эпох.

Прочитаны только разрешённые training `last.pth`, `config.json` и `history.json`
для `b4-768-single` и `b4-768-single-lightfreq` через SSH. `torch.load` использовал
`map_location="cpu"`, максимум два CPU-потока; GPU, модельный forward, датасеты,
test, `.env` и содержимое окружения процессов не читались/не использовались.
Серверные файлы и обучение не менялись, checkpoint на Mac не скачивались.
Числовой JSON stdout сохранён локально в ignored
`artifacts/final-metrics/lightfreq-diagnostic-epoch2.json` (15 928 bytes), SHA256
`1a222074ea9c0d7fd52abc87d1f3471adc80a46cb1dd1d8c65a7ef6c354f2b7a`.

## Наблюдение по обучению

| Run / epoch | Total train loss | Pixel loss | Class loss | Stage2 validation AIC | Dice positive | FPR clean |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 1 | 1.5582009041309357 | 0.3377994180967410 | 0.6850192603071531 | 0.4567944408392507 | 0.3540599858193031 | 0.35648148148148145 |
| Baseline 2 | 1.2598615558942160 | 0.1868427307779590 | 0.5965269749363263 | 0.6043562804487000 | 0.5082097947038571 | 0.25462962962962965 |
| Lightfreq 1 | 2.2002802720864616 | 0.8637291839520137 | 0.8441104496916135 | 0.1081244331912465 | 0.06971866811631375 | 0.7592592592592593 |
| Lightfreq 2 | 2.1752666157881420 | 0.8405826323827108 | 0.8389371968507767 | 0.10892853672321985 | 0.06774764085403426 | 0.7222222222222222 |

Слабое обучение отражено и в train loss, и в прежней train-validation.
Это не только сдвиг выбранного порога: pixel/class losses у lightfreq также
существенно выше. Для изменения модели или выбора порогов test не использован.

## Какие состояния действительно сравнены

Baseline `last.pth` — **epoch10**, mtime `2026-10-14 22:40:32 UTC`,
319 026 374 bytes, SHA256
`4f74ed114b7fa9c778f257ab297c3e63d0ffef43264bd2ef3eda0ad99ec8bac3`.
Lightfreq `last.pth` — **epoch2**, mtime `2026-10-15 09:37:41 UTC`,
319 021 830 bytes, SHA256
`bbc3f4849f6e717fced64fae1cf240140d0a95898647b8a03acd56867a6510bc`.
Размер/mtime проверены до и после загрузки; повторная попытка не понадобилась.

Оба checkpoint имеют BF16 и один manifest SHA256
`2cda35ff539da10f9ef57c195f7ed0e5d2679105117c504d65904634d82ff329`.
**Это не парное сравнение состояний после двух эпох**: ранние baseline weights
не сохранены в доступном `last.pth`. Различия BN/весов ниже нельзя автоматически
считать эффектом lightfreq.

В каждом raw и EMA проверены все 666 floating state tensors: NaN/Inf нет.
В каждом Adam проверены 1 350 floating tensors: NaN/Inf нет,
минимум `exp_avg_sq` равен 0, отрицательных элементов — 0. Градиенты в checkpoint
не хранятся; число `grad=None`, их нормы на прошлых шагах и прошлые всплески
восстановить из этих файлов нельзя.

## Bayar и BatchNorm

Суммы Bayar считаются после обнуления центрального веса отдельно для каждой
пары input/output channels. Constrained peak — максимум абсолютного off-center
веса после деления на ту же сумму `+1e-8`, как в текущем forward.

| State | Bayar sum min | Bayar sum max | Min absolute sum | Constrained off-center peak |
|---|---:|---:|---:|---:|
| Baseline10 raw | −0.2789991796016693 | 0.3709024488925934 | 0.13179412484169006 | 0.3141329288482666 |
| Baseline10 EMA | −0.27873602509498596 | 0.3709428310394287 | 0.13171198964118958 | 0.3139800429344177 |
| Lightfreq2 raw | −0.17396003007888794 | 0.14702166616916656 | 0.11061517894268036 | 0.15715746581554413 |
| Lightfreq2 EMA | −0.16673873364925385 | 0.14488933980464935 | 0.10039865225553513 | 0.16926239430904388 |

Near-zero denominator в этих сохранённых состояниях не обнаружен.
Максимумы learned stem mix на RGB/SRM/Bayar у lightfreq raw:
`1.0093966722488403 / 0.01430410798639059 / 0.01854671537876129`;
EMA: `1.0081762075424194 / 0.014025650918483734 / 0.01822303794324398`.
Масштаб Bayar-ветки в checkpoint не выглядит взорванным.

| State | Min BN running variance | Max BN running variance | Max absolute BN running mean |
|---|---:|---:|---:|
| Baseline10 raw | 0.000013106070582580287 | 8102.42041015625 | 35.218082427978516 |
| Baseline10 EMA | 0.00001309189337916905 | 8066.1943359375 | 35.21982955932617 |
| Lightfreq2 raw | 0.00000000005610920755794169 | 345.3773193359375 | 35.81889724731445 |
| Lightfreq2 EMA | 0.000000000056478221405198425 | 352.2417907714844 | 35.8174934387207 |

Отрицательных BN variances нет. У lightfreq максимум variance находится в
`net.encoder.blocks.1.1.bn1.running_var`, минимум —
`net.encoder.blocks.2.3.bn2.running_var`. Минимум около `5.6e-11` очень мал:
это может соответствовать почти постоянному отдельному каналу, но одна такая
статистика не доказывает поломку BN. У baseline максимум расположен в
`net.decoder.blocks.0.conv1.1.running_var`, минимум —
`net.encoder.blocks.3.2.bn2.running_var`. Глобальный пик variance у lightfreq
ниже позднего baseline; катастрофического роста из этих снимков не видно.

## Конфигурация, RNG и границы вывода

В `config.json` единственное содержательное различие настройки рецепта —
`stage2_aug_preset="lightfreq"`. Остальные различия: имена/output и появившиеся
поля с прежними эквивалентными defaults (`decoder_channels` full tuple,
normalization/fusion/positive-only-Dice/init-from-EMA=False,
official-neg fraction=None). Архитектура B4@768, initialization ImageNet,
seed42, sampler, 10×12 000 draws, batch8, LR2e-4 и EMA0.99 совпадают.

Lightfreq сохраняет geometry/color, меняет только stage2 frequency transforms
на JPEG85–100 p0.2. RGB/GT resize и совместное преобразование маски сохраняются;
выбирается ровно один Compose, и он определяется stage для edits и clean.
Label пересчитывается только после augmentation для train; validation label
сохраняется. Double augmentation или отсоединение GT по этому пути не найдены.

Независимый bounded local RNG-аудит `model_review` сравнил глобальные
Torch/Python/NumPy RNG snapshots после seed42 → base Compose → optional
lightfreq → val Compose: состояния одинаковы с optional Compose и без него.
Локальный Albumentations2.0.8 использует собственные `np.random.default_rng(seed)` и
`random.Random(seed)`; worker отдельно задаёт seed обеим Compose, sampler и
DataLoader имеют собственные Torch generators. Эта дополнительная конструкция
не подтверждает гипотезу о сдвиге global Torch RNG перед инициализацией модели.
Начальные веса обоих реальных запусков не сохранены/не сравнены; побитно
тождественная полная траектория не установлена. В base один augmentation
stream обслуживает обе stage, а в lightfreq две stream обслуживают их отдельно,
поэтому конкретные augmented draws не являются парными даже при seed42.

Между запусками также появился finite-norm fallback в gradient clipping.
Обычный путь совпадает со старым; fallback применяется лишь при переполнении
общей FP32 нормы при конечных отдельных gradients, пересчитывает норму в FP64
и масштабирует gradients к прежнему max norm. Он не пропускает настоящие
NaN/Inf. Частота его срабатывания не сохранена, поэтому по checkpoint нельзя
установить, влиял ли он на эту траекторию или подавляли ли большие конечные
gradients полезные update. Конечные Adam/weights это не исключают.

Один seed, разные траектории и поздний baseline snapshot не позволяют объявить
аугментации причиной просадки или новый Bayar/fusion доказанным лечением.
Этот аудит не запускает новый эксперимент и не меняет обучение.
