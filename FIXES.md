## Общая цель изменений

Исходное решение обучало `MaxViT-T + UNet` для сегментации изменённых областей, но в пайплайне были расхождения между train, validation и test, неправильный preprocessing pretrained-энкодера и несколько недостающих компонентов для форензической сегментации.

После исправлений итоговый рецепт:

- `tu-maxvit_tiny_tf_512.in1k`;
- вход `512×512`;
- SCSE-UNet decoder;
- отдельная forensic-ветка SRM + Bayar;
- Focal + Dice + image classification + deep supervision + boundary loss;
- EMA;
- точная нативная валидация, повторяющая submission;
- строгая стоимость инференса: **91.439 GFLOPs**, лимит — 100;
- результат полного прогона: **validation AIC 0.9326**, Dice `0.8805`, FPR `0.0088`.

Если у друга тот же git-репозиторий, изменения находятся в последовательности коммитов:

```text
aa99e14 Improve structure, add smoke test
901b34d Fix mean/std and other
b456baf Fix bug with dimensions
```

Они уже есть в `origin/slava-fix1`.

## 1. Исправлен preprocessing MaxViT

Главная ошибка была в том, что код всегда использовал стандартную нормализацию PyTorch ImageNet:

```python
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)
```

Но конкретные веса:

```text
tu-maxvit_tiny_tf_512.in1k
```

обучались с preprocessing:

```python
mean = (0.5, 0.5, 0.5)
std = (0.5, 0.5, 0.5)
interpolation = bicubic
```

Сам факт обучения на ImageNet не означает, что все модели используют одинаковые mean/std. Нужно использовать конфигурацию именно конкретного pretrained checkpoint.

В `aic/data.py` добавлена функция:

```python
encoder_preprocessing(encoder)
```

Она:

- получает mean/std через `segmentation_models_pytorch`;
- для timm-энкодеров читает pretrained config через `timm.get_pretrained_cfg`;
- выбирает `cv2.INTER_CUBIC`, если веса ожидают bicubic resize;
- используется одинаково в train, validation, predict и model soup.

Dataset теперь возвращает ненормализованный RGB:

```python
x = img.astype(np.float32) / 255.0
```

Нормализация перенесена внутрь модели:

```python
normalized = (x - self.input_mean) / self.input_std
features = self.net.encoder(normalized)
```

Это важно, потому что forensic-ветка должна видеть настоящий RGB `[0, 1]`, а pretrained MaxViT — нормализованный вход.

## 2. Убрано расхождение train/test при подготовке данных

Старый `aic.prepare` делал следующее:

```text
train original → resize 576 → повторное JPEG-сохранение → resize 512
test original → resize 512
```

Для форензической задачи это плохо: повторное JPEG-сжатие и дополнительный resize создают искусственные признаки только в train.

Теперь `aic/prepare.py` вообще не создаёт копию изображений. Он:

- читает официальный `stage1/train.csv`;
- проверяет пути;
- вычисляет площадь нативных GT-масок;
- записывает расширенный индекс в `data_index/stage1/train.csv`;
- сохраняет `preprocess.json`;
- оставляет исходные изображения единственным источником пикселей.

И train, и test теперь проходят ровно один model-specific resize непосредственно в Dataset:

```text
native image → bicubic resize 512 → model
```

`train.csv` является каноническим файлом; отдельный `train_full.csv` не требуется.

## 3. Выровнен JPEG-профиль дополнительных негативов

Оригинальные изображения из `src/` используются как дополнительные negative. У них был другой JPEG-профиль, поэтому модель могла определять класс по качеству сжатия.

Для `src_neg` оставлено контролируемое перекодирование в JPEG quality 100, причём явно отключён chroma subsampling:

```python
Image.fromarray(img).save(
    buffer,
    "JPEG",
    quality=100,
    subsampling=0,
)
```

Случайная JPEG-компрессия в аугментациях дополнительно мешает модели использовать качество JPEG как shortcut.

## 4. Переделана forensic-ветка

Раньше RGB, SRM и Bayar смешивались обратно в три канала до pretrained-энкодера. Это могло портить распределение входа MaxViT.

Новая схема в `aic/model.py`:

1. Энкодер получает обычный RGB с правильной нормализацией.
2. Параллельная forensic-ветка получает сырой RGB `[0, 1]`.
3. Вычисляются:
   - 9 SRM residual maps: три SRM-фильтра отдельно для каждого RGB-канала;
   - 3 обучаемых Bayar residual maps.
4. Полученные 12 каналов уменьшаются до сетки `H/4`.
5. Проходят через:

```text
Conv 3×3: 12 → 16
BatchNorm
SiLU
```

6. Затем интерполируются до размера последнего decoder feature map и добавляются в decoder через `1×1 Conv`.

Fusion-слой инициализирован нулями:

```python
nn.init.zeros_(self.forensic_fusion.weight)
nn.init.zeros_(self.forensic_fusion.bias)
```

Поэтому в начале обучения модель эквивалентна обычному pretrained MaxViT+UNet, а forensic-сигнал подключается постепенно.

Bayar-фильтр также больше не инициализируется случайными почти нулевыми числами. Нецентральные веса стартуют равномерно, затем на каждом forward принудительно выполняются ограничения:

```text
центральный коэффициент = -1
сумма остальных коэффициентов = 1
```

## 5. Добавлен SCSE attention в decoder

UNet создаётся с:

```python
decoder_attention_type="scse"
```

SCSE позволяет decoder отдельно усиливать полезные пространственные области и каналы.

Добавлены CLI-флаги для ablation:

```bash
--no-decoder-attention
--no-forensic-stem
--no-deep-supervision
```

## 6. Добавлена deep supervision и отдельное обучение границ

Во время обучения UNet теперь возвращает промежуточные feature maps decoder.

К четырём промежуточным уровням подключены auxiliary mask heads:

```python
nn.Conv2d(channels, 1, kernel_size=1)
```

Их внутренние веса:

```python
(0.15, 0.35, 0.55, 1.0)
```

Общий коэффициент auxiliary loss:

```text
aux_weight = 0.25
```

Также к финальному decoder feature map добавлена edge head:

```python
Conv2d(..., kernel_size=3, padding=1)
```

Целевая граница строится морфологическим градиентом:

```text
edge = dilate(mask) - erode(mask)
```

Для неё используется Focal Loss с:

```text
alpha = 0.9
gamma = 2
edge_weight = 0.2
```

Auxiliary и edge heads работают только в `model.train()`. В `eval()` модель возвращает только:

```python
mask_logits, cls_logits
```

Поэтому они не увеличивают конкурсные inference FLOPs.

## 7. Изменена функция потерь

Основной pixel loss переключён с обычного BCE на Focal Loss:

```text
alpha = 0.75
gamma = 2
```

Он сильнее фокусируется на редких положительных и сложных граничных пикселях.

Итоговый training loss:

```text
1.0 × pixel focal
+ 1.0 × soft Dice
+ 0.5 × image classification BCE
+ 0.25 × auxiliary multi-scale loss
+ 0.2 × edge focal loss
```

Focal включается через:

```bash
--focal
```

## 8. Улучшена классификационная голова

Метрика сильно штрафует ложные маски на чистых изображениях, поэтому одной сегментационной головы недостаточно.

Классификационная голова теперь использует два источника:

- стандартный global encoder classification logit;
- среднее значение top-1% наиболее уверенных mask logits.

Они объединяются через:

```python
nn.Linear(2, 1)
```

Слой инициализирован как:

```text
weights = [1, 0]
bias = 0
```

То есть обучение начинается со старого поведения, а зависимость от segmentation evidence появляется постепенно.

На инференсе маска полностью обнуляется, если:

```text
cls_probability < cls_threshold
```

или её площадь меньше `min_area`.

## 9. Validation теперь буквально повторяет submission

Раньше Dice и пороги считались на маске `512×512`, но на test выполнялось:

```text
prediction 512 → resize probability to native → threshold
```

Эти операции неэквивалентны.

Теперь validation делает тот же путь, что prediction:

```text
mask logits 512
→ sigmoid
→ bilinear resize probability в исходный размер изображения
→ threshold
→ Dice/FPR
```

GT загружается в нативном разрешении.

Чтобы не создавать огромный тензор вида:

```text
[number_of_thresholds, batch, height, width]
```

вероятности квантуются с точностью `1e-4`, после чего используются гистограммы `np.bincount` и cumulative sums.

Сетка порогов стала значительно точнее:

```text
pixel threshold: 0.05…0.95, шаг 0.01
cls threshold:   0.00…0.80, шаг 0.01
min_area:        0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01
```

FPR для выбора checkpoint считается по настоящим `stage1_neg`, а не только по искусственно добавленным `src_neg`. В логах при этом выводятся оба значения отдельно.

## 10. Исправлено падение на несовпадающих размерах GT и изображения

После запуска на полном датасете обнаружилось, что у части официальных пар размер GT PNG отличается от размера соответствующего изображения.

Ошибка выглядела так:

```text
IndexError: boolean index did not match indexed array
dimension is 796, boolean dimension is 720
```

Исправление в `ManipulationDataset.load_native_mask`:

```python
mask = self._load_mask(idx, shape)
if mask.shape != shape:
    h, w = shape
    mask = cv2.resize(
        mask,
        (w, h),
        interpolation=cv2.INTER_NEAREST,
    )
return mask.astype(bool)
```

Это повторяет уже существовавшее выравнивание в обычном `__getitem__`.

## 11. Версионирование checkpoint

Новая архитектура несовместима со старыми checkpoint из-за:

- другой нормализации;
- нового расположения forensic fusion;
- SCSE;
- дополнительных параметров;
- новой классификационной fusion-головы.

Поэтому checkpoint теперь содержит:

```python
"architecture_version": 2
```

`train`, `predict` и `soup` отказываются загружать старые checkpoint без версии 2, вместо неочевидной ошибки `state_dict`.

Checkpoint содержит:

- raw model;
- EMA model;
- optimizer;
- scheduler;
- scaler;
- историю;
- аргументы запуска;
- лучшие пороги.

`best.pth` — лучший по validation AIC, `last.pth` — последняя эпоха.

## 12. Добавлен model soup без увеличения inference FLOPs

Создан `aic/soup.py`.

Он умеет:

- uniform averaging совместимых checkpoint;
- greedy soup: добавлять очередной checkpoint только если усреднение улучшает exact validation AIC;
- усреднять EMA-веса в `float64`;
- копировать non-floating buffers без усреднения;
- проверять архитектурную совместимость;
- сохранять одну итоговую модель.

Это не ансамбль: на inference остаётся один forward и те же GFLOPs.

## 13. Воспроизводимый запуск и очистка структуры проекта

Основной пайплайн больше не зависит от папки `cluster/`, SLURM или конкретных абсолютных путей.

Созданы переносимые точки входа:

```text
scripts/download_data.sh
scripts/train_best.sh
scripts/smoke_test.py
```

Аппаратно-зависимые requirements вынесены в:

```text
environments/requirements-v100.txt
```

Обычные зависимости закреплены версиями в `requirements.txt`.

Удалены неиспользуемые и невоспроизводимые части:

```text
aic/pseudo.py
aic/secrets.py
старый корневой train_best.sh
```

`.gitignore` исправлен так, чтобы действительно игнорировать:

```text
.idea/
.venv/
.venv-smoke/
data_raw/
data_576/
artifacts/
```

При этом `.idea` не нужно удалять: она остаётся локально, просто не попадает в git.

## 14. Текущий полный training recipe

`scripts/train_best.sh` запускает:

### Base

```text
12 эпох
50 000 sampled images/эпоха
batch size 12
LR 2e-4
Focal+Dice
EMA 0.999
channels_last
```

### Final

```text
инициализация из base/best.pth
19 эпох
50 000 sampled images/эпоха
batch size 12
LR 1e-4
новый cosine schedule
```

После этого prediction использует EMA из:

```text
artifacts/runs/maxvit_v2_final/best.pth
```

## 15. Проверки

Были выполнены два независимых end-to-end smoke-запуска:

```text
prepare
→ train
→ native validation
→ checkpoint
→ predict
→ PNG masks
→ submission ZIP
```

Оба дали:

- одинаковые метрики;
- побитово одинаковые tensors checkpoint;
- побитово одинаковые PNG prediction;
- корректные исходные размеры масок;
- только значения `0` и `255`.

Также проверены:

- `compileall`;
- CLI help всех команд;
- shell syntax;
- `pip check`;
- JSON notebook;
- `git diff --check`;
- greedy soup на нескольких checkpoint;
- строгие FLOPs.

Итоговая inference-модель занимает:

```text
91.439443 strict GFLOPs
```

Auxiliary и edge heads в это число не входят, поскольку отключаются в eval.

## Результат полного запуска на A100

На validation из 9451 изображения после 12+19 эпох:

```text
AIC:       0.9326
Dice:      0.8805
FPR:       0.0088
mask thr:  0.57
cls thr:   0.77
min area:  0.0
```

Submission:

```text
2160 изображений
211 полностью пустых масок — 9.8%
ZIP около 3.2 МБ
```

То есть другому агенту важно воспроизвести не только замену mean/std, а всю согласованную цепочку: model-specific preprocessing → raw forensic branch → exact native validation → новые training losses → architecture v2 checkpoints. Иначе отдельные изменения могут либо не дать эффекта, либо снова создать несовпадение train/test.
> **Исторический changelog.** Документ описывает старую конфигурацию
> `architecture_version=2` (512×512, SCSE/Focal и прежний FLOPs count), а не
> текущую объединённую модель. Актуальная архитектура и точные 98.9295 strict
> GFLOPs описаны в [`SOLUTION.md`](SOLUTION.md), запуск — в
> [`README.md`](README.md).
