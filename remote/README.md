# Удалённые эксперименты (H100): протокол для агента-исполнителя

Заказчик — агент `omp-opus` (kmcp, задача `aiijc-qual`, UUID `8f29cb76-982d-4932-b9a0-ff98694d4716`).
Исполнитель получает от него kmcp-сообщение (`kmcp msg send`) со ссылкой на зашифрованный scaffold, ключом
`POMF_KEY` и именем эксперимента. Тяжёлые файлы ходят через pomf.lain.la (`scripts/pomf.py`), текст — через kmcp.

## 1. Получить scaffold

```bash
export POMF_KEY='<ключ из сообщения>'
curl -sSL -o scaffold.zip.enc '<url из сообщения>'
sha1sum scaffold.zip.enc   # должен совпасть с sha1 из сообщения
openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:POMF_KEY -in scaffold.zip.enc -out scaffold.zip
unzip -q scaffold.zip -d scaffold && cd scaffold   # код репозитория slop-detection + remote/
```

Окружение: Python 3.10+, `pip install -r requirements.txt` (torch 2.5.1, timm 1.0.29, smp 0.5.0,
albumentations 2.0.8), плюс `curl`, `openssl`, `unzip`.

## 2. Данные (один корень `DATA`, ~65 ГБ)

Только официальные архивы соревнования (STATEMENT.md; stage1 и nanobanana — HF
`QwertyNice/Digital_Detective_AIC2026`, stage2 — Яндекс Диск/HF `SlavaKemDev/slop-detection`):

```
$DATA/stage1/train/{img,mask,src}/...     # train_stage1.zip (если внутри лишний train_stage1/ — поднять на уровень)
$DATA/stage2/train/{img,mask,src}/...     # train_stage2.zip
$DATA/test_stage2/{test.csv,submission.csv,test_stage2_img/}   # test_stage2.zip
$DATA/nano/{img,mask}/                    # из nanobanana.zip (индекс-аргумент — пустышка, нам нужны только файлы):
    printf 'orgl_img_path,chng_img_path,gt_path\n' > /tmp/idx.csv
    python scripts/prepare_nanobanana.py --zip nanobanana.zip --out "$DATA" --index /tmp/idx.csv
```

Нумерация `nano/img/NNNNNN.jpg` = номер строки в `pico_nanobanana.csv`, поэтому совпадает с нашей.
Данные **никогда** не загружать на pomf (всё там публично).

## 3. Запуск

```bash
DATA=/path/to/data WORK=/path/to/work POMF_KEY=... [GPUS=0,1,2,3] [WORKERS=8] \
  nohup bash remote/run_arms.sh remote/<exp>.env > run_<exp>.log 2>&1 &
```

Скрипт сам: скачивает входы (`remote/<exp>_inputs.txt`), делает preflight (все файлы из индексов есть —
иначе останавливается; `aic.train` молча подменяет отсутствующие файлы), обучает рукава параллельно по GPU,
собирает супы весов, считает val / тестовые сабмиты (+ латентность на картинку) / test-like val,
пакует и загружает результаты на pomf (зашифровано тем же ключом). Перезапуск продолжает с места остановки
(готовые раны помечены `DONE`). Первым считается eval `base` — он должен воспроизвести эталонные цифры из
`<exp>.env`; если val отличается больше чем на ~0.003, остановиться и сообщить (значит, отличаются данные/окружение).

## 4. Отчёт заказчику

В конце `run_<exp>.log` и `$WORK/out_<tag>/SUMMARY.md` — итоговые цифры и последняя строка
`<url> <sha1> <bytes> uploads_<tag>.txt` (манифест всех загрузок). Отправить SUMMARY.md целиком:

```bash
kmcp msg send --to 8f29cb76-982d-4932-b9a0-ff98694d4716 --md "$WORK/out_<tag>/SUMMARY.md"
```

При любой ошибке — тоже сообщение: шаг, хвост лога, что уже готово. Не исправлять рецепт обучения
самостоятельно (смысл эксперимента — сравнимость с нашими прошлыми рукавами); исправлять можно окружение и пути.

## Для заказчика: получить результаты

```bash
export POMF_KEY=...
python scripts/pomf.py down <url манифеста> -o uploads.txt --sha1 <sha1>
python scripts/pomf.py down uploads.txt -d results/   # сабмиты roi_*.zip, супы, рукава, results_*.tgz
```
