"""Build the stage2 solution bundle (solution.ipynb + README.md + submission.zip + manifests) for soup_r480x.

python scripts/build_report_notebook.py --bundle ../final_notebook_bundle_stage2 --submission <submitted zip>
The notebook embeds the exact code snapshot (aic/ + scripts/) and the report data (gzip+base64 JSON); binaries
(weights, training donors and inputs) are referenced by SHA256 on a pinned HF commit (evidence/hf_*.txt/.sha256).
Executing it (report mode) is a separate step: jupyter nbconvert --execute.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import nbformat

REPO = Path(__file__).resolve().parents[1]
SOURCES = [
    "aic/__init__.py", "aic/bootstrap.py", "aic/data.py", "aic/engine.py", "aic/index.py", "aic/losses.py",
    "aic/model.py", "aic/moe.py", "aic/paths.py", "aic/predict_roi.py", "aic/prepare.py", "aic/roi.py",
    "aic/sources.py", "aic/tracking.py", "aic/train.py", "aic/wavelet.py",
    "scripts/reproduce_r480x.py", "scripts/eval_roi.py", "scripts/soup.py", "scripts/strip_ckpt.py",
    "scripts/fallback_policy.py", "scripts/fetch_nano_src.py", "scripts/mine_negatives.py",
    "scripts/build_hn_index.py", "scripts/build_stage2_index.py", "scripts/fpr_heldout.py", "scripts/crop_miss.py",
    "scripts/dump_roi.py", "scripts/roi_eda.py",
    "scripts/slurm/stage2_transfer.sbatch", "scripts/slurm/pair_job.sh", "scripts/slurm/predict_roi.sbatch",
]
HF_REPO = "MHDCSM/digital-detective-aic2026-stage2-roi"
FINAL_FILE = "roi_soup_r480x_fill_nogate.zip"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def columns(records: list[dict], keys: list[str]) -> dict:
    return {k: [r[k] for r in records] for k in keys}


def postproc_table(roi: dict) -> list[dict]:
    """AIC of every post-processing variant at every fixed threshold pair (per-image counts -> AIC)."""
    out = []
    for tag, t in roi.items():
        rows = t["rows"]
        g = [r["g"] for r in rows]
        hw = [r["hw"] for r in rows]
        pos = [r["label"] == 1 for r in rows]
        for key, counts in t["variants"].items():
            name, thr = key.split("|")
            dice = [2 * c[0] / (c[1] + gi + 1e-6) for c, gi, ps in zip(counts, g, pos) if ps]
            fa = [c[1] / h >= 0.01 for c, h, ps in zip(counts, hw, pos) if not ps]
            d, f = sum(dice) / len(dice), sum(fa) / len(fa)
            out.append({"split": tag, "variant": name, "thresholds": thr, "aic": 2 * d * (1 - f) / (d + 1 - f)})
    return out


def build_payload(bundle: Path) -> dict:
    ev = bundle / "evidence"
    sources = {rel: (REPO / rel).read_text() for rel in SOURCES}
    eda = json.loads((ev / "eda_stage2.json").read_text())
    evals = json.loads((ev / "evals_stage2.json").read_text())
    roi = json.loads((ev / "roi_eda_r480x.json").read_text())
    hist = json.loads((ev / "submission_history_raw.json").read_text())["solutions"]
    policy = json.loads((ev / "soup_r480x_fill.json").read_text())
    policy["config"]["a"], policy["config"]["b"] = "weights/soup_r480x_A.pth", ["weights/soup_r480x_B.pth"]
    keep = ["label", "area_frac", "source", "orig_h", "orig_w", "h", "w", "g", "hw", "ncc_gt", "g_out", "border",
            "peak", "fa_out_px", "tp", "pred"]
    hard = {}  # rows per origin of the clean frame; nano originals collapse into one line
    for index, counts in eda["hard_negatives"].items():
        for path, n in counts.items():
            origin = "nano/src" if path.startswith("nano/src/") else path
            hard.setdefault(index, {}).setdefault(origin, 0)
            hard[index][origin] += n
    evals["crop_miss"] = {k: "\n".join(v.splitlines()[1:]) for k, v in evals["crop_miss"].items()}  # drop path line
    return {
        "sources": sources,
        "source_sha256": {rel: sha256_bytes(text.encode()) for rel, text in sources.items()},
        "eda": {"train": columns(eda["train_edits"], ["source", "area_frac", "group", "split", "w", "h", "regions"]),
                "test_sizes": eda["test_sizes"], "src_sizes": eda["src_sizes"],
                "hard_negatives": hard, "val": eda["val"]},
        "evals": evals,
        "roi_eda": {tag: columns(t["rows"], keep) for tag, t in roi.items()},
        "postproc": postproc_table(roi),
        "history": [{k: s[k] for k in ("uploaded", "file", "comment", "state", "public", "by")} for s in hist],
        "policy": policy,
    }


def hf_assets(bundle: Path) -> dict:
    ev = bundle / "evidence"
    revision = [line.split()[1] for line in (ev / "hf_upload.txt").read_text().splitlines()
                if line.startswith("revision")][0]
    files = {}
    for line in (ev / "hf_stage2.sha256").read_text().splitlines():
        digest, rel = line.split()
        files[rel.removeprefix("./")] = digest
    return {"repo_id": HF_REPO, "revision": revision, "files": files}


# ------------------------------------------------------------------------------------------------ notebook cells
MD_TITLE = """# Цифровой детектив, stage2: двухпроходная ROI-сегментация сгенерированных правок
### AI Challenge 2026 · воспроизводимый отчёт, обучение и инференс финального решения `soup_r480x`

| | |
|---|---|
| Public AIC финальной посылки | **0.8082** (`roi_soup_r480x_fill_nogate.zip`, 25.10.2026) |
| Пайплайн | A: MaxViT-T U-Net 480 на весь кадр → окно с максимальной массой вероятности → B: MaxViT-T U-Net 352 на нативном кропе → пороги in 0.60 / out 0.75 → заполнение пустой маски top-0.99% |
| Вычисления | **97.642** строгих GFLOPs (`FlopCounterMode`), одна картинка — один проход A + один проход B |
| Задержка (V100, общий узел) | p50 ≈ 45 мс, p95 ≈ 55 мс, от чтения файла до записи PNG |
| Веса | A и B — равные усреднения (soup) 7 коротких дообучений каждый |

Ноутбук самодостаточен: в него встроены точный снимок кода (`aic/`, `scripts/`) и все данные отчёта. Бинарные файлы
(веса, доноры, индексы обучения) скачиваются с Hugging Face с закреплённого commit и сверяются по SHA256.
"""

MD_RUN = """## 1. Как запускать

`Run All` по умолчанию — **отчёт на CPU** (`AIC_MODE=report`): заново считает EDA и таблицы по встроенным данным,
извлекает код. Веса и данные соревнования не нужны, обучение и чтение тестовых пикселей не выполняются.

| Режим | Что делает | Нужно |
|---|---|---|
| `report` | EDA, метрика, метод, эксперименты, анализ ошибок | Python ≥ 3.10, numpy/pandas/matplotlib (ставятся сами) |
| `inference` | скачивает 2 сети (по SHA256), строит посылку на тесте, проверяет формат и сверяет с поставленным `submission.zip` | Linux, CUDA GPU, Python 3.10–3.12, `AIC_TEST_ROOT` |
| `train` | повторяет последний шаг обучения (14 дообучений → 2 супа → пороги на val → посылка) | + официальные train-данные в `AIC_DATA_ROOT` |

Точные команды — в `README.md`. ML-режимы ставят закреплённый стек (torch 2.5.1+cu121 и др.) в **новом** ядре.
"""

CODE_SETUP = r'''# === 0. Режим, пути и проверяемая загрузка бинарных ресурсов =========================================
import os, sys, json, base64, gzip, hashlib, subprocess, tempfile
from pathlib import Path
from urllib.parse import quote

MODE = os.environ.get('AIC_MODE', 'report')            # report (CPU, по умолчанию) | inference | train
if MODE not in {'report', 'inference', 'train'}:
    raise ValueError('AIC_MODE must be report, inference or train')
ARTIFACT_ROOT = Path(os.environ.get('AIC_ARTIFACT_ROOT', '.')).resolve()          # веса / доноры / индексы
TEST_ROOT = Path(os.environ.get('AIC_TEST_ROOT', 'data/test_stage2')).resolve()   # папка, где лежит test.csv
RUNTIME = Path(os.environ.get('AIC_RUNTIME', '_aic_runtime_stage2')).resolve()    # сюда извлекается код
SEED = 42
print('mode:', MODE, '| artifact root:', ARTIFACT_ROOT)

# Неизменяемый снимок бинарных файлов: репозиторий, commit и SHA256 каждого файла
HF_ASSETS = __HF_ASSETS__


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(relative: str, digest: str) -> Path:
    """Сначала локальный файл (обязан совпасть по SHA256), иначе скачивание во временный файл, проверка, перенос."""
    target = (ARTIFACT_ROOT / relative).resolve()
    if not target.is_relative_to(ARTIFACT_ROOT):
        raise ValueError('unsafe artifact path: ' + relative)
    if target.exists():
        if sha256(target) != digest:
            raise ValueError(f'{target}: SHA256 differs; the file is kept, move it away and rerun')
        return target
    import requests  # ставится закреплённым стеком ML-режимов; report ничего не скачивает
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{HF_ASSETS['repo_id']}/resolve/{HF_ASSETS['revision']}/{quote(relative)}"
    # токен нужен, только пока репозиторий приватный (до конца этапа); requests не пересылает его на CDN-редирект
    headers = {'Authorization': 'Bearer ' + os.environ['HF_TOKEN']} if os.environ.get('HF_TOKEN') else {}
    fd, tmp = tempfile.mkstemp(prefix='.part-', dir=target.parent)
    try:
        print('downloading', relative, flush=True)
        with os.fdopen(fd, 'wb') as out, requests.get(url, headers=headers, stream=True, timeout=300) as r:
            r.raise_for_status()
            for chunk in r.iter_content(8 << 20):
                out.write(chunk)
        if sha256(Path(tmp)) != digest:
            raise ValueError('SHA256 mismatch after download: ' + relative)
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return target


def ensure_assets(mode: str) -> list:
    """report: ничего; inference: две финальные сети; train: + доноры и индексы обучения."""
    if mode == 'report':
        return []
    wanted = [r for r in HF_ASSETS['files']
              if r.startswith('weights/') or (mode == 'train' and r.startswith('training_reproduction/'))]
    return [fetch(r, HF_ASSETS['files'][r]) for r in sorted(wanted)]
'''

CODE_DEPS = r'''# === 1. Зависимости: всё ставится из ноутбука ===========================================================
import importlib.util
import importlib.metadata as metadata

REPORT_DEPS = {'numpy': 'numpy>=1.26', 'pandas': 'pandas>=2.2', 'matplotlib': 'matplotlib>=3.8'}
# Точный стек, на котором обучены веса и построена посылка (исходно Python 3.10; проверен в чистом venv)
ML_STACK = {'torch': '2.5.1', 'torchvision': '0.20.1', 'segmentation-models-pytorch': '0.5.0', 'timm': '1.0.24',
            'albumentations': '2.0.8', 'albucore': '0.0.24', 'numpy': '2.2.6', 'pandas': '2.3.3',
            'pillow': '12.0.0', 'opencv-python-headless': '4.10.0.84', 'scipy': '1.15.3',
            'huggingface-hub': '0.36.2', 'safetensors': '0.7.0', 'matplotlib': '3.10.8'}
# Служебные пакеты (скачивание, блокировки, прогресс) на числа не влияют: ставятся, только если их нет
HELPERS = {'requests': 'requests>=2.31', 'filelock': 'filelock>=3.12', 'tqdm': 'tqdm>=4.66'}


def installed(name):
    try:
        return metadata.version(name).split('+')[0]
    except metadata.PackageNotFoundError:
        return None


def pip(*args):
    # -qq: errors still shown; pip's lib64 "invalid metadata" notices after a downgrade are not
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-qq', '--disable-pip-version-check', *args],
                   check=True)


if MODE == 'report':
    missing = [req for module, req in REPORT_DEPS.items() if importlib.util.find_spec(module) is None]
    if missing:
        pip(*missing)
else:
    if sys.version_info[:2] not in {(3, 10), (3, 11), (3, 12)}:
        raise RuntimeError('ML modes need Python 3.10-3.12: the pinned wheels exist for these versions')
    mismatch = [name for name, version in ML_STACK.items() if installed(name) != version]
    if mismatch:
        if any(m in sys.modules for m in ('torch', 'numpy', 'pandas', 'cv2')):
            raise RuntimeError('restart the kernel: pinned packages cannot replace already imported modules')
        if {'torch', 'torchvision'} & set(mismatch):
            pip('torch==2.5.1', 'torchvision==0.20.1', '--index-url', 'https://download.pytorch.org/whl/cu121')
        pip(*[f'{n}=={v}' for n, v in ML_STACK.items() if n not in ('torch', 'torchvision')])
    helpers = [req for module, req in HELPERS.items() if importlib.util.find_spec(module) is None]
    if helpers:
        pip(*helpers)
    still = {n: (v, installed(n)) for n, v in ML_STACK.items() if installed(n) != v}
    if still:
        raise RuntimeError(f'pinned stack not installed: {still}')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import html
from IPython.display import display, Markdown, HTML

plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .2})
pd.set_option('display.width', 160)
np.random.seed(SEED)
assets = ensure_assets(MODE)
print(len(assets), 'binary files verified by SHA256')
'''

CODE_PAYLOAD = r'''# === 2. Встроенный снимок кода и данных отчёта (без сети и без исполнения чужого кода) ===================
PAYLOAD = json.loads(gzip.decompress(base64.b64decode('__PAYLOAD__')))


def materialize(root: Path, sources: dict, digests: dict) -> None:
    """Пишет каждый файл байт-в-байт и сверяет SHA256: в ML-режимах исполняется именно этот код."""
    for rel, text in sources.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        data = text.encode()
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests[rel]:
            raise RuntimeError('source snapshot corrupted: ' + rel)


materialize(RUNTIME, PAYLOAD['sources'], PAYLOAD['source_sha256'])
EV = PAYLOAD['evals']
print(f"{len(PAYLOAD['sources'])} source files -> {RUNTIME}")
'''

MD_DATA = """## 2. Данные

Stage2 — **21 275 изменённых кадров** из 4 782 исходных кадров (`src`; они восходят к 1 702 базовым фотографиям —
`group`), полученных тремя источниками правок (названия из
имён файлов): `ps`, `flux1dev` и `flux1filldev` (по названию — inpainting FLUX.1-dev / FLUX.1-Fill-dev). Для каждого кадра есть маска
изменённых пикселей; исходные фото (`src`) служат чистыми негативами. Тест — 1 890 кадров. Кроме stage2 при
обучении используются только данные организаторов: stage1 (`train_stage1.zip`) и оригиналы `nanobanana.zip` —
как дополнительные чистые кадры для трудных негативов. Тестовые изображения в обучении не используются; ниже из
теста берутся только размеры кадров (заголовки файлов).
"""

CODE_EDA = r'''eda = PAYLOAD['eda']
train = pd.DataFrame(eda['train'])
train['longer'] = train[['w', 'h']].max(axis=1)
test_sizes = pd.DataFrame(eda['test_sizes'], columns=['w', 'h'])
src_sizes = pd.DataFrame(eda['src_sizes'], columns=['w', 'h'])

by = train.groupby('source')
summary = pd.DataFrame({
    'правок': by.size(), 'базовых фото (group)': by['group'].nunique(),
    'медиана площади, %': by['area_frac'].median() * 100,
    'доля < 1% кадра': by['area_frac'].apply(lambda a: (a < .01).mean()),
    'доля ≥ 8% кадра': by['area_frac'].apply(lambda a: (a >= .08).mean()),
    'доля масок из ≥2 областей': by['regions'].apply(lambda r: (r >= 2).mean()),
    'длинная сторона = 1024': by['longer'].apply(lambda s: (s == 1024).mean()),
})
summary.loc['всего'] = [len(train), train['group'].nunique(), train['area_frac'].median() * 100,
                        (train['area_frac'] < .01).mean(), (train['area_frac'] >= .08).mean(),
                        (train['regions'] >= 2).mean(), (train['longer'] == 1024).mean()]
display(summary.style.format({'правок': '{:.0f}', 'базовых фото (group)': '{:.0f}', 'медиана площади, %': '{:.2f}',
                              'доля < 1% кадра': '{:.1%}', 'доля ≥ 8% кадра': '{:.1%}',
                              'доля масок из ≥2 областей': '{:.1%}', 'длинная сторона = 1024': '{:.1%}'}))

fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
bins = np.linspace(-4.5, 0, 46)
for name, part in by:
    ax[0].hist(np.log10(part['area_frac'].clip(1e-5)), bins=bins, histtype='step', lw=1.6, label=name)
for x, label in ((-2, '1%'), (np.log10(.08), '8%')):
    ax[0].axvline(x, color='k', ls=':', lw=1)
    ax[0].text(x, ax[0].get_ylim()[1] * .9, ' ' + label)
ax[0].set(title='Площадь правки', xlabel='log10(доля кадра)', ylabel='кадров')
ax[0].legend()
longer = {'train: правки': train['longer'], 'train: исходные фото': src_sizes.max(axis=1),
          'test': test_sizes.max(axis=1)}
edges = np.arange(200, 2100, 50)
for label, s in longer.items():
    ax[1].hist(s.clip(upper=2050), bins=edges, histtype='step', lw=1.6, density=True, label=label)
ax[1].set(title='Длинная сторона кадра', xlabel='пикселей', ylabel='плотность')
ax[1].legend()
counts = train['regions'].clip(upper=4).value_counts().sort_index()
ax[2].bar([str(i) if i < 4 else '4+' for i in counts.index], counts.values / len(train))
ax[2].set(title='Число связных областей в маске', ylabel='доля правок')
plt.tight_layout()
plt.show()

print(f"test: {len(test_sizes)} кадров, длинная сторона = 1024 у {(test_sizes.max(axis=1) == 1024).mean():.1%}; "
      f"train-правки: {(train['longer'] == 1024).mean():.1%}, исходные фото: {(src_sizes.max(axis=1) == 1024).mean():.1%}")
'''

MD_EDA_FINDINGS = """**Что следует из EDA.**

* **Мелкие правки — главный источник ошибок.** Около 28% правок занимают меньше 1% кадра. На кадре 1024 px это
  пятно в несколько десятков пикселей, а сеть, видящая весь кадр, сжимает его до 480 px. Поэтому решение
  двухпроходное: второй проход смотрит на нативные пиксели вокруг подозрительного места.
* **Тест отличается от train по геометрии.** У всех тестовых кадров длинная сторона ровно 1024, а у train-правок —
  не у всех (таблица выше). Следы ресайза могут стать ложным признаком метки. Отсюда аугментации ресемплинга и
  масштаба при обучении и отдельный *test-like* прокси на валидации (кадр приводится к длинной стороне 1024 и
  пересохраняется, как в тесте).
* **Каждая базовая фотография даёт много правок** (несколько исходных кадров × три источника). Валидация делится
  строго по `group`: правки одной фотографии не попадают одновременно в train и val.
* **Маски из нескольких областей** (13.5% train-правок) — в основном тоже мелкие правки. Отдельной проблемой они не
  оказались (раздел 7).
"""

CODE_SPLIT = r'''val = pd.DataFrame(eda['val'])
display(Markdown('**Валидация (team split, по исходным фото).** label 1 — изменённые кадры, label 0 — чистые кадры. '
                 'Stage1-негативы используются только для FPR во время обучения.'))
display(val.pivot_table(index='stage', columns='label', values='n', aggfunc='sum', fill_value=0))
split = train.groupby('split').agg(правок=('group', 'size'), групп=('group', 'nunique'))
display(split)
hn = pd.DataFrame(eda['hard_negatives']).fillna(0).astype(int)
hn.index.name = 'откуда чистый кадр'
display(Markdown('**Трудные негативы** — чистые кадры, на которых предыдущая модель давала ложную тревогу '
                 '(`scripts/mine_negatives.py`); строки индекса обучения (каждый кадр повторён ×4):'))
display(hn)
'''

MD_METRIC = r"""## 3. Метрика и валидация

$$\mathrm{AIC} = \frac{2\,\overline{\mathrm{Dice}}\,(1-\mathrm{FPR})}{\overline{\mathrm{Dice}} + 1 - \mathrm{FPR}},$$

где $\overline{\mathrm{Dice}}$ — средний Dice по изменённым кадрам, а FPR — доля чистых кадров, на которых
предсказанная маска занимает **не меньше 1%** кадра. Из этого определения следуют два решения:

* пустая маска на изменённом кадре даёт Dice 0, а маска меньше 1% на чистом кадре ложной тревогой не считается.
  Поэтому пустой ответ заменяется на 0.99% самых вероятных пикселей (*metric-aware fill*);
* пороги подбираются на валидации, а не по тесту.

**Три прокси вместо одного.** Public-лидерборд показывает, что один прокси иногда ошибается в знаке. Поэтому кандидаты
сравниваются по трём измерениям:

1. **stage2 val** — 1 921 изменённый кадр + 432 чистых (исходные фото), разбиение по исходному фото;
2. **test-like val** — те же кадры, приведённые к длинной стороне 1024 и пересохранённые (как тест);
3. **held-out FPR** — доля ложных тревог на 2 097 чистых фото `nanobanana`, которые не попадали в обучение.

Сравнение идёт при **фиксированной сетке порогов**, а не в точке оптимума на val. Кандидат считается лучше, только
если val и test-like согласны (раздел 6).
"""

CODE_METRIC = r'''def aic_score(mean_dice: float, fpr: float) -> float:
    """Гармоническое среднее Dice по изменённым кадрам и специфичности на чистых."""
    return 2 * mean_dice * (1 - fpr) / (mean_dice + 1 - fpr)


policy = PAYLOAD['policy']['roi_gateA_nogate']
check = aic_score(policy['dice'], policy['fpr'])
display(pd.DataFrame([{
    'пороги in/out': f"{policy['mask_t']:.2f} / {policy['mask_t_out']:.2f}",
    'Dice (val)': policy['dice'], 'FPR (val)': policy['fpr'], 'AIC (val, без fill)': policy['aic'],
    'AIC пересчитан': round(check, 4),
    'Dice <1%': policy['dice_lt_1pct'], 'Dice 1-3%': policy['dice_1_3pct'], 'Dice 3-8%': policy['dice_3_8pct'],
    'Dice ≥8%': policy['dice_ge_8pct'], 'fill_k': policy['fill_k']}]).T.rename(columns={0: 'soup_r480x'}))
assert abs(check - policy['aic']) < 5e-4
'''

MD_METHOD = """## 4. Метод: двухпроходная ROI-сегментация в лимите 100 GFLOPs

```text
кадр (до 1024 px)
 ├─ A: MaxViT-T U-Net на весь кадр, вход 480×480 ─────────────► карта вероятностей A (весь кадр)
 │      окно 352 px с максимальной суммой вероятности A ("mass")
 └─ B: MaxViT-T U-Net на нативный кроп 352×352 (без ресайза) ─► карта B внутри окна
fuse "replace": внутри окна карта B, снаружи карта A
маска = (B ≥ 0.60 внутри окна) ∪ (A ≥ 0.75 снаружи); пустая маска → top 0.99% пикселей
```

* **Архитектура обеих сетей** — энкодер MaxViT-Tiny, slim U-Net декодер (128-64-32-16-8) и
  forensic-стем (фиксированные SRM-фильтры остатка и обучаемая свёртка Bayar), классификационная голова на энкодере, deep
  supervision. Это тот же класс модели, что на stage1. Двухпроходность — главное изменение stage2.
* **Почему два прохода.** При одном проходе весь бюджет уходит на разрешение всего кадра: A576 ≈ 98.6 GFLOPs
  при 576 px на кадр 1024. ROI-схема тратит ~65 GFLOPs на обзор и ~33 GFLOPs на нативные пиксели там, где правка
  вероятнее всего. Гейт по классификатору кадра проверен и убран: без гейта public 0.7540 против 0.7506.
* **Разрешения 480/352 выбраны по таблице ниже.** A512 + B288 хуже: кроп 288 слишком мал. A512 + B320 не проходит
  в лимит с полным декодером B, а с урезанным декодером B (99.54 GFLOPs) проигрывает по качеству.
* **Пороги** выбраны на stage2 val: внутри окна 0.60, снаружи 0.75. Окно выбирается по массе вероятности A
  (варианты `peak`/`mass2` хуже).
"""

CODE_FLOPS = r'''g = EV['gflops']
pairs = [('A448 + B384', g['A']['448'] + g['B']['384']), ('A512 + B288', g['A']['512'] + g['B']['288']),
         ('A480 + B352 (финал)', g['A']['480'] + g['B']['352']), ('A512 + B320', g['A']['512'] + g['B']['320']),
         ('A512 + B320 (декодер B 32-16-8-8-8)', g['A']['512'] + g['B320_slim_32_16_8_8_8']),
         ('один проход A576 (stage1-стиль)', g['A']['576'])]
flops = pd.DataFrame(pairs, columns=['конфигурация', 'строгие GFLOPs'])
flops['в лимите 100'] = flops['строгие GFLOPs'] < 100
display(Markdown('Строгие GFLOPs одной картинки, `torch.utils.flop_counter.FlopCounterMode`, batch 1 '
                 '(совпадают на torch 2.5.1 и 2.10). В ML-режимах `aic.predict_roi` пересчитывает их и '
                 'отказывается работать при ≥ 100.'))
display(flops.style.format({'строгие GFLOPs': '{:.3f}'}))
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.barh(flops['конфигурация'], flops['строгие GFLOPs'],
        color=['C2' if ok else 'C3' for ok in flops['в лимите 100']])
ax.axvline(100, color='k', ls='--', lw=1)
ax.set(xlabel='строгие GFLOPs', xlim=(80, 105))
ax.invert_yaxis()
plt.tight_layout()
plt.show()
'''

MD_TRAIN = """## 5. Обучение: потери, данные, аугментации и происхождение весов

**Функция потерь** (`aic/losses.py`, одинакова для всех членов супа): BCE + soft Dice + Lovász hinge (вес 0.5) на
изменённых кадрах, вспомогательные выходы декодера (deep supervision, 0.25), граничный член (0.2, радиус 2 px),
BCE классификационной головы (0.5) и штраф площади на чистых кадрах (0.1, цель 0.5% кадра). Маска мягкая
(`--soft-mask`): антиалиасинг границы не наказывается как ошибка.

**Сэмплинг.** 20% батча — чистые кадры. В финальных дообучениях 100% массы приходится на stage2 и трудные
негативы, stage1 не сэмплируется.

**Аугментации.** Флипы, поворот на 90°, affine (±8% сдвиг, масштаб 0.8–1.2, ±15°), яркость/контраст/HSV, мягкий
частотный блок (JPEG q90–100, blur/noise/downscale с p=0.1). Специфичные для задачи:
`--scale-aug 0.5` — в половине выборок кадр масштабируется ×0.75/×1.25 и пересохраняется
(+0.003–0.005 public, раздел 6); пересохранение с профилем теста, чтобы качество JPEG не стало признаком метки;
**нативный кроп** для B — 352 px без ресайза, в 80% позитивов вокруг пикселя правки с джиттером.

**Оптимизация.** AdamW (wd 0.01), EMA 0.999 — разворачиваются EMA-веса, batch 12, channels-last, AMP. Финальные
дообучения идут 1041 обновление с постоянным LR 1e-5 (короткий transfer без забывания). Seed фиксирован (42/43/44).

**Происхождение весов.** Цепочка показана ниже. Режим `train` повторяет **последний шаг**: 14 дообучений от 4
замороженных пар доноров, усреднение и выбор порогов. Доноры поставляются по SHA256. Более ранние шаги описаны
таблицей; их промежуточные чекпойнты в комплект не входят.
"""

CODE_RECIPE = r'''import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('reproduce_r480x', RUNTIME / 'scripts/reproduce_r480x.py')
recipe = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(recipe)

members = pd.DataFrame(recipe.MEMBERS, columns=['член супа (A)', 'донор', 'индекс трудных негативов', 'seed'])
members['член супа (B)'] = members['член супа (A)'].str.replace('A480', 'B352')
display(Markdown('**14 дообучений финального шага** (порядок = порядок усреднения, веса 1/7):'))
display(members[['член супа (A)', 'член супа (B)', 'донор', 'индекс трудных негативов', 'seed']])
cmd = recipe.train_args(Path('ROOT'), Path('inputs/final_index_hn.csv'), Path('OUT'), 'scA480_hn',
                        Path('donors/sc_hn_A448.pth'), 480, 42, [], 12500, 8, True)
display(Markdown('**Точная командная строка одного члена (A):**'))
print(' '.join(cmd[1:]))

lineage = pd.DataFrame([
    ('stage1', 'MaxViT-T U-Net @576 (финал stage1), дообучение на stage2 8×25k', 's2_light2_lr1e4.zip'),
    ('ROI-пара', 'A448 / B384 из stage1-родителя (B — нативные кропы)', 'roi_A448_B384_nogate.zip'),
    ('рукава', '4 эпохи с lr 5e-5…2e-4 на разных данных: nanobanana×3, синтетика, ресемплинг, их смеси', 'roi_A448div_B384div_nogate.zip'),
    ('soup_big', 'равное усреднение 21 рукава одного родителя', 'roi_soup_big_nogate.zip'),
    ('scA_scB / sc_hn / sc_hn2', 'короткое дообучение soup_big с --scale-aug; + трудные негативы (раунд 1, 1+2)', 'roi_sc_hn_fill_nogate.zip'),
    ('7 переносов 480/352', 'доноры sc_hn, soup_big, scA_scB, sc_hn2 → relaxed load на 480/352 + 1041 обновление', 'roi_soup_r480_fill_nogate.zip'),
    ('soup_r480x', 'равное усреднение 7 переносов для A и для B (финал)', 'roi_soup_r480x_fill_nogate.zip'),
], columns=['шаг', 'что сделано', 'посылка'])
public = {h['file']: h['public'] for h in PAYLOAD['history'] if h['public'] is not None}
lineage['public'] = lineage['посылка'].map(public)
display(lineage)
'''

CODE_TRAIN_MODE = r'''# === Режим train: повторение последнего шага обучения ===================================================
if MODE == 'train':
    data_root = Path(os.environ['AIC_DATA_ROOT']).resolve()     # stage1/train, stage2/train, nano/src
    train_out = Path(os.environ.get('AIC_TRAIN_OUT', 'retrained_r480x')).resolve()
    cmd = [sys.executable, str(RUNTIME / 'scripts/reproduce_r480x.py'), '--data', str(data_root),
           '--artifacts', str(ARTIFACT_ROOT), '--out', str(train_out)]
    if (TEST_ROOT / 'test.csv').is_file():
        cmd += ['--test-root', str(TEST_ROOT)]
    if os.environ.get('AIC_FETCH_NANO') == '1':
        cmd.append('--fetch-nano')
    if os.environ.get('AIC_GPUS'):
        cmd += ['--gpus', os.environ['AIC_GPUS']]
    if os.environ.get('AIC_TRAIN_SMOKE') == '1':      # проверка проводки: 2 обновления, подвыборки val/test
        cmd.append('--smoke')
    subprocess.run(cmd, cwd=RUNTIME, check=True)
    display(json.loads((train_out / 'reproduction.json').read_text()))
else:
    print('train не запрошен: отчёт обучение не запускает')
'''

MD_EXPERIMENTS = """## 6. Эксперименты: путь к финалу, контроли и отрицательные результаты

Ниже — все посылки команды на stage2 из журнала платформы, с комментариями, написанными в момент отправки. Это
первичный источник: числа public не переписаны вручную. Шум public между повторами одного рецепта с разным seed —
около 0.002 (`div` 0.7608 против `seed2` 0.7590).
"""

CODE_HISTORY = r'''hist = pd.DataFrame(PAYLOAD['history'])
hist = hist[hist['state'] == 'OK'].copy()
hist['uploaded'] = pd.to_datetime(hist['uploaded'])
hist = hist.sort_values('uploaded').drop_duplicates('file', keep='last')
steps = {
    's2_light2_lr1e4.zip': '1. stage1-модель, дообученная на stage2 (один проход 576)',
    'roi_A448_B384_gateB.zip': '2. ROI: A448 + B384, с гейтом классификатора',
    'roi_A448_B384_nogate.zip': '3. ROI без гейта',
    'roi_A448div_B384div_nogate.zip': '4. данные: nanobanana + синтетика + ресемплинг',
    'roi_soup4_nogate.zip': '5. суп 4 рукавов',
    'roi_soupall_nogate.zip': '6. суп 10 рукавов',
    'roi_soup_big_nogate.zip': '7. суп 21 рукава (soup_big)',
    'roi_scA_scB_nogate.zip': '8. дообучение с --scale-aug',
    'roi_scA_scB_fill_nogate.zip': '9. заполнение пустой маски (fill)',
    'roi_sc_hn_fill_nogate.zip': '10. трудные негативы',
    'roi_soup_r480_fill_nogate.zip': '11. перенос на A480 + B352',
    'roi_soup_r480x_fill_nogate.zip': '12. суп 7 переносов — ФИНАЛ',
}
controls = {
    'roi_A448ctl_B384ctl_nogate.zip': 'контроль к шагу 4: те же эпохи без новых данных',
    'roi_A448seed2_B384seed2_nogate.zip': 'шаг 4 с другим seed (шум)',
    'roi_A448nano_B384nano_nogate.zip': 'абляция: только nanobanana',
    'roi_A448syn_B384syn_nogate.zip': 'абляция: только синтетика',
    'roi_A448rsz_B384rsz_nogate.zip': 'абляция: только ресемплинг',
    'roi_A448gen_B384gen_nogate.zip': 'свои inpainting-правки SDXL/DreamShaper/LaMa',
    'roi_A448lrenc_B384lrenc_nogate.zip': 'LR энкодера ×0.2',
    'roi_A512_B288_gateAB.zip': 'A512 + B288 (кроп слишком мал)',
    'roi_soup_P_nogate.zip': 'новый родитель P (через 576)',
    'roi_soup_D_nogate.zip': 'новый родитель D',
    'roi_soup29_nogate.zip': 'суп 29 рукавов (больше ≠ лучше)',
    'roi_sc_long_nogate.zip': 'дообучение ×2 дольше',
    'roi_soup_hn12_fill_nogate.zip': 'суп раундов 1+2 трудных негативов',
    'roi_soup_r8_fill_nogate.zip': '8 рукавов, обученных сразу на 480/352, пороги .75/.75',
    'roi_soup_r8_t55_fill_nogate.zip': 'те же 8 рукавов, пороги .55/.75',
    'roi_sbA_sbB_fill_nogate.zip': 'перевзвешивание правок <1% (--small-boost 0.5)',
}
hist['шаг пути'] = hist['file'].map(steps)
hist['контроль / отрицательный результат'] = hist['file'].map(controls)
path = hist.dropna(subset=['шаг пути'])
display(Markdown('**Путь к финалу** (каждый шаг — отдельная посылка):'))
display(path[['шаг пути', 'public', 'file']].reset_index(drop=True).style.format({'public': '{:.4f}'}))
display(Markdown('**Контроли и отрицательные результаты:**'))
neg = hist.dropna(subset=['контроль / отрицательный результат'])
display(neg[['контроль / отрицательный результат', 'public', 'file']].reset_index(drop=True)
        .style.format({'public': '{:.4f}'}))

fig, ax = plt.subplots(figsize=(13, 4))
ax.scatter(hist['uploaded'], hist['public'], s=18, color='0.65', label='все посылки команды')
ax.plot(path['uploaded'], path['public'], 'o-', color='C0', label='путь к финалу')
for _, r in path.iterrows():
    ax.annotate(r['шаг пути'].split('.')[0], (r['uploaded'], r['public']), textcoords='offset points',
                xytext=(0, 6), ha='center', fontsize=8)
ax.set(ylabel='public AIC', ylim=(0.68, 0.82), title='Public AIC посылок stage2 по времени')
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()

with pd.option_context('display.max_colwidth', 140):
    display(Markdown('<details><summary>Полный журнал посылок с комментариями</summary>'))
    display(hist[['uploaded', 'by', 'public', 'file', 'comment']].reset_index(drop=True))
    display(Markdown('</details>'))
'''

CODE_MATCHED = r'''grid = EV['grid']
public = {h['file']: h['public'] for h in PAYLOAD['history'] if h['public'] is not None}
fpr_ho = {k: float(v.split(':')[1].split()[0]) for k, v in EV['fpr_heldout'].items()}
files = {'soup4': ('roi_soup4_nogate.zip', None), 'soupall': ('roi_soupall_nogate.zip', None),
         'soup_sel': ('roi_soup_sel_nogate.zip', None), 'soup_lr': ('roi_soup_lr_nogate.zip', None),
         'soup_big': ('roi_soup_big_nogate.zip', None),
         'scA_scB': ('roi_scA_scB_nogate.zip', 'roi_scA_scB_fill_nogate.zip'),
         'sc_hn': (None, 'roi_sc_hn_fill_nogate.zip'), 'soup_hn12': (None, 'roi_soup_hn12_fill_nogate.zip'),
         'soup_r480': (None, 'roi_soup_r480_fill_nogate.zip'),
         'soup_r8': (None, 'roi_soup_r8_t55_fill_nogate.zip'), 'soup_r480x': (None, 'roi_soup_r480x_fill_nogate.zip'),
         'sbA_sbB': (None, 'roi_sbA_sbB_fill_nogate.zip')}
rows = []
for name, m in EV['models'].items():
    if not m['grid']:
        continue
    pol = m['val_policy'] or {}
    nofill, fill = files.get(name, (None, None))
    rows.append({'модель': name, 'A/B': '/'.join(map(str, pol.get('sizes') or [])),
                 'fill в прокси': m['grid']['val_fill'],
                 'val (сетка)': np.mean(m['grid']['val']), 'test-like (сетка)': np.mean(m['grid']['test_like']),
                 'held-out FPR': fpr_ho.get(name), 'public без fill': public.get(nofill),
                 'public с fill': public.get(fill)})
matched = pd.DataFrame(rows)
display(Markdown(f'**Сопоставимое сравнение**: среднее AIC по одной и той же сетке порогов in/out {grid} '
                 '(без подбора под модель). Для старых моделей прокси без fill — их сохранённые счётчики не '
                 'содержат top-k статистики; сравнивать стоит внутри одной группы.'))
display(matched.style.format({'val (сетка)': '{:.4f}', 'test-like (сетка)': '{:.4f}', 'held-out FPR': '{:.1%}',
                              'public без fill': '{:.4f}', 'public с fill': '{:.4f}'}, na_rep='—')
        .highlight_max(subset=['val (сетка)', 'test-like (сетка)'], color='#d6f5d6'))
'''

MD_PROXY = """**Как читать сопоставимое сравнение: ни один прокси не надёжен в одиночку.**

| изменение | val (сетка) | test-like (сетка) | public |
|---|---|---|---|
| scale-aug: `soup_big` → `scA_scB` (без fill) | −0.005 | **+0.008** | **+0.005** |
| перенос на 480/352: `sc_hn` → `soup_r480` (с fill) | **+0.020** | **+0.004** | **+0.002** |
| перевзвешивание мелких правок: `soup_r480x` → `sbA_sbB` | −0.002 | +0.002 | −0.008 |
| суп 2 → 7 членов: `soup_r480` → `soup_r480x` | −0.007 | −0.001 | +0.0005 (шум) |

* Для простых супов test-like не ранжирует модели: у `soup_big` (21 рукав) он ниже, чем у `soup4`, `soupall` и
  `soup_sel`, а public выше.
* **Острый оптимум порогов на val опасен.** `soup_r8` при пороге .75/.75 дал 0.7566, а при .55/.75 — 0.7801.
* **Как это использовалось.** Прокси служат для отсева явно худших кандидатов при фиксированной сетке порогов.
  Held-out FPR — третья ось. Решение «лучше» принималось только после подтверждения на public.
* **Финал.** `soup_r480x` и `soup_r480` по public равны в пределах шума (0.8082 против 0.8077). На test-like они
  равны, на val `soup_r480x` ниже, на held-out FPR лучше (9.4% против 10.3%). Выбран `soup_r480x` — лучший public
  и более усреднённая модель (7 членов вместо 2).
"""

MD_ERRORS = """## 7. Анализ ошибок финальной модели

Карты вероятностей `soup_r480x` сохранены для всего stage2 val (`scripts/dump_roi.py`) и разобраны на CPU
(`scripts/roi_eda.py`). Ниже — пересчёт по сохранённым поимённым счётчикам при порогах 0.60/0.75 с fill.
"""

CODE_ERRORS = r'''def frame_stats(cols):
    d = pd.DataFrame(cols)
    d['dice'] = 2 * d['tp'] / (d['pred'] + d['g'] + 1e-6)
    d['bucket'] = pd.cut(d['area_frac'], [0, .01, .03, .08, 1.1], right=False, labels=['<1%', '1-3%', '3-8%', '≥8%'])
    return d

for tag, title in (('val', 'stage2 val'), ('fit', 'test-like val')):
    d = frame_stats(PAYLOAD['roi_eda'][tag])
    pos, neg = d[d['label'] == 1], d[d['label'] == 0]
    fa = neg['pred'] / neg['hw'] >= 0.01
    dice, fpr = pos['dice'].mean(), fa.mean()
    display(Markdown(f'**{title}**: Dice {dice:.4f}, FPR {fpr:.4f}, AIC {aic_score(dice, fpr):.4f}'))
    table = pos.pivot_table(index='source', columns='bucket', values='dice', aggfunc='mean', observed=False)
    table['все'] = pos.groupby('source')['dice'].mean()
    display(table.style.format('{:.3f}').background_gradient(cmap='RdYlGn', vmin=.6, vmax=1, axis=None))
    miss = pos['dice'] < .1
    loss = 1 - pos['dice']
    multi = pos['ncc_gt'] >= 2
    errors = pd.DataFrame({
        'доля кадров': [miss.mean(), (~miss & (pos['dice'] < .8)).mean(), (pos['dice'] >= .8).mean()],
        'доля потери Dice': [loss[miss].sum() / loss.sum(), loss[~miss & (pos['dice'] < .8)].sum() / loss.sum(),
                             loss[pos['dice'] >= .8].sum() / loss.sum()]},
        index=['промах (Dice < 0.1)', 'частично (0.1–0.8)', 'хорошо (≥ 0.8)'])
    display(errors.style.format('{:.1%}'))
    print(f"промахи: {miss[pos['area_frac'] < .01].mean():.1%} правок <1% против {miss[pos['area_frac'] >= .01].mean():.1%} "
          f"остальных; маски из ≥2 областей: Dice {pos.loc[multi, 'dice'].mean():.3f} (n {multi.sum()}) против "
          f"{pos.loc[~multi, 'dice'].mean():.3f}; ложные тревоги: {fa.sum()} из {len(neg)}, медианный пик "
          f"вероятности {neg.loc[fa, 'peak'].median() / 255:.2f}, доля пикселей тревог вне окна B "
          f"{neg.loc[fa, 'fa_out_px'].sum() / max(neg.loc[fa, 'pred'].sum(), 1):.0%}")
'''

MD_ERRORS2 = """**Выводы из анализа ошибок.**

* **Вся оставшаяся потеря — мелкие правки `ps` и `flux1dev`.** Полные промахи (около 4% кадров) дают около трети
  всей потери Dice. Почти все промахи — правки меньше 1% кадра, которые сеть A на 480 px не видит, поэтому окно B
  ставится в другое место (диагностика окна ниже).
* **Маски из нескольких областей хуже в среднем, но это те же мелкие правки.** Вторая область обычно крошечная и
  лежит внутри окна.
* **Ложные тревоги уверенные** (пик около 0.95) и лежат внутри окна, поэтому порогом их не убрать. Против них
  работают трудные негативы (раздел 6).
* **Постобработка исчерпана.** Ни одно из 11 правил (гистерезис, заливка дыр, удаление мелких компонент,
  морфология, только окно и др.) не лучше простого порога с fill в среднем по 8 комбинациям «прокси × порог».
  Лучшие отличаются на ±0.0003, то есть в пределах шума.
"""

CODE_POSTPROC = r'''pp = pd.DataFrame(PAYLOAD['postproc'])
pp['колонка'] = pp['split'].map({'val': 'val', 'fit': 'test-like'}) + ' ' + pp['thresholds']
pivot = pp.pivot_table(index='variant', columns='колонка', values='aic')
pivot['Δ к base+fill'] = pivot.sub(pivot.loc['base+fill']).mean(axis=1)
display(pivot.sort_values('Δ к base+fill', ascending=False).style.format('{:.4f}'))
display(Markdown('**Диагностика окна B на test-like val** (`scripts/crop_miss.py`): промах окна = правка вне окна; '
                 '"A blind" — A почти не реагирует на правку, "seen but outbid" — реагирует, но другое окно '
                 'набрало больше массы.'))
print(EV['crop_miss']['soup_r480x'])
'''

MD_INFERENCE = """## 8. Финальный инференс

Параметры зафиксированы на stage2 val и не зависят от теста. Используется политика `roi_gateA_nogate`:

* сети: A = `weights/soup_r480x_A.pth` (480), B = `weights/soup_r480x_B.pth` (352);
* окно: `mass`, слияние: `replace`;
* пороги: in 0.60 / out 0.75, гейта нет;
* `fill_k` = 0.0099;
* FP16 и CUDA graphs, batch 1, без TTA.

PNG-маска пишется в исходном размере кадра со значениями 0/255. Режим `inference` запускает код из извлечённого
снимка (`RUNTIME`), а не из текущей папки, затем проверяет формат. Если рядом лежит поставленный `submission.zip`,
маски сравниваются попиксельно.
"""

CODE_INFERENCE = r'''import io, zipfile


def validate_submission(zip_path: Path, test_root: Path) -> dict:
    """Формат посылки: CSV в порядке test.csv, одноканальные PNG 0/255 размера кадра, без лишних файлов."""
    from PIL import Image
    test = pd.read_csv(test_root / 'test.csv')
    with zipfile.ZipFile(zip_path) as z:
        sub = pd.read_csv(io.BytesIO(z.read('submission.csv')))
        assert sub.columns.tolist() == ['img_path', 'prediction_path'], sub.columns
        assert sub['img_path'].tolist() == test['img_path'].tolist(), 'rows differ from test.csv'
        assert set(z.namelist()) == {'submission.csv', *sub['prediction_path']}, 'unexpected zip members'
        bad, area = 0, []
        for ip, pp in zip(sub['img_path'], sub['prediction_path']):
            m = Image.open(io.BytesIO(z.read(pp)))
            with Image.open(test_root / ip) as im:
                size = im.size
            a = np.asarray(m)
            bad += (m.mode != 'L') or (m.size != size) or not set(np.unique(a)) <= {0, 255}
            area.append((a > 0).mean())
    area = np.array(area)
    return {'rows': len(sub), 'bad masks': int(bad), 'frames with mask >= 1%': float((area >= .01).mean()),
            'empty masks': int((area == 0).sum())}


def compare_masks(zip_a: Path, zip_b: Path) -> dict:
    """Попиксельное сравнение двух посылок (PNG-байты могут различаться при одинаковых пикселях)."""
    from PIL import Image
    with zipfile.ZipFile(zip_a) as a, zipfile.ZipFile(zip_b) as b:
        names = sorted(n for n in a.namelist() if n.endswith('.png'))
        assert names == sorted(n for n in b.namelist() if n.endswith('.png')), 'different mask sets'
        same, diff_px, total = 0, 0, 0
        for n in names:
            x, y = np.asarray(Image.open(io.BytesIO(a.read(n)))), np.asarray(Image.open(io.BytesIO(b.read(n))))
            d = int((x != y).sum())
            same += d == 0
            diff_px += d
            total += x.size
    return {'masks': len(names), 'identical masks': same, 'differing pixels': diff_px,
            'pixel agreement': 1 - diff_px / total}


if MODE == 'inference':
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('inference needs a CUDA GPU (FP16 + CUDA graphs)')
    policy_json = json.loads(json.dumps(PAYLOAD['policy']))
    policy_json['config']['a'] = str(ARTIFACT_ROOT / 'weights/soup_r480x_A.pth')
    policy_json['config']['b'] = [str(ARTIFACT_ROOT / 'weights/soup_r480x_B.pth')]
    policy_path = RUNTIME / 'policy_soup_r480x_fill.json'
    policy_path.write_text(json.dumps(policy_json, indent=2))
    out = Path(os.environ.get('AIC_INFERENCE_OUT', 'reproduced_submission')).resolve()
    if out.exists() or Path(str(out) + '.zip').exists():
        raise FileExistsError(f'{out}: choose a new AIC_INFERENCE_OUT, existing predictions are kept')
    subprocess.run([sys.executable, '-m', 'aic.predict_roi', '--policy-json', str(policy_path),
                    '--policy', 'roi_gateA_nogate', '--data', str(TEST_ROOT), '--test-csv', str(TEST_ROOT / 'test.csv'),
                    '--out', str(out), '--zip'], cwd=RUNTIME, check=True)
    produced = Path(str(out) + '.zip')
    display(validate_submission(produced, TEST_ROOT))
    reference = ARTIFACT_ROOT / 'submission.zip'
    if reference.is_file():
        display(compare_masks(produced, reference))
else:
    print('inference не запрошен: отчёт не читает тестовые пиксели')
'''

MD_LIMITS = """## 9. Вычислительные ограничения

* **GFLOPs.** 97.642 строгих GFLOPs на картинку (`FlopCounterMode`: A480 64.817 + B352 32.825). `aic.predict_roi`
  пересчитывает их при загрузке весов и отказывается работать при ≥ 100.
* **Задержка** — до 50 мс на изображение на H100. Ниже — измерения на V100 (на общем узле кластера), полный путь:
  чтение файла → декодирование → два прохода (FP16, CUDA graphs) → запись PNG. PNG пишется без `optimize`:
  пиксели те же, а кодирование в 5–10 раз быстрее. На H100 задержка не измерялась. V100 медленнее H100, поэтому
  p50 ≈ 45 мс на V100 — консервативная оценка.
"""

CODE_LIMITS = r'''lat = pd.DataFrame(EV['latency_v100'], index=['p50, мс', 'p95, мс', 'max, мс']).T
lat = lat.loc[[k for k in ('soup_r480x', 'soup_r480', 'r480_352', 'sbA_sbB', 'a512_bs', 'scA_scB', 'sc_hn')
               if k in lat.index]]
display(lat.style.format('{:.1f}'))
'''

MD_VERIFY = """## 10. Проверки, воспроизводимость и ограничения

* **Чистая установка.** Новый venv, ноутбук в режиме `inference`: стек ставится из ячейки зависимостей, веса
  скачиваются по SHA256. Маски сравниваются с поставленным `submission.zip`; результат — в `VERIFICATION.json`
  (ячейка ниже показывает его, если файл лежит рядом с ноутбуком).
* **Обучение.** `scripts/reproduce_r480x.py --smoke` проверяет проводку целиком: данные, доноры, обучение, суп,
  пороги, посылку. Полное повторение (14 дообучений, около 2 GPU-часов на V100) при сборке отчёта не запускалось.
  CUDA-ядра не бит-детерминированы, поэтому повторное обучение воспроизводит рецепт, а не байты весов.
* **Чего нет в комплекте.** Промежуточные чекпойнты ранней цепочки (рукава, soup_big до доноров) — они описаны
  таблицей происхождения. Полный повтор от ImageNet не заявляется.
* **Данные.** Используются только данные организаторов (stage1, stage2, оригиналы nanobanana). Тест — только для
  финальных предсказаний.
"""

CODE_VERIFY = r'''# Результаты проверок лежат отдельным файлом: запись результатов не меняет проверенный ноутбук
verification = ARTIFACT_ROOT / 'VERIFICATION.json'
display(json.loads(verification.read_text()) if verification.is_file() else Markdown('_VERIFICATION.json не найден_'))
'''

MD_APPENDIX = "## Приложение. Исходный код основных блоков\n\nТочный снимок, который исполняется в ML-режимах."

CODE_SHOW = r'''def show_source(rel: str) -> None:
    text = PAYLOAD['sources'][rel]
    display(HTML(f'<details><summary><code>{html.escape(rel)}</code> — {len(text.splitlines())} строк</summary>'
                 f'<pre style="font-size:11px">{html.escape(text)}</pre></details>'))


for rel in ('aic/roi.py', 'aic/predict_roi.py', 'scripts/reproduce_r480x.py', 'scripts/eval_roi.py', 'aic/model.py',
            'aic/losses.py', 'aic/data.py', 'aic/train.py', 'scripts/soup.py', 'scripts/mine_negatives.py'):
    show_source(rel)
'''


def build_notebook(bundle: Path, payload: dict, assets: dict) -> nbformat.NotebookNode:
    blob = base64.b64encode(gzip.compress(json.dumps(payload, ensure_ascii=False).encode(), 9, mtime=0)).decode()
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md(MD_TITLE), md(MD_RUN),
        code(CODE_SETUP.replace("__HF_ASSETS__", json.dumps(assets, indent=1))),
        code(CODE_DEPS), code(CODE_PAYLOAD.replace("__PAYLOAD__", blob)),
        md(MD_DATA), code(CODE_EDA), md(MD_EDA_FINDINGS), code(CODE_SPLIT),
        md(MD_METRIC), code(CODE_METRIC),
        md(MD_METHOD), code(CODE_FLOPS),
        md(MD_TRAIN), code(CODE_RECIPE), code(CODE_TRAIN_MODE),
        md(MD_EXPERIMENTS), code(CODE_HISTORY), code(CODE_MATCHED), md(MD_PROXY),
        md(MD_ERRORS), code(CODE_ERRORS), md(MD_ERRORS2), code(CODE_POSTPROC),
        md(MD_INFERENCE), code(CODE_INFERENCE),
        md(MD_LIMITS), code(CODE_LIMITS),
        md(MD_VERIFY), code(CODE_VERIFY),
        md(MD_APPENDIX), code(CODE_SHOW),
    ]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["aic_release"] = {"id": "soup_r480x_fill_nogate", "public": 0.8082, "hf_repo": assets["repo_id"],
                                  "hf_revision": assets["revision"]}
    return nb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--submission", required=True, type=Path)
    args = ap.parse_args()
    bundle = args.bundle.resolve()
    payload = build_payload(bundle)
    assets = hf_assets(bundle)
    nbformat.write(build_notebook(bundle, payload, assets), bundle / "solution.ipynb")
    shutil.copyfile(args.submission, bundle / "submission.zip")
    snap = bundle / "release_snapshot"
    shutil.rmtree(snap, ignore_errors=True)
    for rel in SOURCES:
        (snap / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, snap / rel)
    (bundle / "HF_ASSETS.json").write_text(json.dumps(assets, indent=1) + "\n")
    print("solution.ipynb, submission.zip, release_snapshot/, HF_ASSETS.json ->", bundle,
          "| submission sha256", sha256_file(bundle / "submission.zip"))


if __name__ == "__main__":
    main()
