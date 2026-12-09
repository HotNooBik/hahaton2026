# Контракт чёрного ящика и правила для ИИ-ассистентов (`MODEL_CONTRACT.md`)

> Прикрепи этот файл в чат своей нейросети (`@MODEL_CONTRACT.md`), когда просишь её написать, обучить или улучшить модель для Кейса 01.

## 1. Куда складывать модель

Каждая модель должна жить в собственной изолированной папке:

```text
models/<author>_<arch>_v<N>/     # например: models/alex_neurocm_v1/
├── model.py                     # ОБЯЗАТЕЛЬНО: класс Model(BaseSurrogateModel)
├── MODEL_CARD.md                # ОБЯЗАТЕЛЬНО: паспорт, архитектура, решения, метрики и выводы
├── train.py                     # исходный код обучения (+ любые вспомогательные .py модули)
├── weights.* / scaler.* / ...   # любые файлы весов и препроцессинга (.pt, .npz, .pkl, .cbm)
├── train_meta.json              # ОБЯЗАТЕЛЬНО: создаётся через src.hw_utils.save_train_meta()
├── history.json                 # опционально: [{"epoch": 1, "train_loss": ..., "val_loss": ..., "val_r2": ...}]
├── val_predictions.npz          # генерируется автоматически через src/evaluate_model.py
└── eval_diagnostics.json        # генерируется автоматически через src/evaluate_model.py
```

---

## 2. Жёсткие правила (Hard Constraints — нарушать запрещено)

1. **Единые данные и сплиты (без утечек!):**
   * Загружать данные только из `artifacts/dataset.npz` (`X`, `f_hz`, `S`, `filenames`).
   * Загружать индексы выборок только из `artifacts/splits.json` (`folds.fold_0.train` = 4000, `folds.fold_0.val` = 1000).
   * Индексы `splits["internal_test"]` (`1000` вариантов) **строго запрещено** читать, использовать при обучении, выборе фич или подборе гиперпараметров.
   * Любые преобразования (`StandardScaler`, PCA/SVD, нормализаторы) обучать **строго на `train`** и сохранять внутрь папки `models/<id>/`.
2. **Не трогать общие файлы репозитория:**
   * Не изменять `ml/reference/case01_reference.py`, `src/model_interface.py`, `src/model_registry.py`, `src/evaluate_model.py`, `artifacts/splits.json` и чужие папки в `models/`.
3. **Строгий формат входа и выхода:**
   * Вход `x_mm`: `np.ndarray` формы `(B, 17)`, `float64`, в миллиметрах, в точном порядке `ref.PARAMETER_NAMES`:
     `cavity_l1, cavity_l2, cavity_l3, cavity_l4, cavity_l5, cavity_l6, iris_h01, iris_h12, iris_h23, iris_h34, iris_h45, iris_h49, iris_h56, iris_h58, iris_h67, iris_h211, iris_h310`.
   * Частотная сетка `f_hz`: `np.ndarray` формы `(2001,)`, `float64`, в **герцах** (`12.627912e9 .. 12.832914e9`).
   * Выход `predict_raw`: `np.ndarray` формы `(B, 2001, 2, 2)`, `complex128`, в линейном масштабе (без дБ!).
   * **Обязательно** собирать выход через `ref.assemble_sparams(s11, s21, s22)` (это гарантирует взаимность `S12 == S21`). Ноль `NaN`/`Inf`.
4. **Автономность и зависимости в Docker-сервере:**
   * В `model.py` разрешено импортировать только стандартную библиотеку, модули из своей папки (`from .layers import ...`), `ml.reference.case01_reference`, `src.model_interface` и пакеты рантайма сервера: **`numpy`, `scipy`, `torch` (CPU!), `scikit-learn`, `scikit-rf`**.
   * Веса PyTorch загружать строго с `map_location=self.device` (или `"cpu"` → `.to(self.device)`), чтобы модель обученная на CUDA ноутбука без ошибок запускалась на CPU внутри Docker на ПК-сервере!
   * Все пути к весам и скейлерам внутри `model.py` брать строго относительно `model_dir` (аргумент `load(self, model_dir: Path, device: str = "auto")`).
5. **Численная стабильность:**
   * Модуль при обучении считать как `torch.sqrt(re**2 + im**2 + 1e-12)`.
   * Если используете PyTorch `nn.Module` при инференсе — вызывать `model.eval()` и `with torch.no_grad():`.

---

## 3. Шаблон `models/<id>/model.py`

```python
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device


class Model(BaseSurrogateModel):
    author = "alex"
    model_type = "neural"       # "neural" | "hybrid" | "physics"
    architecture = "MyNet_v1"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        self.device = resolve_device(device)
        # Загрузите веса и препроцессинг из self.model_dir:
        # ckpt = torch.load(self.model_dir / "weights.pt", map_location=self.device, weights_only=True)
        # ...

    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        # x_mm: (B, 17) float64; f_hz: (2001,) float64
        # ...
        return ref.assemble_sparams(s11, s21, s22)
```

---

## 4. Запись метаданных обучения и железа (`train_meta.json`)

В конце `train.py` обязательно сохраняйте `train_meta.json` вызовом единого хелпера (он сам определит CPU/GPU/CUDA ноутбука):

```python
from src.hw_utils import save_train_meta

save_train_meta(
    model_dir,
    model_id="alex_neurocm_v1",
    display_name="Neuro-CM Hybrid v1",
    author="alex",
    model_type="hybrid",          # "neural" | "hybrid" | "physics"
    architecture="MLP + CouplingMatrix29",
    description="Краткое описание архитектуры и функции потерь",
    fold="fold_0",
    seed=42,
    train_time_sec=elapsed_sec,
    n_params=sum(p.numel() for p in net.parameters()),
)
```

---

## 5. Обязательная карточка модели (`MODEL_CARD.md`) и проверка готовности (Definition of Done)

После запуска `src/evaluate_model.py` **обязательно** создайте и заполните `models/<id>/MODEL_CARD.md` по шаблону [models/_template/MODEL_CARD.md](models/_template/MODEL_CARD.md).
В карточке должны быть кратко и структурно описаны:
1. Паспорт (ID, автор, тип, родительская модель, железо, время обучения).
2. Архитектура и препроцессинг (слои, размерности, SVD/физ. слой).
3. Принятые решения и гипотеза (функция потерь, оптимизатор, гиперпараметры, что меняли).
4. Реальные измеренные метрики (`R²`, `magnitude MAE`, SSE, `max σ_max`, полоса, TZ, скорость инференса, вердикт).
5. Выводы для команды и других ИИ-агентов: что сработало, что не сработало, что пробовать дальше.

Проверка готовности (без заполненного `MODEL_CARD.md` публикация через `publish_model.py` и `--verify-only` будут отклонены):

```bash
uv run python src/evaluate_model.py models/<id>
# заполнить models/<id>/MODEL_CARD.md
uv run python src/evaluate_model.py models/<id> --verify-only

# Если работали на ноутбуке — залить папку целиком (вместе с .pt/.npz!) на ПК-сервер:
uv run python scripts/publish_model.py models/<id>
# И отдельно закоммитить исходники + MODEL_CARD.md + JSON в git:
git add models/<id> && git commit -m "Add <id>" && git push
```

> **Почему и через `publish_model.py`, и через `git push`?**
> Файлы весов (`*.pt`) и массивы (`*.npz`, в т.ч. `val_predictions.npz` ~128 МБ, `scaler.npz`, `res_svd.npz`) находятся в `.gitignore`, чтобы не упираться в лимит GitHub 100 МБ.
> `publish_model.py` доставляет все бинарные файлы + код на `hotnoob-pc` по SSH, а `git push` синхронизирует исходники, `MODEL_CARD.md` и JSON между участниками.

Скрипт `evaluate_model.py` прогонит вашу модель как чёрный ящик на `fold_0 val` (`1000` вариантов), проверит контракт `case01_reference.py`, наличие `MODEL_CARD.md`, замерит время инференса и создаст `val_predictions.npz` + `eval_diagnostics.json`.
