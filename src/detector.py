"""
Auto-descubrimiento y carga de modelos desde delivery/models/.

Convención de nombres: <clase>_yolo11<size>.(pt|onnx)
Preferencia: .onnx > .pt para el mismo (clase, size).
Si delivery/models/ está vacío o no existe, no lanza error.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_MODEL_RE = re.compile(r'^(.+)_yolo11([nsmlx])\.(pt|onnx)$')
_LPR_KEY  = "license_plate"


@dataclass
class ModelInfo:
    class_name: str
    size: str
    path: Path
    fmt: str        # 'pt' o 'onnx'
    is_lpr: bool

    def __str__(self) -> str:
        return f"{self.class_name}_yolo11{self.size}.{self.fmt}"


def discover_models(models_dir: Path) -> list[ModelInfo]:
    """
    Escanea models_dir y retorna un ModelInfo por (clase, size),
    prefiriendo .onnx sobre .pt cuando ambos existen.
    Retorna lista vacía si el directorio no existe o está vacío.
    """
    if not models_dir.exists():
        log.warning(f"delivery/models/ no existe: {models_dir}. "
                    "El engine arrancará sin modelos (modo mock disponible).")
        return []

    # Agrupar por (clase, size) → {fmt: path}
    registry: dict[tuple[str, str], dict[str, Path]] = {}
    for f in sorted(models_dir.iterdir()):
        m = _MODEL_RE.match(f.name)
        if not m:
            continue
        class_name, size, fmt = m.group(1), m.group(2), m.group(3)
        key = (class_name, size)
        if key not in registry:
            registry[key] = {}
        registry[key][fmt] = f

    if not registry:
        log.warning(f"No se encontraron modelos en {models_dir}.")
        return []

    models: list[ModelInfo] = []
    for (class_name, size), fmts in sorted(registry.items()):
        # Preferir .onnx; fallback a .pt
        if "onnx" in fmts:
            chosen_fmt, chosen_path = "onnx", fmts["onnx"]
        else:
            chosen_fmt, chosen_path = "pt", fmts["pt"]

        info = ModelInfo(
            class_name=class_name,
            size=size,
            path=chosen_path,
            fmt=chosen_fmt,
            is_lpr=(class_name == _LPR_KEY),
        )
        models.append(info)
        log.info(f"  Modelo registrado: {info}  (is_lpr={info.is_lpr})")

    return models


def load_yolo(model_path: Path):
    """
    Carga un modelo YOLO11 desde .pt o .onnx.
    Retorna el objeto YOLO o lanza ImportError si ultralytics no está instalado.
    task='detect' evita el warning "Unable to automatically guess model task"
    cuando se carga un .onnx sin metadatos de tarea.
    """
    from ultralytics import YOLO
    model = YOLO(str(model_path), task="detect")
    log.info(f"Modelo cargado: {model_path.name}")
    return model
