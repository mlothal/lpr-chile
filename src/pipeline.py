"""
Motor central de inferencia multi-modelo.

LPRPipeline     — detección + OCR + validación formato chileno
GenericPipeline — detección pura (ambulancia, Carabineros, etc.)
AnalyticsEngine — auto-descubrimiento, carga y orquestación de pipelines
MockEngine      — detecciones simuladas para probar sin modelos reales
"""

import logging
import random
import re
import string
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import ModelInfo, discover_models, load_yolo
from .ocr import PlateReader, validate_chilean_plate

log = logging.getLogger(__name__)

_DEFAULT_CONF  = 0.45
_DEFAULT_IOU   = 0.45
_FORMAT_BONUS  = 1.0
_FORMAT_PENALTY = 0.5


# ---------------------------------------------------------------------------
# LPRPipeline
# ---------------------------------------------------------------------------

class LPRPipeline:
    """Detección de patentes chilenas con OCR integrado."""

    def __init__(
        self,
        info: ModelInfo,
        conf: float = _DEFAULT_CONF,
        iou:  float = _DEFAULT_IOU,
        ocr_min_crop: int = 100,
    ):
        self.info      = info
        self.conf      = conf
        self.iou       = iou
        self._model    = load_yolo(info.path)
        self._ocr      = PlateReader(min_crop_size=ocr_min_crop)
        log.info(f"LPRPipeline listo: {info}")

    def _crop(self, frame: np.ndarray, bbox: list[int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        return frame[y1:y2, x1:x2]

    def _to_detection(
        self,
        frame: np.ndarray,
        box,
        frame_number: int | None,
        timestamp: float | None,
    ) -> dict:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        det_conf = float(box.conf[0])
        track_id = int(box.id[0]) if box.id is not None else None

        crop = self._crop(frame, [x1, y1, x2, y2])
        raw_text, ocr_conf = self._ocr.read(crop) if crop.size > 0 else ("", 0.0)
        valid, plate_clean = validate_chilean_plate(raw_text)

        format_factor = _FORMAT_BONUS if valid else _FORMAT_PENALTY
        final_conf = round(det_conf * (ocr_conf if ocr_conf > 0 else 1.0) * format_factor, 4)

        return {
            "model"          : self.info.class_name,
            "type"           : "lpr",
            "plate"          : plate_clean or raw_text,
            "confidence"     : final_conf,
            "detection_conf" : round(det_conf, 4),
            "ocr_conf"       : round(ocr_conf, 4),
            "bbox"           : [x1, y1, x2, y2],
            "is_valid_format": valid,
            "raw_ocr_text"   : raw_text,
            "track_id"       : track_id,
            "frame_number"   : frame_number,
            "timestamp"      : timestamp,
        }

    def process_image(self, frame: np.ndarray) -> list[dict]:
        results = self._model.predict(
            frame, conf=self.conf, iou=self.iou, verbose=False
        )
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append(self._to_detection(frame, box, None, None))
        return detections

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp: float,
        track_results=None,
    ) -> list[dict]:
        """Para video: recibe resultados de track() ya procesados."""
        if track_results is None:
            return self.process_image(frame)
        detections = []
        for r in track_results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                detections.append(self._to_detection(frame, box, frame_number, timestamp))
        return detections


# ---------------------------------------------------------------------------
# GenericPipeline
# ---------------------------------------------------------------------------

class GenericPipeline:
    """Detección genérica sin OCR — ambulancia, Carabineros, etc."""

    def __init__(
        self,
        info: ModelInfo,
        conf: float = _DEFAULT_CONF,
        iou:  float = _DEFAULT_IOU,
    ):
        self.info   = info
        self.conf   = conf
        self.iou    = iou
        self._model = load_yolo(info.path)
        log.info(f"GenericPipeline listo: {info}")

    def _to_detection(self, box, frame_number, timestamp) -> dict:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        det_conf = float(box.conf[0])
        track_id = int(box.id[0]) if box.id is not None else None
        class_id = int(box.cls[0]) if box.cls is not None else 0

        return {
            "model"       : self.info.class_name,
            "type"        : "generic",
            "class"       : self.info.class_name,
            "class_id"    : class_id,
            "confidence"  : round(det_conf, 4),
            "bbox"        : [x1, y1, x2, y2],
            "track_id"    : track_id,
            "frame_number": frame_number,
            "timestamp"   : timestamp,
        }

    def process_image(self, frame: np.ndarray) -> list[dict]:
        results = self._model.predict(
            frame, conf=self.conf, iou=self.iou, verbose=False
        )
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append(self._to_detection(box, None, None))
        return detections

    def process_frame(self, frame, frame_number, timestamp, track_results=None) -> list[dict]:
        if track_results is None:
            return self.process_image(frame)
        detections = []
        for r in track_results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                detections.append(self._to_detection(box, frame_number, timestamp))
        return detections


# ---------------------------------------------------------------------------
# AnalyticsEngine
# ---------------------------------------------------------------------------

class AnalyticsEngine:
    """
    Orquestador multi-modelo.

    Auto-descubre modelos en delivery/models/ y crea el pipeline correcto
    para cada uno. Si no hay modelos, arranca vacío sin error.
    """

    def __init__(
        self,
        models_dir: Path | None = None,
        conf: float = _DEFAULT_CONF,
        iou:  float = _DEFAULT_IOU,
        ocr_min_crop: int = 100,
    ):
        if models_dir is None:
            models_dir = Path("delivery/models")

        self.models_dir = models_dir
        self.conf       = conf
        self.iou        = iou
        self._pipelines: list[LPRPipeline | GenericPipeline] = []

        self._load_pipelines(ocr_min_crop)

    def _load_pipelines(self, ocr_min_crop: int) -> None:
        log.info(f"Escaneando modelos en: {self.models_dir}")
        model_list = discover_models(self.models_dir)

        if not model_list:
            log.warning("Sin modelos disponibles. El engine corre vacío.")
            return

        for info in model_list:
            try:
                if info.is_lpr:
                    pipe = LPRPipeline(info, self.conf, self.iou, ocr_min_crop)
                else:
                    pipe = GenericPipeline(info, self.conf, self.iou)
                self._pipelines.append(pipe)
            except Exception as e:
                log.error(f"No se pudo cargar {info}: {e}")

        log.info(f"Pipelines activos: {len(self._pipelines)}")

    @property
    def active_models(self) -> list[str]:
        return [p.info.class_name for p in self._pipelines]

    def is_empty(self) -> bool:
        return len(self._pipelines) == 0

    def process_image(
        self,
        frame: np.ndarray,
        camera_id: str = "cam_00",
    ) -> dict:
        """Procesa una imagen sola. Retorna JSON unificado."""
        detections = []
        for pipe in self._pipelines:
            detections.extend(pipe.process_image(frame))
        return {
            "timestamp"   : time.time(),
            "camera_id"   : camera_id,
            "frame_number": None,
            "detections"  : detections,
        }

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp: float,
        camera_id: str = "cam_00",
        track_results_by_model: dict | None = None,
    ) -> dict:
        """
        Procesa un frame de video.
        track_results_by_model: {class_name: ultralytics_results} pre-calculados.
        Si es None, cada pipeline corre predict() individualmente.
        """
        detections = []
        for pipe in self._pipelines:
            tr = (track_results_by_model or {}).get(pipe.info.class_name)
            detections.extend(pipe.process_frame(frame, frame_number, timestamp, tr))
        return {
            "timestamp"   : timestamp,
            "camera_id"   : camera_id,
            "frame_number": frame_number,
            "detections"  : detections,
        }


# ---------------------------------------------------------------------------
# MockEngine — detecciones simuladas para probar sin modelos reales
# ---------------------------------------------------------------------------

def _random_chilean_plate() -> str:
    """Genera una patente chilena válida aleatoria."""
    if random.random() < 0.8:
        # Moderna: 4 letras + 2 dígitos
        letters = "".join(random.choices(string.ascii_uppercase, k=4))
        digits  = "".join(random.choices(string.digits, k=2))
        return letters + digits
    else:
        # Legacy: 2 letras + 4 dígitos
        letters = "".join(random.choices(string.ascii_uppercase, k=2))
        digits  = "".join(random.choices(string.digits, k=4))
        return letters + digits


def _random_bbox(img_w: int = 640, img_h: int = 480) -> list[int]:
    x1 = random.randint(50, img_w - 150)
    y1 = random.randint(50, img_h - 80)
    x2 = x1 + random.randint(80, 200)
    y2 = y1 + random.randint(30, 60)
    return [x1, y1, min(x2, img_w), min(y2, img_h)]


class MockEngine:
    """
    Motor simulado para pruebas sin modelos entrenados.

    Genera detecciones realistas con patentes chilenas válidas,
    confidencias en rangos plausibles, bboxes aleatorios.

    Uso:
        engine = MockEngine(mock_models=["license_plate", "ambulancia"])
        result = engine.process_image(frame)
    """

    _GENERIC_CLASSES = [
        "ambulancia", "carabineros", "bus_escolar",
        "camion_basura", "inspector_municipal",
    ]

    def __init__(
        self,
        mock_models: list[str] | None = None,
        detections_per_model: int = 1,
        seed: int | None = None,
    ):
        if seed is not None:
            random.seed(seed)

        self.mock_models = mock_models or ["license_plate"]
        self.detections_per_model = detections_per_model
        log.info(f"MockEngine activo — modelos simulados: {self.mock_models}")

    @property
    def active_models(self) -> list[str]:
        return self.mock_models

    def is_empty(self) -> bool:
        return False

    def _make_lpr_detection(self, frame_number, timestamp) -> dict:
        plate = _random_chilean_plate()
        det_conf = round(random.uniform(0.70, 0.97), 4)
        ocr_conf = round(random.uniform(0.75, 0.99), 4)
        return {
            "model"          : "license_plate",
            "type"           : "lpr",
            "plate"          : plate,
            "confidence"     : round(det_conf * ocr_conf, 4),
            "detection_conf" : det_conf,
            "ocr_conf"       : ocr_conf,
            "bbox"           : _random_bbox(),
            "is_valid_format": True,
            "raw_ocr_text"   : plate,
            "track_id"       : random.randint(1, 20),
            "frame_number"   : frame_number,
            "timestamp"      : timestamp,
        }

    def _make_generic_detection(self, class_name, frame_number, timestamp) -> dict:
        return {
            "model"       : class_name,
            "type"        : "generic",
            "class"       : class_name,
            "class_id"    : 0,
            "confidence"  : round(random.uniform(0.65, 0.96), 4),
            "bbox"        : _random_bbox(),
            "track_id"    : random.randint(1, 20),
            "frame_number": frame_number,
            "timestamp"   : timestamp,
        }

    def _build_result(self, frame_number, timestamp, camera_id) -> dict:
        detections = []
        for model_name in self.mock_models:
            # Probabilidad de detección por frame: 70%
            if random.random() > 0.30:
                for _ in range(self.detections_per_model):
                    if model_name == "license_plate":
                        detections.append(self._make_lpr_detection(frame_number, timestamp))
                    else:
                        detections.append(self._make_generic_detection(
                            model_name, frame_number, timestamp
                        ))
        return {
            "timestamp"   : timestamp,
            "camera_id"   : camera_id,
            "frame_number": frame_number,
            "detections"  : detections,
        }

    def process_image(self, frame: np.ndarray, camera_id: str = "cam_00") -> dict:
        return self._build_result(None, time.time(), camera_id)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp: float,
        camera_id: str = "cam_00",
        **_,
    ) -> dict:
        return self._build_result(frame_number, timestamp, camera_id)


# ---------------------------------------------------------------------------
# Factory — devuelve el engine correcto según contexto
# ---------------------------------------------------------------------------

def build_engine(
    models_dir: Path | None = None,
    mock: bool = False,
    mock_models: list[str] | None = None,
    conf: float = _DEFAULT_CONF,
    iou:  float = _DEFAULT_IOU,
) -> AnalyticsEngine | MockEngine:
    """
    Devuelve MockEngine si mock=True, o AnalyticsEngine con los modelos disponibles.
    Si AnalyticsEngine queda vacío (sin modelos), avisa pero no falla.
    """
    if mock:
        return MockEngine(mock_models=mock_models or ["license_plate"])

    engine = AnalyticsEngine(models_dir=models_dir, conf=conf, iou=iou)
    if engine.is_empty():
        log.warning(
            "No hay modelos en delivery/models/. "
            "Usá --mock para correr en modo simulado, "
            "o copiá los .pt/.onnx entrenados a delivery/models/."
        )
    return engine
