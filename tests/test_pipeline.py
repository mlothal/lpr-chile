"""
Tests del pipeline de inferencia — MockEngine, AnalyticsEngine vacío, detector.

pytest tests/test_pipeline.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import MockEngine, build_engine, _random_chilean_plate
from src.detector import discover_models, ModelInfo
from src.ocr import validate_chilean_plate


# ---------------------------------------------------------------------------
# MockEngine
# ---------------------------------------------------------------------------

class TestMockEngine:

    def test_process_image_returns_dict(self):
        engine = MockEngine(seed=42)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = engine.process_image(frame)
        assert isinstance(result, dict)
        assert "timestamp" in result
        assert "camera_id" in result
        assert "detections" in result

    def test_detections_have_required_keys(self):
        engine = MockEngine(mock_models=["license_plate"], seed=1)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Forzar detección corriendo varias veces
        results = [engine.process_image(frame) for _ in range(20)]
        lpr_dets = [
            d for r in results for d in r["detections"]
            if d.get("type") == "lpr"
        ]
        assert len(lpr_dets) > 0, "MockEngine debería generar detecciones LPR"
        det = lpr_dets[0]
        for key in ("model", "type", "plate", "confidence", "bbox",
                    "is_valid_format", "raw_ocr_text"):
            assert key in det, f"Falta clave: {key}"

    def test_lpr_plates_are_valid_format(self):
        engine = MockEngine(mock_models=["license_plate"], seed=99)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = [engine.process_image(frame) for _ in range(30)]
        plates = [
            d["plate"] for r in results for d in r["detections"]
            if d.get("type") == "lpr"
        ]
        assert len(plates) > 0
        for p in plates:
            ok, _ = validate_chilean_plate(p)
            assert ok, f"Placa mock inválida: {p}"

    def test_multi_model_mock(self):
        engine = MockEngine(
            mock_models=["license_plate", "ambulancia"],
            seed=7,
        )
        assert set(engine.active_models) == {"license_plate", "ambulancia"}
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = [engine.process_image(frame) for _ in range(30)]
        models_seen = {
            d["model"] for r in results for d in r["detections"]
        }
        assert "license_plate" in models_seen or "ambulancia" in models_seen

    def test_process_frame_returns_frame_number(self):
        engine = MockEngine(seed=3)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = engine.process_frame(frame, frame_number=42, timestamp=1.5)
        assert result["frame_number"] == 42
        assert result["timestamp"] == 1.5

    def test_camera_id_propagated(self):
        engine = MockEngine(seed=5)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = engine.process_image(frame, camera_id="cam_07")
        assert result["camera_id"] == "cam_07"

    def test_bbox_within_bounds(self):
        engine = MockEngine(seed=11)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = [engine.process_image(frame) for _ in range(20)]
        for r in results:
            for det in r["detections"]:
                x1, y1, x2, y2 = det["bbox"]
                assert x1 < x2, "x1 debe ser menor que x2"
                assert y1 < y2, "y1 debe ser menor que y2"
                assert x1 >= 0 and y1 >= 0

    def test_confidence_in_range(self):
        engine = MockEngine(seed=13)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = [engine.process_image(frame) for _ in range(30)]
        for r in results:
            for det in r["detections"]:
                assert 0.0 <= det["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# build_engine — sin modelos disponibles
# ---------------------------------------------------------------------------

class TestBuildEngine:

    def test_mock_flag_returns_mock_engine(self):
        engine = build_engine(mock=True)
        assert isinstance(engine, MockEngine)

    def test_empty_models_dir_no_crash(self, tmp_path):
        empty_dir = tmp_path / "models"
        empty_dir.mkdir()
        engine = build_engine(models_dir=empty_dir, mock=False)
        assert engine.is_empty()

    def test_nonexistent_models_dir_no_crash(self, tmp_path):
        engine = build_engine(models_dir=tmp_path / "no_existe", mock=False)
        assert engine.is_empty()

    def test_empty_engine_process_image_no_crash(self, tmp_path):
        engine = build_engine(models_dir=tmp_path / "no_existe", mock=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = engine.process_image(frame)
        assert result["detections"] == []


# ---------------------------------------------------------------------------
# discover_models — convención de nombres
# ---------------------------------------------------------------------------

class TestDiscoverModels:

    def test_empty_dir_returns_empty(self, tmp_path):
        models = discover_models(tmp_path)
        assert models == []

    def test_nonexistent_dir_returns_empty(self, tmp_path):
        models = discover_models(tmp_path / "nope")
        assert models == []

    def test_detects_pt_file(self, tmp_path):
        (tmp_path / "license_plate_yolo11n.pt").touch()
        models = discover_models(tmp_path)
        assert len(models) == 1
        assert models[0].class_name == "license_plate"
        assert models[0].size == "n"
        assert models[0].fmt == "pt"
        assert models[0].is_lpr is True

    def test_prefers_onnx_over_pt(self, tmp_path):
        (tmp_path / "license_plate_yolo11n.pt").touch()
        (tmp_path / "license_plate_yolo11n.onnx").touch()
        models = discover_models(tmp_path)
        assert len(models) == 1
        assert models[0].fmt == "onnx"

    def test_generic_model_not_lpr(self, tmp_path):
        (tmp_path / "ambulancia_yolo11s.pt").touch()
        models = discover_models(tmp_path)
        assert len(models) == 1
        assert models[0].is_lpr is False
        assert models[0].class_name == "ambulancia"

    def test_multiple_models(self, tmp_path):
        (tmp_path / "license_plate_yolo11n.pt").touch()
        (tmp_path / "ambulancia_yolo11n.pt").touch()
        (tmp_path / "carabineros_yolo11s.onnx").touch()
        models = discover_models(tmp_path)
        assert len(models) == 3
        names = {m.class_name for m in models}
        assert names == {"license_plate", "ambulancia", "carabineros"}

    def test_ignores_files_without_convention(self, tmp_path):
        (tmp_path / "best.pt").touch()
        (tmp_path / "random_file.txt").touch()
        (tmp_path / "license_plate_yolo11n.pt").touch()
        models = discover_models(tmp_path)
        assert len(models) == 1  # solo el que cumple la convención


# ---------------------------------------------------------------------------
# _random_chilean_plate
# ---------------------------------------------------------------------------

def test_random_plates_are_valid():
    for _ in range(100):
        plate = _random_chilean_plate()
        ok, _ = validate_chilean_plate(plate)
        assert ok, f"Placa aleatoria inválida: {plate}"
