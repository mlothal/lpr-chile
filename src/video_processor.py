"""
Procesamiento de video y streams RTSP a 5 FPS con tracking integrado.

Usa model.track() de Ultralytics — NO cv2.VideoCapture para abrir streams.
OpenCV solo para dibujar anotaciones sobre frames.

Uso:
    python src/video_processor.py --source video.mp4 --output-csv out.csv
    python src/video_processor.py --source rtsp://... --mock
"""

import argparse
import csv
import logging
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

_TARGET_FPS     = 5
_DEDUP_GAP_SEC  = 5.0   # misma patente en < 5s = mismo evento


def _draw_detections(frame: np.ndarray, frame_result: dict) -> np.ndarray:
    """Dibuja bboxes y etiquetas sobre el frame."""
    annotated = frame.copy()
    for det in frame_result.get("detections", []):
        bbox = det.get("bbox", [])
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        color = (0, 255, 0) if det.get("type") == "lpr" else (255, 140, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        if det.get("type") == "lpr":
            label = f"{det.get('plate', '')} {det.get('confidence', 0):.2f}"
        else:
            label = f"{det.get('class', '')} {det.get('confidence', 0):.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(annotated, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return annotated


def process_video(
    source: str,
    engine,
    output_csv: str | None = None,
    output_video: str | None = None,
    target_fps: int = _TARGET_FPS,
    camera_id: str = "cam_00",
    max_frames: int | None = None,
) -> list[dict]:
    """
    Procesa video o stream RTSP.

    Para modelos reales: usa model.track() del primer LPRPipeline disponible
    para tracking integrado (BoT-SORT), luego distribuye el frame a todos los
    pipelines.
    Para MockEngine: itera frame por frame y simula detecciones.

    Args:
        source      : path local, URL RTSP, o entero (índice de cámara)
        engine      : AnalyticsEngine o MockEngine
        output_csv  : path CSV de salida (opcional)
        output_video: path video anotado de salida (opcional)
        target_fps  : FPS objetivo de muestreo
        camera_id   : identificador de la cámara
        max_frames  : límite de frames para pruebas

    Returns:
        Lista de frame_results (dicts con timestamp, camera_id, detections)
    """
    from .pipeline import AnalyticsEngine, MockEngine

    log.info(f"Procesando fuente: {source}")
    log.info(f"Engine: {type(engine).__name__} | modelos: {engine.active_models}")

    # Abrir fuente con OpenCV solo para obtener FPS y dimensiones
    cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    if not cap.isOpened():
        log.error(f"No se pudo abrir la fuente: {source}")
        return []

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vid_stride = max(1, round(src_fps / target_fps))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1
    cap.release()

    log.info(f"FPS fuente: {src_fps:.1f} | stride: {vid_stride} | "
             f"resolución: {frame_w}x{frame_h}")

    is_mock = isinstance(engine, MockEngine)

    # Video writer de salida (opcional)
    writer = None
    if output_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            output_video, fourcc, target_fps, (frame_w, frame_h)
        )

    all_results: list[dict] = []
    # Dedup: {plate: last_seen_timestamp}
    plate_last_seen: dict[str, float] = {}
    csv_rows: list[dict] = []

    if is_mock:
        results = _process_mock(
            source, engine, camera_id, vid_stride, target_fps,
            max_frames, writer, all_results, plate_last_seen, csv_rows
        )
    else:
        results = _process_real(
            source, engine, camera_id, vid_stride, target_fps,
            max_frames, writer, all_results, plate_last_seen, csv_rows
        )

    if writer:
        writer.release()

    if output_csv and csv_rows:
        _write_csv(output_csv, csv_rows)

    log.info(f"Frames procesados: {len(all_results)} | "
             f"Detecciones totales: {sum(len(r['detections']) for r in all_results)}")
    return all_results


def _process_mock(
    source, engine, camera_id, vid_stride, target_fps,
    max_frames, writer, all_results, plate_last_seen, csv_rows
):
    cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    frame_idx = 0
    sampled   = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % vid_stride != 0:
            frame_idx += 1
            continue

        timestamp = frame_idx / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        result    = engine.process_frame(frame, frame_idx, timestamp, camera_id)
        all_results.append(result)
        _accumulate_csv(result, csv_rows, plate_last_seen)

        if writer:
            annotated = _draw_detections(frame, result)
            writer.write(annotated)

        sampled   += 1
        frame_idx += 1
        if max_frames and sampled >= max_frames:
            break

    cap.release()
    return all_results


def _process_real(
    source, engine, camera_id, vid_stride, target_fps,
    max_frames, writer, all_results, plate_last_seen, csv_rows
):
    """
    Tracking con Ultralytics model.track().
    Itera el primer modelo disponible para obtener frames trackeados,
    luego corre los demás pipelines sobre el mismo frame.
    """
    from ultralytics import YOLO
    from .pipeline import LPRPipeline, GenericPipeline

    if not engine._pipelines:
        log.warning("Sin pipelines activos — no hay nada que procesar.")
        return all_results

    # Usar el primer pipeline como driver de tracking
    driver = engine._pipelines[0]
    src_fps_cap = cv2.VideoCapture(
        source if isinstance(source, int) else str(source)
    ).get(cv2.CAP_PROP_FPS) or 30.0
    cv2.VideoCapture(source if isinstance(source, int) else str(source)).release()

    sampled = 0
    frame_idx = 0

    for track_result in driver._model.track(
        source=source,
        stream=True,
        persist=True,
        conf=driver.conf,
        iou=driver.iou,
        vid_stride=vid_stride,
        verbose=False,
    ):
        frame = track_result.orig_img
        if frame is None:
            continue

        timestamp = frame_idx * vid_stride / src_fps_cap

        # Driver pipeline
        det_list = driver.process_frame(
            frame, frame_idx, timestamp, track_results=[track_result]
        )

        # Resto de pipelines (predict individual)
        for pipe in engine._pipelines[1:]:
            det_list.extend(pipe.process_frame(frame, frame_idx, timestamp))

        result = {
            "timestamp"   : timestamp,
            "camera_id"   : camera_id,
            "frame_number": frame_idx,
            "detections"  : det_list,
        }
        all_results.append(result)
        _accumulate_csv(result, csv_rows, plate_last_seen)

        if writer:
            annotated = _draw_detections(frame, result)
            writer.write(annotated)

        sampled   += 1
        frame_idx += 1
        if max_frames and sampled >= max_frames:
            break

    return all_results


def _accumulate_csv(result: dict, csv_rows: list, plate_last_seen: dict) -> None:
    ts = result["timestamp"]
    for det in result.get("detections", []):
        if det.get("type") != "lpr":
            continue
        plate = det.get("plate", "")
        if not plate:
            continue
        last = plate_last_seen.get(plate, -_DEDUP_GAP_SEC - 1)
        if ts - last < _DEDUP_GAP_SEC:
            continue
        plate_last_seen[plate] = ts
        csv_rows.append({
            "plate"          : plate,
            "confidence"     : det.get("confidence"),
            "is_valid_format": det.get("is_valid_format"),
            "bbox"           : det.get("bbox"),
            "camera_id"      : result.get("camera_id"),
            "timestamp"      : ts,
            "frame_number"   : det.get("frame_number"),
        })


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    log.info(f"CSV guardado: {out} ({len(rows)} filas)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Procesador de video LPR.")
    parser.add_argument("--source",       required=True, help="Video, RTSP URL o índice cámara")
    parser.add_argument("--output-csv",   default=None,  help="CSV de salida")
    parser.add_argument("--output-video", default=None,  help="Video anotado de salida")
    parser.add_argument("--camera-id",    default="cam_00")
    parser.add_argument("--target-fps",   type=int, default=_TARGET_FPS)
    parser.add_argument("--max-frames",   type=int, default=None)
    parser.add_argument("--mock",         action="store_true", help="Modo simulado")
    parser.add_argument("--mock-models",  nargs="+", default=["license_plate"])
    parser.add_argument("--models-dir",   default="delivery/models")
    args = parser.parse_args()

    from .pipeline import build_engine
    engine = build_engine(
        models_dir=Path(args.models_dir),
        mock=args.mock,
        mock_models=args.mock_models,
    )

    results = process_video(
        source=args.source,
        engine=engine,
        output_csv=args.output_csv,
        output_video=args.output_video,
        target_fps=args.target_fps,
        camera_id=args.camera_id,
        max_frames=args.max_frames,
    )

    total_det = sum(len(r["detections"]) for r in results)
    print(f"\nFrames procesados: {len(results)}")
    print(f"Detecciones totales: {total_det}")
    if results:
        import json
        print("\nÚltimo frame:")
        print(json.dumps(results[-1], indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
