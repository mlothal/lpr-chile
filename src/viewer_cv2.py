"""
Viewer OpenCV — testing local rápido sin overhead web.

Usos:
    python src/viewer_cv2.py --source mi_foto.jpg
    python src/viewer_cv2.py --source carpeta_fotos/
    python src/viewer_cv2.py --source video.mp4
    python src/viewer_cv2.py --source rtsp://192.168.1.100/stream
    python src/viewer_cv2.py --source mi_foto.jpg --mock

Controles:
    Imágenes y directorios:
        ESPACIO  = siguiente imagen (en directorio)
        s        = guardar imagen anotada (si --save-annotated)
        q | ESC  = salir
    Video / RTSP:
        q | ESC  = salir
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Permitir ejecución como script desde la raíz del proyecto
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import build_engine, MockEngine
from src.video_processor import _draw_detections

log = logging.getLogger(__name__)

WIN = "LPR Chile — Viewer (q/ESC = salir)"
SUPPORTED_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VID = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Cache de capacidad de imshow (algunas instalaciones de opencv-python
# vienen sin soporte GUI — es el caso de opencv-python-headless).
_IMSHOW_OK: bool | None = None


def _imshow_available() -> bool:
    """Detecta una sola vez si cv2.imshow funciona en este entorno."""
    global _IMSHOW_OK
    if _IMSHOW_OK is not None:
        return _IMSHOW_OK
    try:
        dummy = np.zeros((10, 10, 3), dtype=np.uint8)
        cv2.imshow("__probe__", dummy)
        cv2.waitKey(1)
        cv2.destroyWindow("__probe__")
        _IMSHOW_OK = True
    except Exception:
        _IMSHOW_OK = False
        log.warning(
            "cv2.imshow no disponible en este entorno "
            "(opencv-python-headless instalado o sin soporte GUI). "
            "Las imágenes anotadas se guardarán y abrirán con el visor del sistema."
        )
    return _IMSHOW_OK


def _open_with_system_viewer(path: Path) -> None:
    """Abre la imagen con el visor por defecto del sistema."""
    import os, subprocess
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception as e:
        log.warning(f"No se pudo abrir con visor del sistema: {e}")


def _show_or_save(window_title: str, frame: np.ndarray, fallback_path: Path) -> bool:
    """
    Muestra el frame con cv2.imshow si está disponible.
    Si no, guarda el frame en fallback_path y lo abre con el visor del sistema.
    Retorna True si se usó imshow, False si se hizo fallback.
    """
    if _imshow_available():
        cv2.imshow(window_title, frame)
        return True
    fallback_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(fallback_path), frame)
    log.info(f"Imagen anotada guardada en: {fallback_path}")
    _open_with_system_viewer(fallback_path)
    return False


# ---------------------------------------------------------------------------
# Helpers de anotación / logging
# ---------------------------------------------------------------------------

def _draw_fps_overlay(frame: np.ndarray, fps: float, extra: str = "") -> np.ndarray:
    """Dibuja FPS en la esquina superior izquierda."""
    label = f"FPS: {fps:.1f}"
    if extra:
        label = f"{label}  |  {extra}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (5, 5), (5 + tw + 10, 10 + th + 8), (0, 0, 0), -1)
    cv2.putText(frame, label, (10, 10 + th),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return frame


def _log_detections(result: dict) -> None:
    """Imprime detecciones a stdout."""
    ts = result.get("timestamp", 0)
    fn = result.get("frame_number")
    for det in result.get("detections", []):
        if det.get("type") == "lpr":
            log.info(
                f"[t={ts:.2f}s frame={fn}] "
                f"plate={det.get('plate', '')!r:>10}  "
                f"conf_det={det.get('detection_conf', 0):.3f}  "
                f"conf_ocr={det.get('ocr_conf', 0):.3f}  "
                f"valida={'SI' if det.get('is_valid_format') else 'NO'}  "
                f"raw={det.get('raw_ocr_text', '')!r}"
            )
        else:
            log.info(
                f"[t={ts:.2f}s frame={fn}] "
                f"class={det.get('class', '')}  "
                f"conf={det.get('confidence', 0):.3f}"
            )


def _save_annotated(annotated: np.ndarray, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / name
    cv2.imwrite(str(dst), annotated)
    return dst


# ---------------------------------------------------------------------------
# Modos
# ---------------------------------------------------------------------------

def view_single_image(path: Path, engine, save_dir: Path | None) -> None:
    log.info(f"Imagen: {path}")
    frame = cv2.imread(str(path))
    if frame is None:
        log.error(f"No se pudo leer: {path}")
        return

    t0 = time.perf_counter()
    result = engine.process_image(frame, camera_id="viewer")
    elapsed = time.perf_counter() - t0
    fps = 1.0 / elapsed if elapsed > 0 else 0.0

    annotated = _draw_detections(frame, result)
    extra = f"{len(result['detections'])} det  |  {elapsed*1000:.0f} ms"
    annotated = _draw_fps_overlay(annotated, fps, extra)

    _log_detections(result)

    if save_dir:
        dst = _save_annotated(annotated, save_dir, f"annot_{path.name}")
        log.info(f"Guardado: {dst}")

    # Fallback dir para sistemas sin GUI en cv2
    fallback_dir = save_dir or Path("output")
    fallback_path = fallback_dir / f"annot_{path.name}"

    used_imshow = _show_or_save(WIN, annotated, fallback_path)
    if used_imshow:
        log.info("Tecla para cerrar (q/ESC).")
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and save_dir:
                dst = _save_annotated(annotated, save_dir, f"annot_{path.name}")
                log.info(f"Guardado: {dst}")
        cv2.destroyAllWindows()


def view_image_dir(directory: Path, engine, save_dir: Path | None) -> None:
    images = sorted(p for p in directory.iterdir() if p.suffix.lower() in SUPPORTED_IMG)
    if not images:
        log.error(f"Sin imágenes en {directory}")
        return

    log.info(f"Directorio: {directory}  ({len(images)} imágenes)")

    has_gui = _imshow_available()
    if has_gui:
        log.info("Controles: ESPACIO=siguiente | s=guardar | q/ESC=salir")
    else:
        log.info("Sin GUI — guardando todas las imágenes anotadas en disco.")

    fallback_dir = save_dir or Path("output")

    idx = 0
    while 0 <= idx < len(images):
        path = images[idx]
        frame = cv2.imread(str(path))
        if frame is None:
            log.warning(f"Saltando, no se puede leer: {path.name}")
            idx += 1
            continue

        t0 = time.perf_counter()
        result = engine.process_image(frame, camera_id="viewer")
        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0.0

        annotated = _draw_detections(frame, result)
        extra = f"[{idx+1}/{len(images)}] {path.name}  |  {len(result['detections'])} det  |  {elapsed*1000:.0f}ms"
        annotated = _draw_fps_overlay(annotated, fps, extra)

        _log_detections(result)

        if not has_gui:
            # Sin GUI: guardar todas y avanzar
            _save_annotated(annotated, fallback_dir, f"annot_{path.name}")
            idx += 1
            continue

        cv2.imshow(WIN, annotated)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord("s") and save_dir:
            dst = _save_annotated(annotated, save_dir, f"annot_{path.name}")
            log.info(f"Guardado: {dst}")
        else:  # ESPACIO o cualquier otra tecla → siguiente
            idx += 1

    if has_gui:
        cv2.destroyAllWindows()
    else:
        log.info(f"Resultados guardados en: {fallback_dir}")


def view_video(source: str, engine, save_dir: Path | None) -> None:
    """
    Lee video o RTSP frame por frame. Si no hay GUI, escribe video anotado al disco.
    """
    log.info(f"Video/Stream: {source}")
    has_gui = _imshow_available()
    if has_gui:
        log.info("Controles: q/ESC=salir")
    else:
        log.info("Sin GUI — escribiendo video anotado al disco.")

    save_dir_existed = save_dir is not None
    saved_count = 0

    cap = cv2.VideoCapture(source if not str(source).isdigit() else int(source))
    if not cap.isOpened():
        log.error(f"No se pudo abrir: {source}")
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    target_fps = 5
    vid_stride = max(1, round(src_fps / target_fps))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log.info(f"FPS fuente: {src_fps:.1f}  |  stride: {vid_stride}  |  target: {target_fps} FPS")

    # Writer de video anotado (siempre que estemos sin GUI o tengamos save_dir)
    writer = None
    if not has_gui or save_dir_existed:
        out_dir = save_dir or Path("output")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_video = out_dir / "annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video), fourcc, target_fps, (frame_w, frame_h))
        log.info(f"Video anotado se guardará en: {out_video}")

    frame_idx = 0
    proc_idx = 0
    smoothed_fps = 0.0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % vid_stride != 0:
                frame_idx += 1
                continue

            timestamp = frame_idx / src_fps
            t0 = time.perf_counter()
            result = engine.process_frame(frame, frame_idx, timestamp, "viewer")
            elapsed = time.perf_counter() - t0
            inst_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            smoothed_fps = inst_fps if smoothed_fps == 0 else 0.8 * smoothed_fps + 0.2 * inst_fps

            annotated = _draw_detections(frame, result)
            extra = f"frame={frame_idx}  |  {len(result['detections'])} det  |  {elapsed*1000:.0f}ms"
            annotated = _draw_fps_overlay(annotated, smoothed_fps, extra)

            _log_detections(result)

            if writer is not None:
                writer.write(annotated)

            if save_dir_existed and result["detections"]:
                _save_annotated(annotated, save_dir, f"frame_{frame_idx:06d}.jpg")
                saved_count += 1

            if has_gui:
                cv2.imshow(WIN, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            proc_idx += 1
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if has_gui:
            cv2.destroyAllWindows()

    log.info(f"Procesados: {proc_idx} frames  |  Frames con detecciones guardados: {saved_count}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def detect_source_type(source: str) -> str:
    """Devuelve: 'image', 'dir', 'video', 'rtsp', 'webcam'."""
    s = str(source)
    if s.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return "rtsp"
    if s.isdigit():
        return "webcam"
    p = Path(s)
    if not p.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo o directorio: {source}\n"
            f"Verificá la ruta. Para RTSP usar prefijo 'rtsp://...'"
        )
    if p.is_dir():
        return "dir"
    if p.suffix.lower() in SUPPORTED_VID:
        return "video"
    if p.suffix.lower() in SUPPORTED_IMG:
        return "image"
    raise ValueError(f"Formato no soportado: {source}")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Viewer OpenCV para LPR Chile")
    parser.add_argument("--source",          required=True,
                        help="Imagen, directorio, video, RTSP URL, o índice de cámara")
    parser.add_argument("--conf",            type=float, default=0.45,
                        help="Confidence threshold de detección (default: 0.45)")
    parser.add_argument("--models-dir",      default="delivery/models",
                        help="Directorio de modelos (default: delivery/models)")
    parser.add_argument("--mock",            action="store_true",
                        help="Modo simulado (sin modelos reales)")
    parser.add_argument("--mock-models",     nargs="+", default=["license_plate"],
                        help="Modelos a simular en modo mock")
    parser.add_argument("--save-annotated",  default=None,
                        help="Directorio para guardar imágenes anotadas (opcional)")
    args = parser.parse_args()

    save_dir = Path(args.save_annotated) if args.save_annotated else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        log.info(f"Guardado de anotaciones en: {save_dir}")

    log.info("Inicializando engine...")
    engine = build_engine(
        models_dir=Path(args.models_dir),
        mock=args.mock,
        mock_models=args.mock_models,
        conf=args.conf,
    )
    log.info(f"Engine listo: {type(engine).__name__}  |  modelos: {engine.active_models}")

    if not isinstance(engine, MockEngine) and engine.is_empty():
        log.error("No hay modelos cargados. Usá --mock o copiá modelos a delivery/models/.")
        sys.exit(1)

    src_type = detect_source_type(args.source)
    log.info(f"Tipo de fuente detectado: {src_type}")

    if src_type == "image":
        view_single_image(Path(args.source), engine, save_dir)
    elif src_type == "dir":
        view_image_dir(Path(args.source), engine, save_dir)
    elif src_type in ("video", "rtsp", "webcam"):
        view_video(args.source, engine, save_dir)
    else:
        log.error(f"Fuente no soportada: {args.source}")
        sys.exit(1)


if __name__ == "__main__":
    main()
