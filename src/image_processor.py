"""
Procesamiento de imágenes sueltas o batch desde un directorio.

Uso:
    python src/image_processor.py --source foto.jpg --mock
    python src/image_processor.py --source data/fotos/ --output-csv resultados.csv
"""

import argparse
import csv
import logging
from pathlib import Path

import cv2

log = logging.getLogger(__name__)

_SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def process_image(
    source: str | Path,
    engine,
    camera_id: str = "cam_00",
) -> dict:
    """
    Procesa una imagen y retorna el JSON unificado de detecciones.
    """
    frame = cv2.imread(str(source))
    if frame is None:
        log.error(f"No se pudo leer la imagen: {source}")
        return {"error": f"No se pudo leer: {source}", "detections": []}
    return engine.process_image(frame, camera_id=camera_id)


def process_batch(
    source_dir: str | Path,
    engine,
    output_csv: str | None = None,
    camera_id: str = "cam_00",
) -> list[dict]:
    """
    Procesa todas las imágenes de un directorio.

    Args:
        source_dir : directorio con imágenes
        engine     : AnalyticsEngine o MockEngine
        output_csv : path CSV de salida (opcional)
        camera_id  : identificador de cámara

    Returns:
        Lista de resultados por imagen
    """
    source_dir = Path(source_dir)
    images = sorted(
        p for p in source_dir.iterdir()
        if p.suffix.lower() in _SUPPORTED_EXTS
    )
    if not images:
        log.warning(f"No se encontraron imágenes en {source_dir}")
        return []

    log.info(f"Procesando {len(images)} imágenes de {source_dir}")
    results = []
    csv_rows = []

    for i, img_path in enumerate(images, 1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            log.warning(f"  [{i}/{len(images)}] No se pudo leer: {img_path.name}")
            continue

        result = engine.process_image(frame, camera_id=camera_id)
        result["source"] = str(img_path)
        results.append(result)

        n_det = len(result.get("detections", []))
        log.info(f"  [{i}/{len(images)}] {img_path.name} → {n_det} detecciones")

        # Filas CSV: una por detección
        for det in result.get("detections", []):
            row = {
                "image"      : img_path.name,
                "camera_id"  : camera_id,
                "model"      : det.get("model"),
                "type"       : det.get("type"),
                "confidence" : det.get("confidence"),
                "bbox"       : det.get("bbox"),
            }
            if det.get("type") == "lpr":
                row["plate"]           = det.get("plate")
                row["is_valid_format"] = det.get("is_valid_format")
                row["raw_ocr_text"]    = det.get("raw_ocr_text")
            else:
                row["class"]           = det.get("class")
            csv_rows.append(row)

    log.info(f"Total: {len(results)} imágenes procesadas, "
             f"{len(csv_rows)} detecciones")

    if output_csv and csv_rows:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        log.info(f"CSV guardado: {out}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Procesador de imágenes LPR.")
    parser.add_argument("--source",     required=True, help="Imagen o directorio")
    parser.add_argument("--output-csv", default=None,  help="CSV de salida")
    parser.add_argument("--camera-id",  default="cam_00")
    parser.add_argument("--mock",       action="store_true", help="Modo simulado")
    parser.add_argument("--mock-models", nargs="+", default=["license_plate"])
    parser.add_argument("--models-dir", default="delivery/models")
    args = parser.parse_args()

    from .pipeline import build_engine
    engine = build_engine(
        models_dir=Path(args.models_dir),
        mock=args.mock,
        mock_models=args.mock_models,
    )

    import json
    source = Path(args.source)

    if source.is_dir():
        results = process_batch(source, engine, args.output_csv, args.camera_id)
        print(f"\n{len(results)} imágenes procesadas.")
    else:
        result = process_image(source, engine, args.camera_id)
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
