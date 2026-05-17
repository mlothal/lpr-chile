"""
Auto-etiquetado de imágenes sin anotar usando workflow remoto de Roboflow.

Requiere ROBOFLOW_API_KEY en .env

Uso:
    python pipeline/auto_label_roboflow.py \
        --input  data/raw/sin_etiquetar/ \
        --output data/raw/license_plate/ \
        --split  train

El script:
  - Procesa imágenes de --input una por una (rate limit 1 req/s).
  - Convierte las predicciones a formato YOLO (.txt).
  - Guarda imágenes en --output/images/<split>/ y labels en --output/labels/<split>/.
  - Genera --output/data.yaml compatible con prepare_dataset.py.
  - Es idempotente: si el .txt ya existe, salta la imagen.
"""

import argparse
import logging
import os
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RATE_LIMIT_SECONDS = 1.0  # no quemar créditos Roboflow


def get_client():
    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ROBOFLOW_API_KEY no encontrada. "
            "Copiar .env.example a .env y completar la key."
        )
    from inference_sdk import InferenceHTTPClient
    return InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=api_key,
    )


def prediction_to_yolo(pred: dict, img_w: int, img_h: int, class_idx: int) -> str | None:
    """Convierte una predicción Roboflow a línea YOLO normalizada."""
    try:
        x_center = pred["x"] / img_w
        y_center = pred["y"] / img_h
        width    = pred["width"] / img_w
        height   = pred["height"] / img_h
        return f"{class_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
    except (KeyError, ZeroDivisionError):
        return None


def get_image_size(img_path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(img_path) as im:
        return im.size  # (width, height)


def run_workflow(client, img_path: Path, classes: str) -> list[dict]:
    """Llama al workflow de Roboflow y retorna lista de predicciones."""
    result = client.run_workflow(
        workspace_name="matias-llanos",
        workflow_id="general-segmentation-api-2",
        images={"image": str(img_path)},
        parameters={"classes": classes},
        use_cache=True,
    )
    # Roboflow devuelve una lista de resultados por imagen
    if isinstance(result, list) and result:
        predictions = result[0].get("predictions", {}).get("predictions", [])
        return predictions
    return []


def auto_label(
    input_dir: Path,
    output_dir: Path,
    split: str,
    target_class: str,
    roboflow_classes: str,
) -> None:
    images_out = output_dir / "images" / split
    labels_out = output_dir / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    log.info(f"Imágenes encontradas en {input_dir}: {len(images)}")

    client = get_client()

    processed = skipped = errors = 0

    for img_path in images:
        label_dst = labels_out / img_path.with_suffix(".txt").name

        # Idempotente: si ya existe el label, saltar
        if label_dst.exists():
            log.debug(f"Ya procesada, saltando: {img_path.name}")
            skipped += 1
            continue

        try:
            img_w, img_h = get_image_size(img_path)
        except Exception as e:
            log.warning(f"No se pudo leer {img_path.name}: {e}")
            errors += 1
            continue

        try:
            preds = run_workflow(client, img_path, roboflow_classes)
        except Exception as e:
            log.warning(f"Error en workflow para {img_path.name}: {e}")
            errors += 1
            time.sleep(RATE_LIMIT_SECONDS)
            continue

        # Filtrar solo predicciones de la clase objetivo
        target_lower = {c.strip().lower() for c in roboflow_classes.split(",")}
        yolo_lines = []
        for pred in preds:
            pred_class = pred.get("class", "").lower()
            if pred_class in target_lower:
                line = prediction_to_yolo(pred, img_w, img_h, class_idx=0)
                if line:
                    yolo_lines.append(line)

        # Copiar imagen y escribir label
        import shutil
        shutil.copy2(img_path, images_out / img_path.name)
        label_dst.write_text("\n".join(yolo_lines))

        processed += 1
        log.info(
            f"  [{processed}/{len(images)}] {img_path.name} "
            f"→ {len(yolo_lines)} detecciones"
        )

        time.sleep(RATE_LIMIT_SECONDS)

    # Generar data.yaml si no existe
    data_yaml_path = output_dir / "data.yaml"
    if not data_yaml_path.exists():
        data_yaml = {
            "path": str(output_dir.resolve()),
            "train": f"images/{split}",
            "val": f"images/{split}",
            "test": f"images/{split}",
            "nc": 1,
            "names": [target_class],
        }
        with open(data_yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)
        log.info(f"Generado: {data_yaml_path}")

    log.info(f"\nResumen auto-labeling:")
    log.info(f"  Procesadas : {processed}")
    log.info(f"  Ya existían: {skipped}")
    log.info(f"  Errores    : {errors}")
    log.info(f"  Output     : {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Auto-etiquetado con workflow Roboflow.")
    parser.add_argument(
        "--input", type=Path, required=True,
        help="Directorio con imágenes sin etiquetar",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Directorio de destino del dataset anotado",
    )
    parser.add_argument(
        "--split", default="train", choices=["train", "val", "test"],
        help="Split de destino (default: train)",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"),
        help="config.yaml del pipeline (default: config.yaml)",
    )
    parser.add_argument(
        "--roboflow-classes", default="AUTOS, MOTOS, PATENTES",
        help="Clases a pedir al workflow Roboflow",
    )
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"--input no existe: {args.input}")
        raise SystemExit(1)

    # Leer class_name desde config
    target_class = "license_plate"
    if args.config.exists():
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        target_class = cfg.get("class_name", target_class)

    auto_label(
        input_dir=args.input,
        output_dir=args.output,
        split=args.split,
        target_class=target_class,
        roboflow_classes=args.roboflow_classes,
    )


if __name__ == "__main__":
    main()
