"""
Unifica datasets locales en formato YOLO y genera data/processed/dataset.yaml.

Idempotente: ejecutar dos veces produce el mismo resultado.
Lee toda la configuración desde config.yaml — nada hardcodeado.

Uso:
    python pipeline/prepare_dataset.py
    python pipeline/prepare_dataset.py --config config.yaml
    python pipeline/prepare_dataset.py --raw-dir data/raw
"""

import argparse
import hashlib
import logging
import shutil
import sys
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def find_datasets(raw_dir: Path) -> list[Path]:
    """Devuelve subdirectorios de raw_dir que contengan un data.yaml."""
    found = []
    for candidate in sorted(raw_dir.iterdir()):
        if candidate.is_dir() and (candidate / "data.yaml").exists():
            found.append(candidate)
    return found


def load_dataset_yaml(dataset_dir: Path) -> dict:
    with open(dataset_dir / "data.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Detección de formato YOLO (v5/v8/v11 Roboflow)
# ---------------------------------------------------------------------------

def detect_format(dataset_dir: Path, meta: dict) -> str:
    """
    Roboflow puede exportar con distintas estructuras:
      - v5: images/train/, labels/train/
      - v8/v11: train/images/, train/labels/
    Retorna 'v5' o 'v8'.
    """
    if (dataset_dir / "images").exists():
        return "v5"
    for split in SPLITS:
        if (dataset_dir / split / "images").exists():
            return "v8"
    # Fallback: leer rutas del data.yaml
    train_path = meta.get("train", "")
    if "images/train" in train_path or "/images/" in train_path:
        return "v5"
    return "v8"


def get_split_dirs(dataset_dir: Path, fmt: str, split: str) -> tuple[Path, Path]:
    """Retorna (images_dir, labels_dir) para el split dado según formato."""
    if fmt == "v5":
        return (
            dataset_dir / "images" / split,
            dataset_dir / "labels" / split,
        )
    else:  # v8/v11
        return (
            dataset_dir / split / "images",
            dataset_dir / split / "labels",
        )


# ---------------------------------------------------------------------------
# Mapeo de clases
# ---------------------------------------------------------------------------

def build_class_map(meta: dict, cfg: dict) -> dict[int, str | None]:
    """
    Mapea índices del dataset origen a:
      - cfg['class_name'] si es alias de la clase objetivo
      - nombre auxiliar si está en auxiliary_classes
      - None si debe descartarse
    """
    aliases_lower = {a.lower() for a in cfg.get("class_aliases", [])}
    aux_lower = {a.lower() for a in cfg.get("auxiliary_classes", [])}

    source_names: list[str] = meta.get("names", [])
    if isinstance(source_names, dict):
        source_names = [source_names[i] for i in sorted(source_names)]

    class_map: dict[int, str | None] = {}
    for idx, name in enumerate(source_names):
        name_l = name.lower()
        if name_l in aliases_lower:
            class_map[idx] = cfg["class_name"]
        elif name_l in aux_lower:
            class_map[idx] = name
        else:
            class_map[idx] = None  # descartar
    return class_map


def build_output_names(cfg: dict, all_class_maps: list[dict]) -> list[str]:
    """Construye lista final de nombres de clase para dataset.yaml."""
    names = [cfg["class_name"]]
    aux_seen = set()
    for cm in all_class_maps:
        for mapped in cm.values():
            if mapped and mapped != cfg["class_name"] and mapped not in aux_seen:
                names.append(mapped)
                aux_seen.add(mapped)
    return names


# ---------------------------------------------------------------------------
# Hash MD5 para deduplicación
# ---------------------------------------------------------------------------

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Procesamiento por imagen
# ---------------------------------------------------------------------------

def remap_label_file(
    label_src: Path,
    class_map: dict[int, str | None],
    output_names: list[str],
) -> list[str] | None:
    """
    Lee un archivo .txt YOLO y remapea índices de clase.
    Retorna líneas filtradas, o None si todas las líneas son de clases descartadas.
    """
    lines_out = []
    try:
        with open(label_src, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                src_idx = int(parts[0])
                mapped_name = class_map.get(src_idx)
                if mapped_name is None:
                    continue
                dst_idx = output_names.index(mapped_name)
                lines_out.append(f"{dst_idx} {' '.join(parts[1:])}")
    except Exception as e:
        log.warning(f"No se pudo leer {label_src}: {e}")
        return None

    return lines_out if lines_out else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def prepare(config_path: Path) -> None:
    cfg = load_config(config_path)
    project_root = config_path.parent

    raw_dir = project_root / cfg["raw_data_dir"]
    processed_dir = project_root / cfg["processed_data_dir"]

    log.info(f"raw_dir      : {raw_dir}")
    log.info(f"processed_dir: {processed_dir}")
    log.info(f"clase objetivo: {cfg['class_name']}")
    log.info(f"aliases       : {cfg.get('class_aliases', [])}")
    log.info(f"auxiliares    : {cfg.get('auxiliary_classes', [])}")

    # Crear directorios de salida
    for split in SPLITS:
        (processed_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (processed_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    # Descubrir datasets
    datasets = find_datasets(raw_dir)
    if not datasets:
        log.error(f"No se encontraron datasets en {raw_dir}. "
                  "Cada dataset debe tener un data.yaml en su raíz.")
        sys.exit(1)

    log.info(f"\nDatasets encontrados: {len(datasets)}")
    for d in datasets:
        log.info(f"  - {d.name}")

    # Construir mapas de clase por dataset
    all_metas = [load_dataset_yaml(d) for d in datasets]
    all_class_maps = [build_class_map(m, cfg) for m, d in zip(all_metas, datasets)]
    output_names = build_output_names(cfg, all_class_maps)

    log.info(f"\nClases de salida ({len(output_names)}): {output_names}")

    # Estadísticas
    stats: dict[str, dict] = {
        split: {"total": 0, "copied": 0, "skipped_dup": 0, "skipped_corrupt": 0}
        for split in SPLITS
    }
    source_counts: dict[str, dict[str, int]] = {}

    # Hashes ya procesados por split (deduplicación)
    seen_hashes: dict[str, set] = {split: set() for split in SPLITS}

    for ds_dir, meta, class_map in zip(datasets, all_metas, all_class_maps):
        fmt = detect_format(ds_dir, meta)
        log.info(f"\n{'─'*50}")
        log.info(f"Dataset: {ds_dir.name}  (formato {fmt})")

        # Clases detectadas en este dataset
        src_names = meta.get("names", [])
        if isinstance(src_names, dict):
            src_names = [src_names[i] for i in sorted(src_names)]
        mapped_summary = {src_names[i]: class_map.get(i, "DESCARTAR")
                          for i in range(len(src_names))}
        log.info(f"  Mapeo de clases: {mapped_summary}")

        source_counts[ds_dir.name] = {}

        for split in SPLITS:
            img_dir, lbl_dir = get_split_dirs(ds_dir, fmt, split)
            if not img_dir.exists():
                log.info(f"  [{split}] no existe, saltando")
                continue

            images = sorted(
                p for p in img_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
            split_copied = 0

            for img_path in images:
                stats[split]["total"] += 1

                # Verificar imagen no corrupta
                try:
                    from PIL import Image as PILImage
                    with PILImage.open(img_path) as im:
                        im.verify()
                except Exception:
                    log.warning(f"  Imagen corrupta, omitiendo: {img_path.name}")
                    stats[split]["skipped_corrupt"] += 1
                    continue

                # Deduplicación por hash
                h = md5(img_path)
                if h in seen_hashes[split]:
                    stats[split]["skipped_dup"] += 1
                    continue
                seen_hashes[split].add(h)

                # Buscar label correspondiente
                label_src = lbl_dir / img_path.with_suffix(".txt").name

                if label_src.exists():
                    remapped = remap_label_file(label_src, class_map, output_names)
                else:
                    remapped = None

                if remapped is None:
                    # Sin anotaciones válidas para nuestra clase — incluir igualmente
                    # si tiene imagen (puede usarse como background negativo)
                    remapped = []

                # Nombre de destino: {dataset}_{filename} para evitar colisiones
                stem = f"{ds_dir.name}_{img_path.stem}"
                dst_img = processed_dir / split / "images" / (stem + img_path.suffix)
                dst_lbl = processed_dir / split / "labels" / (stem + ".txt")

                shutil.copy2(img_path, dst_img)
                dst_lbl.write_text("\n".join(remapped))

                split_copied += 1
                stats[split]["copied"] += 1

            source_counts[ds_dir.name][split] = split_copied
            log.info(f"  [{split}] {split_copied} imágenes copiadas de {len(images)} encontradas")

    # Generar dataset.yaml
    dataset_yaml_path = processed_dir / "dataset.yaml"
    dataset_yaml = {
        "path": str(processed_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(output_names),
        "names": output_names,
    }
    with open(dataset_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(dataset_yaml, f, default_flow_style=False, allow_unicode=True)

    log.info(f"\nGenerado: {dataset_yaml_path}")

    # Resumen estadístico final
    log.info("\n" + "="*60)
    log.info("RESUMEN ESTADÍSTICO")
    log.info("="*60)

    total_copied = 0
    for split in SPLITS:
        s = stats[split]
        total_copied += s["copied"]
        log.info(
            f"  {split:5s}: {s['copied']:5d} imágenes  "
            f"(duplicados omitidos: {s['skipped_dup']}, "
            f"corruptos: {s['skipped_corrupt']})"
        )

    log.info(f"\n  TOTAL: {total_copied} imágenes")
    log.info(f"\n  Clases ({len(output_names)}): {output_names}")

    log.info("\n  Por fuente:")
    for ds_name, splits in source_counts.items():
        ds_total = sum(splits.values())
        log.info(f"    {ds_name}: {ds_total}  {splits}")

    log.info("\n  dataset.yaml:")
    log.info(f"    path : {dataset_yaml['path']}")
    log.info(f"    nc   : {dataset_yaml['nc']}")
    log.info(f"    names: {dataset_yaml['names']}")
    log.info("="*60)
    log.info("prepare_dataset.py completado exitosamente.")


def main():
    parser = argparse.ArgumentParser(description="Prepara dataset unificado para YOLO11.")
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"),
        help="Ruta al config.yaml (default: config.yaml)",
    )
    args = parser.parse_args()

    if not args.config.exists():
        log.error(f"No se encontró config.yaml en {args.config}")
        sys.exit(1)

    prepare(args.config)


if __name__ == "__main__":
    main()
