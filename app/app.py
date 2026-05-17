"""
Demo Gradio — Pipeline LPR Chile / Analytics Engine

Tab Imagen : upload → imagen anotada + tabla de patentes + JSON
Tab Video  : upload → video anotado + tabla con timestamps + JSON resumen

Selector de modelos activos: muestra los disponibles en delivery/models/.
Si no hay modelos, activa modo simulado automáticamente con aviso.

Uso:
    python app/app.py
    python app/app.py --mock
    python app/app.py --port 7861
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Asegurar que src/ sea importable desde cualquier directorio
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import build_engine, MockEngine
from src.detector import discover_models
from src.video_processor import process_video, _draw_detections

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

MODELS_DIR    = ROOT / "delivery" / "models"
_MOCK_LABEL   = "🎭 Simulado (sin modelo real)"
_NO_MODEL_MSG = (
    "⚠️ No se encontraron modelos en delivery/models/. "
    "Activando modo simulado automáticamente.\n"
    "Para usar modelos reales: copiar los .pt/.onnx entrenados a delivery/models/."
)


# ---------------------------------------------------------------------------
# Helpers de UI
# ---------------------------------------------------------------------------

def _scan_model_choices() -> list[str]:
    """Devuelve lista de modelos disponibles para el selector."""
    models = discover_models(MODELS_DIR)
    choices = [f"{m.class_name} · yolo11{m.size} · {m.fmt}" for m in models]
    choices.append(_MOCK_LABEL)
    return choices


def _build_engine_from_selection(selection: list[str] | str):
    """Construye el engine apropiado según la selección del usuario."""
    if not selection:
        return build_engine(mock=True)

    sel = selection if isinstance(selection, list) else [selection]

    if all(s == _MOCK_LABEL for s in sel):
        return build_engine(mock=True)

    # Filtrar modelos reales seleccionados
    real = [s for s in sel if s != _MOCK_LABEL]
    if not real:
        return build_engine(mock=True)

    # Por simplicidad, el engine auto-descubre y carga todo lo disponible.
    # La selección actúa como filtro informativo (el engine carga todos los .pt/.onnx).
    engine = build_engine(models_dir=MODELS_DIR, mock=False)
    if engine.is_empty():
        return build_engine(mock=True)
    return engine


def _detections_to_rows(detections: list[dict]) -> list[dict]:
    """Convierte lista de detecciones a filas para el DataFrame de Gradio."""
    rows = []
    for det in detections:
        if det.get("type") == "lpr":
            rows.append({
                "Modelo"      : det.get("model", ""),
                "Patente"     : det.get("plate", ""),
                "Válida"      : "✓" if det.get("is_valid_format") else "✗",
                "Confianza"   : f"{det.get('confidence', 0):.3f}",
                "Det. conf"   : f"{det.get('detection_conf', 0):.3f}",
                "OCR conf"    : f"{det.get('ocr_conf', 0):.3f}",
                "OCR raw"     : det.get("raw_ocr_text", ""),
                "BBox"        : str(det.get("bbox", [])),
                "Track ID"    : det.get("track_id", ""),
            })
        else:
            rows.append({
                "Modelo"      : det.get("model", ""),
                "Patente"     : f"[{det.get('class', '')}]",
                "Válida"      : "—",
                "Confianza"   : f"{det.get('confidence', 0):.3f}",
                "Det. conf"   : f"{det.get('confidence', 0):.3f}",
                "OCR conf"    : "—",
                "OCR raw"     : "—",
                "BBox"        : str(det.get("bbox", [])),
                "Track ID"    : det.get("track_id", ""),
            })
    return rows


def _annotate_image(frame: np.ndarray, result: dict) -> np.ndarray:
    """Dibuja detecciones sobre el frame y retorna BGR."""
    return _draw_detections(frame, result)


# ---------------------------------------------------------------------------
# Handlers de tabs
# ---------------------------------------------------------------------------

def handle_image(image_path, model_selection, progress=None):
    """
    Procesa imagen subida por el usuario.
    Retorna: (imagen_anotada_path, tabla_rows, json_str, status_msg)
    """
    import gradio as gr

    if image_path is None:
        return None, [], "{}", "Subí una imagen para comenzar."

    engine = _build_engine_from_selection(model_selection)
    is_mock = isinstance(engine, MockEngine)
    status = "🎭 Modo simulado" if is_mock else f"✅ Modelos: {engine.active_models}"

    frame = cv2.imread(str(image_path))
    if frame is None:
        return None, [], "{}", "❌ No se pudo leer la imagen."

    result = engine.process_image(frame, camera_id="demo_image")
    annotated = _annotate_image(frame, result)

    # Guardar imagen anotada en tmp
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(tmp.name, annotated)

    rows = _detections_to_rows(result.get("detections", []))
    json_str = json.dumps(result, indent=2, ensure_ascii=False, default=str)

    n_det = len(result.get("detections", []))
    status_msg = f"{status} | {n_det} detección(es)"

    return tmp.name, rows, json_str, status_msg


def handle_video(video_path, model_selection, target_fps, progress=None):
    """
    Procesa video subido por el usuario.
    Retorna: (video_anotado_path, tabla_rows, json_resumen, status_msg)
    """
    import gradio as gr

    if video_path is None:
        return None, [], "{}", "Subí un video para comenzar."

    engine = _build_engine_from_selection(model_selection)
    is_mock = isinstance(engine, MockEngine)
    status = "🎭 Modo simulado" if is_mock else f"✅ Modelos: {engine.active_models}"

    # Output de video anotado
    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_video.close()

    # Output CSV temporal
    tmp_csv = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    tmp_csv.close()

    results = process_video(
        source=str(video_path),
        engine=engine,
        output_csv=tmp_csv.name,
        output_video=tmp_video.name,
        target_fps=int(target_fps),
        camera_id="demo_video",
        max_frames=None,
    )

    # Tabla: una fila por detección en todos los frames
    all_dets = []
    for r in results:
        ts = r.get("timestamp", 0)
        fn = r.get("frame_number", "")
        for det in r.get("detections", []):
            row = {
                "Frame"     : fn,
                "Timestamp" : f"{ts:.2f}s",
                "Modelo"    : det.get("model", ""),
                "Patente"   : det.get("plate", det.get("class", "")),
                "Válida"    : "✓" if det.get("is_valid_format") else (
                                "—" if det.get("type") != "lpr" else "✗"
                              ),
                "Confianza" : f"{det.get('confidence', 0):.3f}",
                "Det. conf" : f"{det.get('detection_conf', det.get('confidence', 0)):.3f}",
                "OCR conf"  : f"{det.get('ocr_conf', 0):.3f}" if det.get("type") == "lpr" else "—",
                "Track ID"  : det.get("track_id", ""),
                "BBox"      : str(det.get("bbox", [])),
            }
            all_dets.append(row)

    # Resumen JSON
    total_det = len(all_dets)
    unique_plates = list({
        d["Patente"] for d in all_dets
        if d.get("Modelo") == "license_plate" and d.get("Válida") == "✓"
    })
    summary = {
        "frames_procesados": len(results),
        "detecciones_total": total_det,
        "patentes_unicas"  : unique_plates,
        "modelos_activos"  : engine.active_models,
        "modo_simulado"    : is_mock,
    }
    json_str = json.dumps(summary, indent=2, ensure_ascii=False)

    status_msg = (
        f"{status} | {len(results)} frames | "
        f"{total_det} detecciones | {len(unique_plates)} patentes únicas"
    )

    # Verificar que el video de salida existe y tiene contenido
    out_video = tmp_video.name if Path(tmp_video.name).stat().st_size > 0 else None

    return out_video, all_dets, json_str, status_msg


# ---------------------------------------------------------------------------
# Construcción de la interfaz
# ---------------------------------------------------------------------------

def build_ui(force_mock: bool = False) -> "gr.Blocks":
    import gradio as gr

    # Verificar modelos disponibles
    model_choices = _scan_model_choices()
    has_real_models = any(c != _MOCK_LABEL for c in model_choices)
    default_selection = [_MOCK_LABEL] if (force_mock or not has_real_models) else [model_choices[0]]
    warning_msg = _NO_MODEL_MSG if not has_real_models else ""

    with gr.Blocks(title="LPR Chile — Analytics Engine", theme=gr.themes.Soft()) as demo:

        gr.Markdown("# 🚗 LPR Chile — Analytics Engine")
        gr.Markdown(
            "Demo del pipeline de detección de patentes chilenas.\n"
            "Soporta múltiples modelos simultáneos (LPR, ambulancia, Carabineros, etc.)"
        )

        if warning_msg:
            gr.Markdown(f"> {warning_msg}")

        # ── Selector global de modelos ──────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=3):
                model_selector = gr.CheckboxGroup(
                    choices=model_choices,
                    value=default_selection,
                    label="Modelos activos",
                    info="Seleccioná los modelos a correr. "
                         "Podés activar varios simultáneamente.",
                )
            with gr.Column(scale=1):
                status_box = gr.Textbox(
                    label="Estado del engine",
                    value="Seleccioná modelos y procesá una imagen o video.",
                    interactive=False,
                    lines=2,
                )

        # ── Tabs ────────────────────────────────────────────────────────────
        with gr.Tabs():

            # ── Tab Imagen ─────────────────────────────────────────────────
            with gr.Tab("📷 Imagen"):
                with gr.Row():
                    with gr.Column():
                        img_input = gr.Image(
                            type="filepath",
                            label="Subir imagen",
                            sources=["upload", "clipboard"],
                        )
                        img_btn = gr.Button("🔍 Detectar", variant="primary")
                    with gr.Column():
                        img_output = gr.Image(
                            label="Imagen anotada",
                            type="filepath",
                        )

                img_table = gr.Dataframe(
                    headers=["Modelo", "Patente", "Válida", "Confianza",
                             "Det. conf", "OCR conf", "OCR raw", "BBox", "Track ID"],
                    label="Detecciones",
                    interactive=False,
                    wrap=True,
                )
                with gr.Accordion("JSON completo", open=False):
                    img_json = gr.Code(language="json", label="Output JSON")

                img_btn.click(
                    fn=handle_image,
                    inputs=[img_input, model_selector],
                    outputs=[img_output, img_table, img_json, status_box],
                )

            # ── Tab Video ──────────────────────────────────────────────────
            with gr.Tab("🎬 Video"):
                with gr.Row():
                    with gr.Column():
                        vid_input = gr.Video(
                            label="Subir video",
                            sources=["upload"],
                        )
                        fps_slider = gr.Slider(
                            minimum=1, maximum=15, value=5, step=1,
                            label="FPS de muestreo",
                            info="5 FPS es el valor de producción para cámaras urbanas.",
                        )
                        vid_btn = gr.Button("▶️ Procesar video", variant="primary")
                    with gr.Column():
                        vid_output = gr.Video(label="Video anotado")

                vid_table = gr.Dataframe(
                    headers=["Frame", "Timestamp", "Modelo", "Patente", "Válida",
                             "Confianza", "Det. conf", "OCR conf", "Track ID", "BBox"],
                    label="Detecciones por frame",
                    interactive=False,
                    wrap=True,
                )
                with gr.Accordion("JSON resumen", open=False):
                    vid_json = gr.Code(language="json", label="Resumen")

                vid_btn.click(
                    fn=handle_video,
                    inputs=[vid_input, model_selector, fps_slider],
                    outputs=[vid_output, vid_table, vid_json, status_box],
                )

        gr.Markdown(
            "---\n"
            "**Cómo agregar un nuevo modelo**: copiar `<clase>_yolo11n.pt` a `delivery/models/` "
            "y reiniciar la app. El engine lo detecta automáticamente."
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Demo Gradio — LPR Chile")
    parser.add_argument("--mock",        action="store_true", help="Forzar modo simulado")
    parser.add_argument("--port",        type=int, default=7860)
    parser.add_argument("--host",        default="0.0.0.0")
    parser.add_argument("--share",       action="store_true", help="Crear link público Gradio")
    parser.add_argument("--no-browser",  action="store_true")
    args = parser.parse_args()

    demo = build_ui(force_mock=args.mock)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
