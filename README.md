# LPR Chile — Pipeline Industrial de Detección

Pipeline parametrizable para entrenar, validar y desplegar modelos de detección con YOLO11.
El primer caso de uso es lectura de patentes chilenas (LPR). Agregar una nueva analítica
requiere solo 3 pasos.

## Estructura

```
lpr-chile/
├── config.yaml                 # ⭐ único archivo a editar para nueva clase
├── data/
│   ├── raw/                    # datasets por clase: data/raw/license_plate/
│   └── processed/              # dataset unificado YOLO listo para entrenar
├── pipeline/
│   ├── prepare_dataset.py      # unifica datasets, genera dataset.yaml
│   ├── auto_label_roboflow.py  # auto-etiquetado con workflow remoto
│   └── benchmark.py            # mide FPS, latencia P50/P95/P99
├── src/
│   ├── detector.py             # auto-descubrimiento de modelos
│   ├── ocr.py                  # PlateReader (FastPlateOCR) + validate_chilean_plate
│   ├── pipeline.py             # LPRPipeline, GenericPipeline, AnalyticsEngine, MockEngine
│   ├── video_processor.py      # streams RTSP y video a 5 FPS
│   ├── image_processor.py      # imágenes sueltas o batch
│   ├── gui_app.py              # ⭐ app de escritorio (tkinter + PIL)
│   └── viewer_cv2.py           # viewer CLI rápido (OpenCV)
├── app/app.py                  # demo web Gradio (alternativa)
├── notebooks/train_colab.ipynb # plantilla de entrenamiento Colab Pro
└── delivery/                   # paquete final para software factory
```

---

## Instalación local

```bash
git clone <repo>
cd lpr-chile
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # completar ROBOFLOW_API_KEY
```

> **Mac M1/M2/M3:** si `paddlepaddle` falla, el pipeline usa EasyOCR automáticamente.

---

## Cómo agregar una nueva analítica (3 pasos)

Este pipeline está diseñado para ser completamente reutilizable. Para entrenar
"ambulancia chilena", "bus escolar", "vehículo Carabineros" u otra analítica del
numeral 4, solo se necesita:

### Paso 1 — Recolectar imágenes
```
data/raw/<nombre_clase>/
    images/
        train/
        val/
        test/
    labels/
        train/
        val/
        test/
    data.yaml
```
Mínimo 500 imágenes variadas. Fuentes: Roboflow Universe, footage de cámaras propias,
scraping con permiso.

### Paso 2 — Actualizar `config.yaml`
```yaml
class_name: "ambulancia_chile"
class_aliases: ["ambulancia", "ambulance", "samu"]
ocr_enabled: false       # desactivar para clases sin texto
augmentations:
  fliplr: 0.5            # activar flip para clases sin orientación crítica
```

### Paso 3 — Ejecutar el notebook Colab
Abrir `notebooks/train_colab.ipynb` en Colab Pro, actualizar la **Celda 3** con el
nuevo `class_name`, y ejecutar todo. En 2-3 horas tendrás:
- `delivery/models/<clase>_yolo11n.pt` y `.onnx`
- `delivery/MODEL_CARD.md` con métricas
- `delivery/benchmarks.json`

---

## Cómo correr el notebook Colab

1. Subir este repo a Google Drive o clonar desde GitHub en Colab.
2. Abrir `notebooks/train_colab.ipynb` con Colab Pro (GPU L4 recomendada).
3. Editar solo la **Celda 3** (CONFIG dict).
4. Ejecutar celda por celda. El notebook:
   - Verifica GPU disponible
   - Instala dependencias
   - Prepara el dataset
   - Entrena yolo11n y yolo11s con manejo automático de OOM
   - Exporta a ONNX
   - Genera benchmarks y MODEL_CARD
   - Sube todo a Google Drive

---

## App de escritorio (recomendada)

Interfaz nativa con imagen embebida, zoom, pan y panel de detecciones.

```bash
python src/gui_app.py --models-dir delivery/models
```

| Control | Acción |
|---|---|
| Rueda del mouse | Zoom in / out |
| Click + arrastrar | Mover imagen (pan) |
| Doble click | Ajustar a ventana |
| Botón **Ajustar** | Fit-to-window |
| Botón **100%** | Resolución 1:1 |
| ◀ ▶ o flechas | Navegar directorio |
| ESC | Detener video |

Sin modelos entrenados, usar modo simulado:
```bash
python src/gui_app.py --mock
```

---

## Viewer CLI rápido (OpenCV)

Para pruebas rápidas desde la terminal sin levantar UI:

```bash
# Imagen
python src/viewer_cv2.py --source foto.jpg --models-dir delivery/models

# Video o RTSP
python src/viewer_cv2.py --source video.mp4 --models-dir delivery/models
python src/viewer_cv2.py --source rtsp://192.168.1.100/stream --models-dir delivery/models
```

---

## App web Gradio (alternativa)

```bash
python app/app.py
```
Abre `http://localhost:7860` en el navegador.

Requiere al menos un modelo en `delivery/models/`.

---

## Cómo el equipo de software factory usa el paquete `delivery/`

```bash
pip install ultralytics paddleocr opencv-python
```

```python
from delivery.inference_example import read_plates

# Imagen
results = read_plates("foto.jpg")
# [{"plate": "BBCD12", "confidence": 0.94, "bbox": [x1,y1,x2,y2], "timestamp": None}]

# Video o stream RTSP
results = read_plates("rtsp://192.168.1.100/stream")
```

Ver `delivery/INTEGRATION_GUIDE.md` para paralelización de 104 streams, estimación
de costo cloud Chile, y estructura completa del JSON de output.

---

## Preparar dataset localmente

```bash
# Poner datasets en data/raw/<clase>/
python pipeline/prepare_dataset.py
# Output: data/processed/dataset.yaml listo para entrenamiento
```

## Auto-etiquetado con Roboflow

```bash
# Requiere ROBOFLOW_API_KEY en .env
python pipeline/auto_label_roboflow.py --input data/raw/sin_etiquetar/ --output data/raw/license_plate/
```

## Correr tests

```bash
pytest tests/ -v
```

---

## Contexto de producción

- 104 cámaras Hikvision (66 PTZ + 30 PanoVu + 8 emergencia)
- Inferencia en cloud Chile (AWS/GCP/Azure Santiago)
- 5 FPS por cámara
- Output: `{plate, confidence, bbox, timestamp, camera_id}`
- Integración con HikCentral 2.5.0 via software factory

Ver `delivery/INTEGRATION_GUIDE.md` para detalles de integración.
