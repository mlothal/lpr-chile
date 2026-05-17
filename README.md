# LPR Chile — Detección de Patentes con YOLO11

Detección y lectura de patentes chilenas usando YOLO11 + FastPlateOCR.
Soporta imágenes, videos y streams RTSP.

---

## Modelo entrenado — `license_plate_yolo11m`

Entrenado en [Ultralytics Platform](https://hub.ultralytics.com/) con imágenes de patentes chilenas.

| Métrica | Resultado |
|---|---|
| **mAP50** | 95.0 % |
| **mAP50-95** | 72.4 % |
| **Precisión** | 94.5 % |
| **Recall** | 93.1 % |
| **Arquitectura** | YOLO11m |
| **Imágenes de entrenamiento** | 6 083 |
| **Plataforma** | Ultralytics |

> Los archivos del modelo (`.pt` / `.onnx`) no se incluyen en el repositorio por su tamaño.
> Copiarlos a `delivery/models/` antes de correr la app.

---

## Instalación

```bash
git clone https://github.com/mlothal/lpr-chile
cd lpr-chile
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

---

## App de escritorio

Interfaz nativa con imagen embebida, zoom, pan y panel de detecciones.

```bash
python src/gui_app.py --models-dir delivery/models
```

Sin modelos, usar modo simulado:
```bash
python src/gui_app.py --mock
```

| Control | Acción |
|---|---|
| Rueda del mouse | Zoom in / out |
| Click + arrastrar | Mover imagen (pan) |
| Doble click | Ajustar a ventana |
| Botón **Ajustar** | Fit-to-window |
| Botón **100%** | Resolución 1:1 |
| ◀ ▶ o flechas del teclado | Navegar directorio de imágenes |
| ESC | Detener video |

---

## Viewer CLI (OpenCV)

Para pruebas rápidas desde la terminal:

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

---

## Estructura del proyecto

```
lpr-chile/
├── delivery/
│   └── models/              # copiar aquí los .pt / .onnx entrenados
├── src/
│   ├── gui_app.py           # ⭐ app de escritorio (tkinter + PIL)
│   ├── viewer_cv2.py        # viewer CLI (OpenCV)
│   ├── pipeline.py          # AnalyticsEngine, LPRPipeline, MockEngine
│   ├── detector.py          # auto-descubrimiento de modelos
│   ├── ocr.py               # FastPlateOCR + validación patentes chilenas
│   ├── video_processor.py   # procesamiento de video / RTSP
│   └── image_processor.py   # procesamiento de imágenes en batch
├── app/
│   └── app.py               # demo web Gradio
├── pipeline/
│   ├── prepare_dataset.py   # preparación de dataset YOLO
│   └── auto_label_roboflow.py
├── notebooks/
│   └── train_colab.ipynb    # notebook de entrenamiento en Colab
├── tests/                   # 45 tests (pytest)
├── config.yaml
└── requirements.txt
```

---

## Cómo agregar un nuevo modelo

El engine detecta automáticamente cualquier archivo en `delivery/models/`
que siga la convención de nombres `<clase>_yolo11<tamaño>.(pt|onnx)`.

Si el nombre contiene `license_plate`, activa OCR automáticamente.
Cualquier otra clase se trata como detección genérica.

Ejemplos:
```
delivery/models/license_plate_yolo11m.onnx   → detección + OCR
delivery/models/ambulancia_yolo11n.onnx      → detección genérica
delivery/models/bus_escolar_yolo11s.pt       → detección genérica
```

---

## Correr tests

```bash
pytest tests/ -v
```
