import sys
sys.path.insert(0, '.')

print("=== 1. Buscando modelos ===")
from src.detector import discover_models
from pathlib import Path

models = discover_models(Path('delivery/models'))
print(f"Modelos encontrados: {len(models)}")
for m in models:
    print(f"  - {m} | existe: {m.path.exists()} | tamanio: {m.path.stat().st_size / 1e6:.1f} MB")

if not models:
    print("ERROR: No se encontraron modelos. Verificar que los archivos esten en delivery/models/")
    sys.exit(1)

print("\n=== 2. Cargando modelo con Ultralytics ===")
try:
    from ultralytics import YOLO
    model_path = models[0].path
    print(f"Cargando: {model_path}")
    model = YOLO(str(model_path))
    print("Modelo cargado OK")
except Exception as e:
    print(f"ERROR cargando modelo: {e}")
    sys.exit(1)

print("\n=== 3. Prediccion en imagen negra (debe dar 0 detecciones) ===")
import numpy as np
img_negra = np.zeros((480, 640, 3), dtype='uint8')
r = model.predict(img_negra, conf=0.25, verbose=False)
print(f"Detecciones en imagen negra: {len(r[0].boxes)}")

print("\n=== 4. Verificando EasyOCR ===")
try:
    import easyocr
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    img_test = np.ones((50, 200, 3), dtype='uint8') * 200
    result = reader.readtext(img_test)
    print(f"EasyOCR OK (resultado en imagen gris: '{result}')")
except ImportError:
    print("EasyOCR no instalado - instalar con: pip install easyocr")
except Exception as e:
    print(f"EasyOCR error: {e}")

print("\n=== Todo listo. Si ves esto, el problema esta en la app Gradio. ===")
print("Modelo a usar:", models[0])
print("Es LPR:", models[0].is_lpr)
