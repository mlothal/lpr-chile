"""
OCR de patentes chilenas.

PlateReader: cadena de fallbacks por orden de preferencia:
  1. FastPlateOCR (especializado en patentes, ~5-10ms, principal)
  2. PaddleOCR    (genérico, solo si está disponible)
  3. EasyOCR      (genérico, último fallback)

validate_chilean_plate: normalización + corrección posicional + regex.
"""

import logging
import platform
import re
import sys

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Formatos válidos de patentes chilenas
_RE_MODERN = re.compile(r'^[A-Z]{4}[0-9]{2}$')   # desde 2007: BBCD12
_RE_LEGACY = re.compile(r'^[A-Z]{2}[0-9]{4}$')   # antiguo:    AB1234

# Corrección posicional: en posición de letra, ciertos dígitos son letras
_DIGIT_TO_LETTER = {'0': 'O', '1': 'I', '5': 'S', '8': 'B', '2': 'Z'}
# En posición de número, ciertas letras son dígitos
_LETTER_TO_DIGIT = {'O': '0', 'I': '1', 'L': '1', 'S': '5',
                    'B': '8', 'Z': '2', 'D': '0', 'Q': '0'}


def validate_chilean_plate(text: str) -> tuple[bool, str | None]:
    """
    Valida y corrige una cadena de texto como patente chilena.

    Pipeline:
      1. Uppercase + strip + eliminar separadores (guión, punto, espacio, interpunct ·)
      2. Match directo sin corrección (evita correcciones innecesarias)
      3. Corrección posicional solo si hay al menos 1 letra original
         (strings todo-dígitos no son confusiones OCR plausibles de patentes)
      4. Intentar modern (LLLLNN) antes que legacy (LLNNNN)

    Retorna:
      (True, plate_clean) si válida
      (False, None)       si inválida
    """
    if not text:
        return False, None

    # Paso 1: normalizar
    cleaned = text.upper().strip()
    cleaned = re.sub(r'[\s\-\.·•]+', '', cleaned)

    if not cleaned or len(cleaned) != 6:
        return False, None

    # Paso 2: match directo sin corrección
    if _RE_MODERN.match(cleaned):
        return True, cleaned
    if _RE_LEGACY.match(cleaned):
        return True, cleaned

    # Paso 3: rechazar strings sin ninguna letra (no es confusión OCR plausible)
    if not any(c.isalpha() for c in cleaned):
        return False, None

    # Paso 4: corrección posicional — formato moderno (LLLLNN)
    chars = list(cleaned)
    for i in range(4):
        if chars[i].isdigit():
            chars[i] = _DIGIT_TO_LETTER.get(chars[i], chars[i])
    for i in range(4, 6):
        if chars[i].isalpha():
            chars[i] = _LETTER_TO_DIGIT.get(chars[i], chars[i])
    candidate = ''.join(chars)
    if _RE_MODERN.match(candidate):
        return True, candidate

    # Paso 5: corrección posicional — formato legacy (LLNNNN)
    chars = list(cleaned)
    for i in range(2):
        if chars[i].isdigit():
            chars[i] = _DIGIT_TO_LETTER.get(chars[i], chars[i])
    for i in range(2, 6):
        if chars[i].isalpha():
            chars[i] = _LETTER_TO_DIGIT.get(chars[i], chars[i])
    candidate = ''.join(chars)
    if _RE_LEGACY.match(candidate):
        return True, candidate

    return False, None


# Confianza por defecto cuando el backend no la reporta (FastPlateOCR)
_DEFAULT_FAST_PLATE_CONF = 0.9
_FAST_PLATE_MODEL = "cct-xs-v1-global-model"


class PlateReader:
    """
    Lee texto de un crop de imagen.

    Cadena de prioridad (primer backend disponible gana):
      1. FastPlateOCR — especializado en patentes, muy rápido
      2. PaddleOCR    — genérico, no soporta Python 3.14
      3. EasyOCR      — genérico, último fallback

    En Mac Apple Silicon evita FastPlateOCR / PaddleOCR si la instalación falla
    y usa directamente EasyOCR.
    """

    def __init__(self, min_crop_size: int = 100):
        self.min_crop_size = min_crop_size
        self._reader = None
        self._backend = None
        self._init_ocr()

    @property
    def backend(self) -> str | None:
        """Nombre del backend activo: 'fast_plate_ocr', 'paddleocr', 'easyocr', 'none'."""
        return self._backend

    def _init_ocr(self) -> None:
        is_apple_silicon = (
            platform.system() == "Darwin"
            and platform.machine() == "arm64"
        )
        # Prioridad: fast_plate_ocr > paddleocr > easyocr
        if not is_apple_silicon:
            if self._try_fast_plate_ocr():
                return
            if self._try_paddleocr():
                return
        else:
            # En Apple Silicon, intentar fast_plate_ocr de todas formas
            if self._try_fast_plate_ocr():
                return
        # Fallback final
        if not self._try_easyocr():
            log.error("Ningún backend OCR disponible. read() retornará vacío.")

    def _try_fast_plate_ocr(self) -> bool:
        try:
            from fast_plate_ocr import LicensePlateRecognizer
            self._reader = LicensePlateRecognizer(_FAST_PLATE_MODEL)
            self._backend = "fast_plate_ocr"
            log.info(f"OCR backend: FastPlateOCR ({_FAST_PLATE_MODEL})")
            return True
        except Exception as e:
            log.debug(f"FastPlateOCR no disponible: {e}")
            return False

    def _try_paddleocr(self) -> bool:
        try:
            from paddleocr import PaddleOCR
            self._reader = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            self._backend = "paddleocr"
            log.info("OCR backend: PaddleOCR")
            return True
        except Exception as e:
            log.debug(f"PaddleOCR no disponible: {e}")
            return False

    def _try_easyocr(self) -> bool:
        try:
            import easyocr
            self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            self._backend = "easyocr"
            log.info("OCR backend: EasyOCR")
            return True
        except Exception as e:
            log.warning(f"EasyOCR tampoco disponible: {e}")
            self._backend = "none"
            return False

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        """Grayscale + CLAHE + upscale si el crop es muy pequeño."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Upscale si el crop es menor al mínimo
        h, w = gray.shape
        if min(h, w) < self.min_crop_size:
            scale = self.min_crop_size / min(h, w)
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)),
                              interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        return clahe.apply(gray)

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        """
        Procesa un crop y retorna (texto, confianza).
        Si OCR no está disponible o falla, retorna ("", 0.0).
        """
        if self._backend == "none" or self._reader is None:
            return "", 0.0

        if crop is None or crop.size == 0:
            return "", 0.0

        try:
            if self._backend == "fast_plate_ocr":
                # FastPlateOCR maneja preprocesamiento internamente.
                # Probamos primero con BGR original, si falla intentamos preprocesado.
                text, conf = self._read_fast_plate(crop)
                if not text:
                    text, conf = self._read_fast_plate(self._preprocess(crop))
                return text, conf

            processed = self._preprocess(crop)
            if self._backend == "paddleocr":
                return self._read_paddle(processed)
            else:
                return self._read_easy(processed)
        except Exception as e:
            log.debug(f"OCR error: {e}")
            return "", 0.0

    def _read_fast_plate(self, img: np.ndarray) -> tuple[str, float]:
        """
        FastPlateOCR retorna lista de strings o de PlatePrediction (v1.x+).
        No expone confianza por resultado, así que usamos _DEFAULT_FAST_PLATE_CONF.
        Acepta numpy array (color o grayscale, lo maneja internamente).
        """
        result = self._reader.run(img)

        # PlatePrediction tiene atributo .plate (fast_plate_ocr >= 1.0)
        if hasattr(result, "plate"):
            # Resultado único
            text = result.plate or ""
        elif isinstance(result, (list, tuple)) and result:
            first = result[0]
            if hasattr(first, "plate"):
                # Lista de PlatePrediction — tomar la primera con .plate
                text = first.plate or ""
            elif isinstance(first, (list, tuple)):
                text = "".join(str(x) for x in first)
            else:
                text = "".join(str(x) for x in result)
        elif isinstance(result, str):
            text = result
        else:
            return "", 0.0

        text = text.strip().replace("_", "")  # FastPlateOCR usa _ como padding
        if not text:
            return "", 0.0
        return text, _DEFAULT_FAST_PLATE_CONF

    def _read_paddle(self, img: np.ndarray) -> tuple[str, float]:
        result = self._reader.ocr(img, cls=True)
        if not result or not result[0]:
            return "", 0.0
        texts, confs = [], []
        for line in result[0]:
            if line and len(line) >= 2:
                text_data = line[1]
                if isinstance(text_data, (list, tuple)) and len(text_data) >= 2:
                    texts.append(str(text_data[0]))
                    confs.append(float(text_data[1]))
        if not texts:
            return "", 0.0
        combined = "".join(texts)
        avg_conf = sum(confs) / len(confs)
        return combined, avg_conf

    def _read_easy(self, img: np.ndarray) -> tuple[str, float]:
        result = self._reader.readtext(img)
        if not result:
            return "", 0.0
        texts = [r[1] for r in result]
        confs = [r[2] for r in result]
        combined = "".join(texts)
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        return combined, avg_conf
