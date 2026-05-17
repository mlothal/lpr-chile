"""
GUI de escritorio — LPR Chile
Imagen embebida en tkinter (sin ventanas OpenCV separadas).

Uso:
    python src/gui_app.py
    python src/gui_app.py --mock
    python src/gui_app.py --models-dir delivery/models

Controles del visor:
    Rueda del mouse        = zoom in/out
    Click + arrastrar      = pan (cuando hay zoom)
    Botón "Ajustar"        = fit-to-window
    Botón "100%"           = zoom 1:1 (resolución original)
    ← / →                  = imagen anterior / siguiente (modo directorio)
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import build_engine, MockEngine
from src.video_processor import _draw_detections

log = logging.getLogger(__name__)

SUPPORTED_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VID = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# ── colores ──────────────────────────────────────────────────────────────────
BG       = "#1e1e2e"
BG2      = "#2a2a3e"
BG3      = "#181825"
FG       = "#cdd6f4"
ACCENT   = "#89b4fa"
GREEN    = "#a6e3a1"
RED      = "#f38ba8"
YELLOW   = "#f9e2af"
BTN_BG   = "#313244"
BTN_ACT  = "#45475a"


# ── helpers de anotación ─────────────────────────────────────────────────────

def _draw_fps(frame: np.ndarray, fps: float, extra: str = "") -> np.ndarray:
    label = f"FPS: {fps:.1f}"
    if extra:
        label = f"{label}  |  {extra}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (5, 5), (5 + tw + 10, 10 + th + 8), (0, 0, 0), -1)
    cv2.putText(frame, label, (10, 10 + th),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return frame


# ── Canvas de imagen embebido ────────────────────────────────────────────────

class ImageCanvas:
    """
    Canvas de tkinter que muestra una imagen BGR (numpy/OpenCV) con:
      - fit-to-window (default): la imagen se reescala al cambiar la ventana
      - zoom con rueda del mouse
      - pan con drag del mouse
      - botón 100 % para resolución original
    """

    def __init__(self, parent, tk):
        self.tk = tk
        self.frame = tk.Frame(parent, bg=BG3)

        from PIL import Image, ImageTk    # noqa: F401  (chequea disponibilidad)

        self._Image    = Image
        self._ImageTk  = ImageTk

        self.canvas = tk.Canvas(self.frame, bg=BG3, highlightthickness=0,
                                cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)

        # Estado interno
        self._pil_full: "Image.Image | None" = None
        self._tk_img = None      # mantener referencia para que tkinter no la borre
        self._zoom    = 1.0
        self._fit     = True
        self._pan_x   = 0
        self._pan_y   = 0
        self._drag_start: tuple[int, int] | None = None

        # Eventos
        self.canvas.bind("<Configure>",       self._on_resize)
        self.canvas.bind("<MouseWheel>",      self._on_wheel)        # Windows
        self.canvas.bind("<Button-4>",        self._on_wheel_linux)  # Linux up
        self.canvas.bind("<Button-5>",        self._on_wheel_linux)  # Linux down
        self.canvas.bind("<ButtonPress-1>",   self._on_pan_start)
        self.canvas.bind("<B1-Motion>",       self._on_pan_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_pan_end)
        self.canvas.bind("<Double-Button-1>", lambda _e: self.fit())

    # ── API pública ──────────────────────────────────────────────────────────

    def pack(self, **kwargs):
        self.frame.pack(**kwargs)

    def show_bgr(self, frame_bgr: np.ndarray) -> None:
        """Recibe imagen BGR de OpenCV, la convierte a PIL y renderiza."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._pil_full = self._Image.fromarray(rgb)
        self._fit  = True
        self._pan_x = 0
        self._pan_y = 0
        self._render()

    def fit(self) -> None:
        """Vuelve a fit-to-window."""
        self._fit  = True
        self._pan_x = 0
        self._pan_y = 0
        self._render()

    def actual_size(self) -> None:
        """Zoom 1:1 (resolución original)."""
        self._fit  = False
        self._zoom = 1.0
        self._pan_x = 0
        self._pan_y = 0
        self._render()

    def clear(self) -> None:
        self._pil_full = None
        self.canvas.delete("all")

    # ── render ───────────────────────────────────────────────────────────────

    def _render(self) -> None:
        if self._pil_full is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            # Canvas todavía no tiene tamaño; reintentar
            self.canvas.after(50, self._render)
            return

        iw, ih = self._pil_full.size
        if self._fit:
            self._zoom = min(cw / iw, ch / ih)

        new_w = max(1, int(iw * self._zoom))
        new_h = max(1, int(ih * self._zoom))

        # Resampleo: rápido al hacer zoom-out, alta calidad al fit
        resample = self._Image.LANCZOS if self._fit else self._Image.BILINEAR
        scaled = self._pil_full.resize((new_w, new_h), resample)
        self._tk_img = self._ImageTk.PhotoImage(scaled)

        # Posición: centrada + offset de pan
        x = (cw - new_w) // 2 + self._pan_x
        y = (ch - new_h) // 2 + self._pan_y

        self.canvas.delete("all")
        self.canvas.create_image(x, y, anchor="nw", image=self._tk_img)

    # ── eventos ──────────────────────────────────────────────────────────────

    def _on_resize(self, _e):
        if self._fit:
            self._render()

    def _on_wheel(self, event):
        if self._pil_full is None:
            return
        self._fit = False
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        self._zoom = max(0.05, min(20.0, self._zoom * factor))
        self._render()

    def _on_wheel_linux(self, event):
        if self._pil_full is None:
            return
        self._fit = False
        factor = 1.15 if event.num == 4 else 1 / 1.15
        self._zoom = max(0.05, min(20.0, self._zoom * factor))
        self._render()

    def _on_pan_start(self, event):
        self._drag_start = (event.x, event.y, self._pan_x, self._pan_y)
        self.canvas.configure(cursor="fleur")

    def _on_pan_move(self, event):
        if self._drag_start is None:
            return
        x0, y0, px0, py0 = self._drag_start
        self._pan_x = px0 + (event.x - x0)
        self._pan_y = py0 + (event.y - y0)
        self._fit = False  # mover desactiva fit
        self._render()

    def _on_pan_end(self, _e):
        self._drag_start = None
        self.canvas.configure(cursor="crosshair")


# ── playback de video en hilo ────────────────────────────────────────────────

def _play_video_thread(
    source: str,
    engine,
    stop_flag: threading.Event,
    on_image,        # callable(np.ndarray) → renderizar frame
    on_result,       # callable(dict)       → log detecciones
    on_done,         # callable()           → fin
    target_fps: int = 5,
) -> None:
    """Corre en hilo secundario. Las callbacks deben hacer root.after() para tocar UI."""
    cap = cv2.VideoCapture(source if not str(source).isdigit() else int(source))
    if not cap.isOpened():
        log.error(f"No se pudo abrir: {source}")
        on_done()
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride  = max(1, round(src_fps / target_fps))
    fidx    = 0
    smooth  = 0.0
    last_render = 0.0

    while cap.isOpened() and not stop_flag.is_set():
        ret, frame = cap.read()
        if not ret:
            break
        if fidx % stride != 0:
            fidx += 1
            continue

        ts = fidx / src_fps
        t0 = time.perf_counter()
        result = engine.process_frame(frame, fidx, ts, "gui")
        el = time.perf_counter() - t0
        inst = 1.0 / el if el > 0 else 0.0
        smooth = inst if smooth == 0 else 0.8 * smooth + 0.2 * inst

        ann = _draw_detections(frame, result)
        ann = _draw_fps(ann, smooth, f"frame={fidx} | {len(result['detections'])} det")

        # Limitar refresh de UI a ~15 FPS para no saturar tkinter
        now = time.time()
        if now - last_render > 0.066:
            on_image(ann)
            last_render = now
        on_result(result)

        fidx += 1

    cap.release()
    on_done()


# ── Aplicación principal ─────────────────────────────────────────────────────

class App:
    def __init__(self, root, engine, models_dir: Path):
        import tkinter as tk

        self.tk = tk
        self.root = root
        self.engine = engine
        self.models_dir = models_dir

        self._stop_flag = threading.Event()
        self._video_thread: threading.Thread | None = None

        # Modo directorio
        self._dir_images: list[Path] = []
        self._dir_idx = 0

        root.title("LPR Chile — Analytics Engine")
        root.configure(bg=BG)
        root.minsize(900, 620)

        # Tamaño inicial: 80 % de pantalla
        try:
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            root.geometry(f"{int(sw*0.8)}x{int(sh*0.8)}+{int(sw*0.1)}+{int(sh*0.05)}")
        except Exception:
            pass

        self._build_ui(tk)
        self._bind_keys()

    # ── UI ───────────────────────────────────────────────────────────────────

    def _build_ui(self, tk):
        # ── encabezado ────────────────────────────────────────────────────────
        hdr = tk.Frame(self.root, bg=BG, pady=10)
        hdr.pack(fill="x", padx=20)
        tk.Label(hdr, text="🚗  LPR Chile — Analytics Engine",
                 font=("Segoe UI", 16, "bold"), bg=BG, fg=ACCENT).pack(side="left")

        # ── estado del engine ─────────────────────────────────────────────────
        eng_frame = tk.Frame(self.root, bg=BG2, padx=12, pady=8)
        eng_frame.pack(fill="x", padx=20, pady=(0, 8))

        is_mock = isinstance(self.engine, MockEngine)
        models_str = ", ".join(self.engine.active_models) or "ninguno"
        eng_color  = YELLOW if is_mock else GREEN
        eng_icon   = "🎭" if is_mock else "✅"
        eng_label  = f"{eng_icon}  Modo: {'Simulado' if is_mock else 'Real'}   |   Modelos: {models_str}"
        tk.Label(eng_frame, text=eng_label,
                 font=("Segoe UI", 10), bg=BG2, fg=eng_color).pack(side="left")

        # ── controles ─────────────────────────────────────────────────────────
        ctrl = tk.Frame(self.root, bg=BG, pady=6)
        ctrl.pack(fill="x", padx=20)

        btn_cfg = dict(font=("Segoe UI", 10, "bold"), bg=BTN_BG, fg=FG,
                       activebackground=BTN_ACT, activeforeground=FG,
                       relief="flat", cursor="hand2", padx=12, pady=6)

        self.btn_img = tk.Button(ctrl, text="📷  Imagen",
                                 command=self._open_image, **btn_cfg)
        self.btn_img.pack(side="left", padx=(0, 6))

        self.btn_dir = tk.Button(ctrl, text="📁  Directorio",
                                 command=self._open_dir, **btn_cfg)
        self.btn_dir.pack(side="left", padx=(0, 6))

        self.btn_vid = tk.Button(ctrl, text="🎬  Video",
                                 command=self._open_video, **btn_cfg)
        self.btn_vid.pack(side="left", padx=(0, 14))

        # navegación de directorio
        self.btn_prev = tk.Button(ctrl, text="◀", command=self._prev_dir,
                                  state="disabled", **btn_cfg)
        self.btn_prev.pack(side="left")
        self.btn_next = tk.Button(ctrl, text="▶", command=self._next_dir,
                                  state="disabled", **btn_cfg)
        self.btn_next.pack(side="left", padx=(2, 14))

        # zoom
        tk.Button(ctrl, text="Ajustar", command=lambda: self.canvas.fit(),
                  **btn_cfg).pack(side="left", padx=(0, 4))
        tk.Button(ctrl, text="100%", command=lambda: self.canvas.actual_size(),
                  **btn_cfg).pack(side="left", padx=(0, 14))

        # parar
        self.btn_stop = tk.Button(ctrl, text="⏹  Detener",
                                  command=self._stop_video,
                                  state="disabled", **btn_cfg)
        self.btn_stop.pack(side="right")

        # separador
        tk.Frame(self.root, bg=BTN_BG, height=1).pack(fill="x", padx=20, pady=4)

        # ── área principal: split horizontal (canvas | log) ───────────────────
        body = tk.PanedWindow(self.root, orient="horizontal",
                              bg=BG, sashwidth=6, sashrelief="flat",
                              bd=0)
        body.pack(fill="both", expand=True, padx=20, pady=(4, 8))

        # Canvas izquierda
        self.canvas = ImageCanvas(body, tk)
        body.add(self.canvas.frame, minsize=300, stretch="always")

        # Log derecha
        log_frame = tk.Frame(body, bg=BG)
        body.add(log_frame, minsize=260, stretch="never", width=380)

        tk.Label(log_frame, text="Detecciones", font=("Segoe UI", 10, "bold"),
                 bg=BG, fg=ACCENT).pack(anchor="w")

        txt_outer = tk.Frame(log_frame, bg=BG)
        txt_outer.pack(fill="both", expand=True)

        self._txt = tk.Text(
            txt_outer, bg=BG2, fg=FG, font=("Consolas", 9),
            relief="flat", state="disabled", wrap="none",
            insertbackground=FG, width=42,
        )
        sb_y = tk.Scrollbar(txt_outer, orient="vertical",   command=self._txt.yview)
        sb_x = tk.Scrollbar(txt_outer, orient="horizontal", command=self._txt.xview)
        self._txt.configure(yscrollcommand=sb_y.set, xscrollcommand=sb_x.set)

        sb_y.pack(side="right",  fill="y")
        sb_x.pack(side="bottom", fill="x")
        self._txt.pack(fill="both", expand=True)

        self._txt.tag_configure("header", foreground=ACCENT, font=("Consolas", 9, "bold"))
        self._txt.tag_configure("ok",     foreground=GREEN)
        self._txt.tag_configure("warn",   foreground=YELLOW)
        self._txt.tag_configure("err",    foreground=RED)
        self._txt.tag_configure("dim",    foreground="#6c7086")

        # ── barra de estado ───────────────────────────────────────────────────
        self._status = tk.StringVar(value="Listo. Abrí una imagen o video para comenzar.")
        tk.Label(self.root, textvariable=self._status,
                 font=("Segoe UI", 9), bg=BG2, fg=FG,
                 anchor="w", padx=10).pack(fill="x", side="bottom")

        self._log("Sistema listo.\n", "dim")
        self._log(f"Engine: {type(self.engine).__name__}   modelos: {models_str}\n\n", "dim")
        self._log("Abrí una imagen, directorio o video para empezar.\n", "dim")

    def _bind_keys(self):
        self.root.bind("<Left>",  lambda _e: self._prev_dir())
        self.root.bind("<Right>", lambda _e: self._next_dir())
        self.root.bind("<Escape>", lambda _e: self._stop_video())

    # ── helpers ──────────────────────────────────────────────────────────────

    def _log(self, text: str, tag: str = "") -> None:
        self._txt.configure(state="normal")
        if tag:
            self._txt.insert("end", text, tag)
        else:
            self._txt.insert("end", text)
        self._txt.see("end")
        self._txt.configure(state="disabled")

    def _set_status(self, msg: str) -> None:
        self._status.set(msg)

    def _clear_log(self) -> None:
        self._txt.configure(state="normal")
        self._txt.delete("1.0", "end")
        self._txt.configure(state="disabled")

    def _log_result(self, result: dict, source_name: str = "") -> None:
        dets = result.get("detections", [])

        if source_name:
            self._log(f"\n{'─'*42}\n", "dim")
            self._log(f"  {source_name}\n", "header")

        if not dets:
            self._log("  Sin detecciones\n", "dim")
            return

        for det in dets:
            if det.get("type") == "lpr":
                plate = det.get("plate", "")
                valid = det.get("is_valid_format", False)
                c_det = det.get("detection_conf", 0)
                c_ocr = det.get("ocr_conf", 0)
                raw   = det.get("raw_ocr_text", "")
                tag   = "ok" if valid else "warn"
                icon  = "✓" if valid else "✗"
                self._log(
                    f"  {icon} {plate:>10}  det={c_det:.3f} ocr={c_ocr:.3f}\n",
                    tag,
                )
                if not valid and raw and raw != plate:
                    self._log(f"     raw={raw!r}\n", "dim")
            else:
                cls  = det.get("class", "")
                conf = det.get("confidence", 0)
                self._log(f"  · {cls}  conf={conf:.3f}\n", "warn")

    def _set_buttons_processing(self, processing: bool) -> None:
        st_normal = "disabled" if processing else "normal"
        st_stop   = "normal"   if processing else "disabled"
        self.btn_img.configure(state=st_normal)
        self.btn_vid.configure(state=st_normal)
        self.btn_dir.configure(state=st_normal)
        self.btn_stop.configure(state=st_stop)

    # ── acciones ─────────────────────────────────────────────────────────────

    def _open_image(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"),
                       ("Todos", "*.*")],
        )
        if not path:
            return
        # salir de modo directorio si estaba activo
        self._dir_images = []
        self.btn_prev.configure(state="disabled")
        self.btn_next.configure(state="disabled")
        self._process_image(Path(path))

    def _open_dir(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(title="Seleccionar directorio de imágenes")
        if not folder:
            return
        folder_p = Path(folder)
        images = sorted(p for p in folder_p.iterdir()
                        if p.suffix.lower() in SUPPORTED_IMG)
        if not images:
            self._clear_log()
            self._log(f"Sin imágenes en {folder}\n", "err")
            return

        self._dir_images = images
        self._dir_idx = 0
        self.btn_prev.configure(state="normal")
        self.btn_next.configure(state="normal")
        self._clear_log()
        self._log(f"Directorio: {folder_p.name}  ({len(images)} imágenes)\n", "header")
        self._log("Usá ◀ ▶ o flechas del teclado para navegar.\n\n", "dim")
        self._process_image(images[0], dir_progress=(1, len(images)))

    def _prev_dir(self):
        if not self._dir_images:
            return
        self._dir_idx = (self._dir_idx - 1) % len(self._dir_images)
        self._process_image(
            self._dir_images[self._dir_idx],
            dir_progress=(self._dir_idx + 1, len(self._dir_images)),
        )

    def _next_dir(self):
        if not self._dir_images:
            return
        self._dir_idx = (self._dir_idx + 1) % len(self._dir_images)
        self._process_image(
            self._dir_images[self._dir_idx],
            dir_progress=(self._dir_idx + 1, len(self._dir_images)),
        )

    def _open_video(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Seleccionar video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.webm"),
                       ("Todos", "*.*")],
        )
        if not path:
            return
        self._dir_images = []
        self.btn_prev.configure(state="disabled")
        self.btn_next.configure(state="disabled")
        self._process_video(path)

    def _stop_video(self):
        self._stop_flag.set()

    # ── procesamiento ─────────────────────────────────────────────────────────

    def _process_image(self, path: Path, dir_progress: tuple[int, int] | None = None):
        prefix = ""
        if dir_progress:
            prefix = f"[{dir_progress[0]}/{dir_progress[1]}] "

        self._set_status(f"Procesando: {prefix}{path.name} …")
        self.root.update_idletasks()

        frame = cv2.imread(str(path))
        if frame is None:
            self._log(f"No se pudo leer: {path}\n", "err")
            self._set_status("Error al leer imagen.")
            return

        t0     = time.perf_counter()
        result = self.engine.process_image(frame, camera_id="gui")
        el     = time.perf_counter() - t0
        fps    = 1.0 / el if el > 0 else 0.0

        ann = _draw_detections(frame, result)
        ann = _draw_fps(ann, fps, f"{len(result['detections'])} det  |  {el*1000:.0f}ms")

        self.canvas.show_bgr(ann)
        self._log_result(result, f"{prefix}{path.name}")

        n = len(result.get("detections", []))
        self._set_status(f"✓  {prefix}{path.name}  —  {n} detección(es)  |  {el*1000:.0f} ms")

    def _process_video(self, source: str):
        if self._video_thread and self._video_thread.is_alive():
            return

        self._stop_flag.clear()
        self._clear_log()
        self._log(f"Video: {Path(source).name}\n", "header")
        self._log("Click ⏹ Detener (o ESC) para parar.\n\n", "dim")
        self._set_status(f"Reproduciendo: {Path(source).name} …")
        self._set_buttons_processing(True)

        def on_image(frame_bgr):
            self.root.after(0, lambda f=frame_bgr: self.canvas.show_bgr(f))

        def on_result(result):
            self.root.after(0, lambda r=result: self._log_result(r))

        def on_done():
            self.root.after(0, self._on_video_done)

        self._video_thread = threading.Thread(
            target=_play_video_thread,
            args=(source, self.engine, self._stop_flag,
                  on_image, on_result, on_done),
            daemon=True,
        )
        self._video_thread.start()

    def _on_video_done(self):
        self._set_buttons_processing(False)
        self._set_status("Video finalizado.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="GUI LPR Chile (tkinter + PIL)")
    parser.add_argument("--models-dir",  default="delivery/models")
    parser.add_argument("--mock",        action="store_true")
    parser.add_argument("--mock-models", nargs="+", default=["license_plate"])
    parser.add_argument("--conf",        type=float, default=0.45)
    args = parser.parse_args()

    # Verificar Pillow
    try:
        import PIL  # noqa: F401
    except ImportError:
        log.error("Pillow no instalado. Ejecutá:  pip install pillow")
        sys.exit(1)

    log.info("Cargando engine …")
    engine = build_engine(
        models_dir=Path(args.models_dir),
        mock=args.mock,
        mock_models=args.mock_models,
        conf=args.conf,
    )
    log.info(f"Engine listo: {type(engine).__name__}  modelos={engine.active_models}")

    if not isinstance(engine, MockEngine) and engine.is_empty():
        log.warning("Sin modelos en delivery/models/. Activando modo simulado.")
        engine = build_engine(mock=True, mock_models=["license_plate"])

    import tkinter as tk
    root = tk.Tk()
    App(root, engine, Path(args.models_dir))
    root.mainloop()


if __name__ == "__main__":
    main()
