# Vehicle Counting (YOLOv8n + Kalman) — Detector-only Preview (Mac M2)

Proyecto para conteo de vehículos desde puente (doble sentido) usando **detección con YOLOv8n** y luego **tracking con Kalman** (a implementar). Este README cubre el **flujo del detector** para validar precisión/recall antes del tracking.

## Estructura

## Requisitos
- macOS con **Apple Silicon (M1/M2)**  
- Python **3.10+**  
- `ffmpeg` (para convertir/recortar clips)  
- Paquetes Python (ver abajo)

### Instalar dependencias
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools
pip install "ultralytics>=8.3" opencv-python numpy scipy filterpy pyyaml tqdm rich

Instalar ffmpeg (una vez)

brew install ffmpeg


# Estando en la raíz del repo:
mkdir -p data/videos

# Opción acelerada por hardware Apple
ffmpeg -i "~/RUTA/TU_VIDEO.mov" \
  -vf "scale=-2:1080" -r 30 \
  -c:v h264_videotoolbox -b:v 8M -pix_fmt yuv420p \
  -c:a aac -b:a 128k \
  "data/videos/v1_1080p30.mp4"

# (Opcional) clip de 20 s para pruebas rápidas
ffmpeg -ss 00:00:10 -t 00:00:20 -i "data/videos/v1_1080p30.mp4" \
  -c:v h264_videotoolbox -b:v 6M -c:a aac -b:a 128k \
  "data/videos/v1_20s.mp4"


device: "mps"        # GPU de Apple Silicon
imgsz: 640           # 960 si quieres más recall a lo lejos
conf_hi: 0.50        # etapa 1 (tracking; por ahora no aplica)
conf_lo: 0.15        # umbral de inferencia (útil para preview)
nms_iou: 0.70
det_every_k: 2
classes: ["car", "truck", "bus", "motorbike"]

videos:
  - name: "v1"
    path: "data/videos/v1_1080p30.mp4"   # o v1_20s.mp4 para iterar
    # (Opcional) ROI: polígono que cubre la calzada; se puede editar con el ROI picker
    roi: null
    min_area_ratio: 0.0015
output_dir: "outputs"


Correr solo el detector (preview + métricas)

python src/detector_preview.py

