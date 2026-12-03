"""Zentrale Pfade und Defaults für die Web-App.

Alles, was die App über das Dateisystem wissen muss, steht hier. Die
Pipeline selbst kennt keine Pfade, damit sie auch ohne Streamlit testbar
bleibt.
"""

from __future__ import annotations

from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent       # projectV1/UI/webapp/core
WEBAPP_DIR = CORE_DIR.parent                     # projectV1/UI/webapp
UI_DIR = WEBAPP_DIR.parent                       # projectV1/UI
PROJECT_V1_DIR = UI_DIR.parent                   # projectV1
ROOT = PROJECT_V1_DIR.parent                     # Repository-Wurzel

# Modelle liegen ausserhalb des Codes, damit man sie ohne Deployment
# austauschen kann: MODELS/detection/ und MODELS/classification/.
MODELS_DIR = ROOT / "MODELS"
DETECTION_DIR = MODELS_DIR / "detection"
CLASSIFICATION_DIR = MODELS_DIR / "classification"

# Woher `sync_models.py` die veröffentlichten Modelle holt.
PUBLISHED_MODELS_DIR = PROJECT_V1_DIR / "models"
DETECTION_SOURCE = (
    PROJECT_V1_DIR / "backend" / "models"
    / "yolo26s_obj_det_1stRun" / "weights" / "best.pt"
)

UPLOAD_TYPES = [
    "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "heic", "heif",
]

# Defaults der Pipeline. Die Oberfläche kann sie überschreiben.
DET_CONF = 0.25
DET_IOU = 0.70
CROP_MARGIN = 0.10  # 10 % Rand um die Detektionsbox, wie classify_boxes.py
MAX_DETECTIONS = 100
CLS_BATCH = 16

MIN_BOX_PX = 8  # kleinere Boxen werden verworfen (Crop wäre unbrauchbar)

APP_TITLE = "LEGO Teileerkennung"
APP_ICON = "🧱"
