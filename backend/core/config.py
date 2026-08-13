VIDEO_PATH = "data/videos/site.mp4"

OUTPUT_VIDEO_PATH = "data/output/annotated_site.mp4"

UPLOAD_DIR = "data/uploads"

EVENT_DB_PATH = "data/runtime/events.sqlite3"
SNAPSHOT_DIR = "data/runtime/snapshots"

# Site safety model: worn PPE, missing PPE violations, workers, site objects
SITE_MODEL_PATH = "models/construction_site_ppe.pt"
SITE_MODEL_URL = (
    "https://raw.githubusercontent.com/Ansarimajid/"
    "Construction-PPE-Detection/main/Model/ppe.pt"
)

# Gear model: gloves, goggles, safety shoes, and additional worn PPE
GEAR_MODEL_PATH = "models/ppe_gear.pt"
GEAR_MODEL_URL = (
    "https://huggingface.co/Tanishjain9/yolov8n-ppe-detection-6classes/"
    "resolve/main/best.pt"
)

# Process every frame for CCTV-style monitoring
FRAME_SKIP = 1
CONFIRMATION_FRAMES = 3

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

USE_TRACKING = True

LLM_PROVIDER = "ollama"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:3b-instruct"
OLLAMA_TIMEOUT_SECONDS = 8
LLM_ENABLED = True

SITE_CLASS_NAMES = {
    0: "Hardhat",
    1: "Mask",
    2: "No Hardhat",
    3: "No Mask",
    4: "No Safety Vest",
    5: "Person",
    6: "Safety Cone",
    7: "Safety Vest",
    8: "Machinery",
    9: "Vehicle",
}

GEAR_CLASS_NAMES = {
    0: "Gloves",
    1: "Vest",
    2: "Goggles",
    3: "Helmet",
    4: "Mask",
    5: "Safety Shoes",
}

# Missing-PPE classes flagged as safety violations
VIOLATION_CLASS_IDS = {2, 3, 4}

VIOLATION_SEVERITY = {
    "No Hardhat": "HIGH",
    "No Mask": "MEDIUM",
    "No Safety Vest": "HIGH",
}

# BGR colors for annotation
COLOR_VIOLATION = (0, 0, 255)
COLOR_COMPLIANT = (0, 200, 0)
COLOR_PERSON = (0, 255, 255)
COLOR_GEAR = (255, 180, 0)
COLOR_DEFAULT = (200, 200, 200)
