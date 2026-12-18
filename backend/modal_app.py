"""Modal serverless ASGI deployment entrypoint for the VeriScan FastAPI backend."""

import os
from pathlib import Path

import modal

BACKEND_DIR = Path(__file__).resolve().parent
REQUIREMENTS_PATH = BACKEND_DIR / "requirements.txt"
HF_CACHE_DIR = "/opt/veriscan-hf-cache"
VOLUME_CACHE_DIR = "/root/.cache/huggingface"
# Set VERISCAN_MODAL_GPU=T4 when deploying for ~1s float16 GPU inference.
MODAL_GPU = os.getenv("VERISCAN_MODAL_GPU") or None

app = modal.App("veriscan-backend")

model_cache_volume = modal.Volume.from_name(
    "veriscan-model-cache",
    create_if_missing=True,
)

veriscan_secrets = modal.Secret.from_name("veriscan-secrets")

PRELOAD_MODELS_SCRIPT = (
    "import os, sys, urllib.request; "
    "os.makedirs('/opt/veriscan-hf-cache', exist_ok=True); "
    "os.environ['HF_HOME']='/opt/veriscan-hf-cache'; "
    "os.environ['HF_HUB_DISABLE_XET']='1'; "
    "from huggingface_hub import snapshot_download; "
    "from transformers import AutoImageProcessor, AutoModelForImageClassification; "
    "from raiw_source_classify import SourceClassifier; "
    "smaug_dir = snapshot_download('abacusai/Smaug-AI-Image-Detector'); "
    "sys.path.insert(0, smaug_dir); "
    "from smaug_image_detect import SmaugImageDetect; "
    "SmaugImageDetect.from_pretrained('abacusai/Smaug-AI-Image-Detector'); "
    "models = ["
    "'Ateeqq/ai-vs-human-image-detector', "
    "'prithivMLmods/AI-vs-Deepfake-vs-Real', "
    "'prithivMLmods/Deep-Fake-Detector-v2-Model', "
    "'prithivMLmods/deepfake-detector-model-v1'"
    "]; "
    "[ (AutoImageProcessor.from_pretrained(m), AutoModelForImageClassification.from_pretrained(m)) for m in models ]; "
    "SourceClassifier.from_pretrained('wiltodelta/raiw-source-classify'); "
    "urllib.request.urlretrieve("
    "'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', "
    "'/opt/veriscan-hf-cache/face_detection_yunet_2023mar.onnx'"
    "); "
    "print('Preloaded VeriScan v3.3.0 Smaug + Dual-Face + YuNet models')"
)

base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "ca-certificates")
)
torch_image = (
    base_image.pip_install("torch", "torchvision")
    if MODAL_GPU
    else base_image.pip_install(
        "torch",
        "torchvision",
        index_url="https://download.pytorch.org/whl/cpu",
    )
)

image = (
    torch_image
    .pip_install(
        "raiw-source-classify>=0.13.0",
        "transformers>=4.44.0",
        "sentence-transformers[image]>=3.0.0",
    )
    .pip_install_from_requirements(str(REQUIREMENTS_PATH))
    .env(
        {
            "ENV": "production",
            "HF_HOME": HF_CACHE_DIR,
            "VERISCAN_YUNET_PATH": f"{HF_CACHE_DIR}/face_detection_yunet_2023mar.onnx",
            "HF_HUB_DISABLE_XET": "1",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .run_commands(f'python -c "{PRELOAD_MODELS_SCRIPT}"')
    .add_local_dir(
        str(BACKEND_DIR),
        remote_path="/app",
        ignore=[
            "venv",
            ".venv",
            "__pycache__",
            "*.pyc",
            "*.pyo",
            ".pytest_cache",
            ".env",
            ".env.*",
            "firebase-service-account.json",
            "*firebase-adminsdk*.json",
            "*.db",
            "*.sqlite",
            "*.sqlite3",
            "tests",
        ],
    )
)


@app.function(
    image=image,
    secrets=[veriscan_secrets],
    volumes={VOLUME_CACHE_DIR: model_cache_volume},
    gpu=MODAL_GPU,
    memory=8192,
    cpu=2.0,
    timeout=300,
    scaledown_window=180,
)
@modal.asgi_app()
def fastapi_app():
    """Mount and return the existing VeriScan FastAPI ASGI application."""
    import sys

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from main import app as web_app

    return web_app
