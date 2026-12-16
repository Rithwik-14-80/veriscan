"""Modal serverless ASGI deployment entrypoint for the VeriScan FastAPI backend."""

from pathlib import Path

import modal

BACKEND_DIR = Path(__file__).resolve().parent
REQUIREMENTS_PATH = BACKEND_DIR / "requirements.txt"
HF_CACHE_DIR = "/root/.cache/huggingface"

app = modal.App("veriscan-backend")

model_cache_volume = modal.Volume.from_name(
    "veriscan-model-cache",
    create_if_missing=True,
)

veriscan_secrets = modal.Secret.from_name("veriscan-secrets")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "ca-certificates")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("raiw-source-classify>=0.13.0")
    .pip_install_from_requirements(str(REQUIREMENTS_PATH))
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_DISABLE_XET": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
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
    volumes={HF_CACHE_DIR: model_cache_volume},
    memory=8192,
    cpu=2.0,
    timeout=300,
    scaledown_window=120,
)
@modal.asgi_app()
def fastapi_app():
    """Mount and return the existing VeriScan FastAPI ASGI application."""
    import sys

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from main import app as web_app

    return web_app
