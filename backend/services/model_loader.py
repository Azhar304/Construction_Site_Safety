import os
import urllib.request


def _download(url: str, path: str) -> str:
    if os.path.isfile(path):
        return path

    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading model to {path}...")
    urllib.request.urlretrieve(url, path)
    print("Download complete.")

    return path


def ensure_site_model() -> str:
    from backend.core.config import SITE_MODEL_PATH, SITE_MODEL_URL

    return _download(SITE_MODEL_URL, SITE_MODEL_PATH)


def ensure_gear_model() -> str:
    from backend.core.config import GEAR_MODEL_PATH, GEAR_MODEL_URL

    return _download(GEAR_MODEL_URL, GEAR_MODEL_PATH)
