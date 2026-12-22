import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = APP_DIR.parent
DATA_DIR = APP_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
MODELS_DIR = ROOT_DIR / "models"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
load_dotenv(ROOT_DIR / ".env")


def _secret_key():
    key = os.getenv("MEDVISION_SECRET_KEY")
    if key:
        return key
    path = DATA_DIR / "secret.key"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(48))
    return path.read_text().strip()


SECRET_KEY = _secret_key()
ALGORITHM = "HS256"
TOKEN_MINUTES = int(os.getenv("MEDVISION_TOKEN_MINUTES", "480"))
DATABASE_URL = os.getenv("MEDVISION_DATABASE_URL", f"sqlite:///{(DATA_DIR / 'medvision.db').as_posix()}")
ROLES = ("medecin", "admin")
MAX_UPLOAD_MB = int(os.getenv("MEDVISION_MAX_UPLOAD_MB", "15"))
DEFAULT_MODEL = os.getenv("MEDVISION_DEFAULT_MODEL", "densenet121-none")
MIN_PROBA_HIGH = float(os.getenv("MEDVISION_MIN_PROBA_HIGH", "0.20"))
MIN_PROBA_WATCH = float(os.getenv("MEDVISION_MIN_PROBA_WATCH", "0.05"))
