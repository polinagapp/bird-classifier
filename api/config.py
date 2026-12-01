import os
from dotenv import load_dotenv

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "model/model.pth")
CLASSES_PATH = os.getenv("CLASSES_PATH", "model/classes.json")
API_USER = os.getenv("API_USER", "admin")
API_PASSWORD = os.getenv("API_PASSWORD", "secret")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "5"))