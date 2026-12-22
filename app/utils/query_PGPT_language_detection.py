import os
import requests
from loguru import logger
from pydantic import BaseModel


class DetectedLanguage(BaseModel):
    lang_code: str
    score: float


BASE_URL = os.environ.get("LANGUAGE_API_URL", "").rstrip("/") + "/"


def get_available_languages():
    """Fetch available languages from the API."""
    try:
        response = requests.get(BASE_URL + "languages")
        if response.status_code == 200:
            data = response.json()
            return data
    except Exception as e:
        logger.error("An error occurred:", e)


def detect_language(text: str) -> DetectedLanguage:
    """Detect the language of the given text using the API."""
    payload = {"text": text}
    headers = {"Content-Type": "application/json"}
    try:
        response = requests.post(BASE_URL + "detect_language", json=payload, headers=headers)
        if response.status_code == 200:
            data = response.json()

            return DetectedLanguage(**data)
    except Exception as e:
        logger.error("An error occurred:", e)
