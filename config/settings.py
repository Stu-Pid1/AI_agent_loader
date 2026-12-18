import os
from pathlib import Path
from dotenv import load_dotenv

from config import model_root

load_dotenv()

_USER_SETTINGS_FILE = model_root.SETTINGS_FILE


class Settings:
    APP_TITLE = "AI Agent Loader"
    APP_VERSION = "0.1.0"
    SERVER_PORT = 7860

    HF_TOKEN = os.getenv("HF_TOKEN", None)
    HF_HOME = os.getenv("HF_HOME", None)

    # Where all models live (see config/model_root.py): /run/media/stu/fast_1T_a/AI on Linux,
    # G:\\AI on Windows, unless changed in the web interface. Ollama uses <this>/ollama/models.
    DEFAULT_CACHE_DIR: Path = model_root.configured_root(_USER_SETTINGS_FILE)

    @classmethod
    def apply_download_dir(cls, path: str) -> Path:
        """Persist the same cache path to all relevant HF environment variables."""
        new_path = Path(path).expanduser().resolve()
        new_path.mkdir(parents=True, exist_ok=True)
        cls.DEFAULT_CACHE_DIR = new_path

        for key in (
            "HF_HOME",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "TRANSFORMERS_CACHE",
        ):
            os.environ[key] = str(new_path)

        os.environ["HF_HOME"] = str(new_path)
        os.environ["HF_HUB_CACHE"] = str(new_path)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(new_path)
        os.environ["TRANSFORMERS_CACHE"] = str(new_path)
        return new_path

    SUPPORTED_PIPELINE_TAGS = [
        "text-generation",
        "text2text-generation",
        "image-text-to-text",
        "video-text-to-text",
        "audio-text-to-text",
        "document-question-answering",
        "visual-question-answering",
        "image-to-text",
        "text-to-image",
        "text-to-video",
        "text-classification",
        "sentiment-analysis",
        "zero-shot-classification",
        "token-classification",
        "ner",
        "automatic-speech-recognition",
        "text-to-speech",
        "text-to-audio",
        "audio-to-audio",
        "image-classification",
        "object-detection",
        "summarization",
        "translation",
    ]

    SUPPORTED_LIBRARIES = [
        "transformers",
        "diffusers",
        "llama-cpp-python",
    ]

    SEARCH_SORT_OPTIONS = {
        "Downloads": "downloads",
        "Likes": "likes",
        "Last Modified": "last_modified",
        "Trending": "trending_score",
        "Newest": "created_at",
    }

    DEFAULT_SEARCH_LIMIT = 20
    MAX_SEARCH_LIMIT = 100

    @classmethod
    def set_download_dir(cls, path: str) -> Path:
        """Persist a new download directory and apply it immediately.
        Raises ValueError for a Windows path on Linux, a relative path or an unwritable folder."""
        from utils.model_folders import check_folder
        new_path = cls.apply_download_dir(str(check_folder(path)))
        model_root.save_root(new_path, _USER_SETTINGS_FILE)
        return new_path


try:
    Settings.apply_download_dir(str(Settings.DEFAULT_CACHE_DIR))
except OSError as _e:   # e.g. the models drive isn't mounted yet: start anyway, say why
    import logging
    logging.getLogger("ai_agent_loader.settings").warning(
        f"Models folder {Settings.DEFAULT_CACHE_DIR} is not available ({_e}). "
        "Mount the drive or pick another folder in Settings.")
