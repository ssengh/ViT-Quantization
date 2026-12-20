import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent.parent


def project_path(path):
    path = (ROOT / path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Output must be inside {ROOT}: {path}")
    return path


def configure_caches():
    cache = project_path(".cache")
    for key, name in {
        "XDG_CACHE_HOME": "xdg",
        "TORCH_HOME": "torch",
        "HF_HOME": "huggingface",
        "HF_HUB_CACHE": "huggingface/hub",
        "HF_XET_CACHE": "huggingface/xet",
        "PIP_CACHE_DIR": "pip",
        "TMPDIR": "tmp",
        "MPLCONFIGDIR": "matplotlib",
    }.items():
        directory = cache / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    os.environ["HF_TOKEN_PATH"] = str(cache / "huggingface" / "token")


def atomic_text(path, content):
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def hash_file(path, algorithm="sha256"):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def stable_hash(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()
