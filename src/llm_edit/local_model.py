"""Local GGUF model identity, verification and CPU inference configuration."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = 'Qwen/Qwen2.5-1.5B-Instruct-GGUF'
MODEL_REVISION = '91cad51170dc346986eccefdc2dd33a9da36ead9'
MODEL_FILE = 'qwen2.5-1.5b-instruct-q4_k_m.gguf'
MODEL_SHA256 = '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'
MODEL_SIZE = 1117320736
DEFAULT_MODEL = ROOT/'.cache'/'llm'/MODEL_FILE
MODEL_URL = f'https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILE}'
STRONG_REPO = 'bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF'
STRONG_REVISION = 'ae44f08e1392f39c0e474af10c3ff8355c8b6688'
STRONG_FILE = 'Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
STRONG_SHA256 = '2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e'
STRONG_SIZE = 2497280736
STRONG_MODEL = ROOT/'.cache'/'llm'/STRONG_FILE
STRONG_URL = f'https://huggingface.co/{STRONG_REPO}/resolve/{STRONG_REVISION}/{STRONG_FILE}'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_model(path):
    path = Path(path)
    if not path.is_file():
        profile = ' --profile strong' if path.resolve() == STRONG_MODEL.resolve() else ''
        raise ValueError('Lokales Modell fehlt. Einmalig einrichten: python -m src.llm_edit.setup'+profile)
    if path.resolve() == DEFAULT_MODEL.resolve():
        if path.stat().st_size != MODEL_SIZE or sha256(path) != MODEL_SHA256:
            raise ValueError('Lokales Modell unvollständig oder Prüfsumme falsch. Einrichtung erneut ausführen.')
    elif path.resolve() == STRONG_MODEL.resolve():
        if path.stat().st_size != STRONG_SIZE or sha256(path) != STRONG_SHA256:
            raise ValueError('Qwen3-Modell unvollständig oder Prüfsumme falsch. Einrichtung erneut ausführen.')
    elif path.suffix.lower() != '.gguf':
        raise ValueError('--model erwartet eine lokale GGUF-Datei.')
    return path


@lru_cache(maxsize=1)
def load_model(path, n_ctx=8192):
    path = verify_model(path)
    try:
        from llama_cpp import Llama
    except ImportError as error:
        raise ValueError('Lokale LLM-Laufzeit fehlt. Einrichten: uv sync --extra local-llm --locked') from error
    return Llama(model_path=str(path), chat_format='chatml', n_ctx=n_ctx, n_batch=128,
                 n_threads=min(4, os.cpu_count() or 1), n_gpu_layers=0,
                 use_mmap=True, seed=42, verbose=False)
