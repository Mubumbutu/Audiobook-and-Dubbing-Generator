from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
BACKENDS = {
    "nvidia/Real-time_RE-USE": "re-use.py",
    "nvidia/NVIDIA-NemotronLabs-RE-USE": "re-use.py",
    "TigreGotico/audiosronnx-lavasr": "lavasr.py",
    "cstr/Sidon-GGUF": "sidon.py",
    "mhavo/mossformer2-sr-48k-onnx": "mossformer2_sr.py",
}
