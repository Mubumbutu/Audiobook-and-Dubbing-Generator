from pathlib import Path
from typing import Dict, List, Tuple

from ner_engines import (
    NER_HF_CACHE_DIR,
    NER_MODELS_DIR,
    NER_BATCH_SIZE,
    NerBackend,
    NerProvider,
    register_provider,
)

MODEL_REPO = "urchade/gliner_multi-v2.1"
MODEL_ID = "gliner_multi-v2.1"
MODEL_LABEL = "urchade/gliner_multi-v2.1 (multilingual, ~1.2 GB)"

GLINER_LABELS = ["person", "organization", "location", "product", "event", "work of art"]
GLINER_LABEL_MAP = {
    "person": "PERSON",
    "organization": "ORG",
    "location": "LOC",
    "product": "PRODUCT",
    "event": "EVENT",
    "work of art": "WORK_OF_ART",
}


class GlinerMulti21Provider(NerProvider):
    provider_id = "gliner_multi_2_1"
    display_name = "GLiNER multilingual v2.1"
    module_name = "gliner_multi_2_1_backend"
    installer_script = "install_ner.bat"
    venv_name = "venv_gliner_multi_2_1"

    def models(self) -> List[Tuple[str, str]]:
        return [(MODEL_ID, MODEL_LABEL)]

    def model_dir(self, model_id: str) -> Path:
        return NER_MODELS_DIR / (model_id or MODEL_ID)

    def default_labels(self) -> List[str]:
        return list(GLINER_LABELS)

    def label_map(self) -> Dict[str, str]:
        return dict(GLINER_LABEL_MAP)

    def model_files_present(self, model_id: str) -> bool:
        directory = self.model_dir(model_id)
        if not (directory / "gliner_config.json").is_file():
            return False
        return any(
            (directory / name).is_file()
            for name in ("pytorch_model.bin", "model.safetensors")
        )


class GlinerBackend(NerBackend):
    def __init__(self, model_dir: str, device: str, options: Dict):
        self.model_dir = model_dir
        self.requested_device = (device or "cpu").lower()
        self.options = options or {}
        self.batch_size = int(self.options.get("batch_size") or NER_BATCH_SIZE)
        self.device_used = "cpu"
        self.note = ""
        self.model = None
        self._torch = None

    def load(self) -> None:
        import torch
        from gliner import GLiNER

        self._torch = torch
        device = "cpu"
        if self.requested_device == "cuda":
            if torch.cuda.is_available():
                device = "cuda"
            else:
                self.note = "CUDA requested but not available; NER runs on CPU."
        self.device_used = device

        model = GLiNER.from_pretrained(
            self.model_dir,
            local_files_only=True,
            map_location=device,
            cache_dir=str(NER_HF_CACHE_DIR),
        )
        if hasattr(model, "eval"):
            model.eval()
        self.model = model

    def predict_batch(
        self,
        texts: List[str],
        labels: List[str],
        threshold: float,
        languages: List[str],
    ) -> List[List[Dict]]:
        if self.model is None:
            raise RuntimeError("GLiNER model is not loaded.")
        with self._torch.no_grad():
            inference = getattr(self.model, "inference", None)
            if callable(inference):
                output = inference(
                    list(texts),
                    list(labels),
                    threshold=float(threshold),
                    batch_size=self.batch_size,
                )
            elif hasattr(self.model, "batch_predict_entities"):
                output = self.model.batch_predict_entities(
                    list(texts), list(labels), threshold=float(threshold)
                )
            else:
                output = [
                    self.model.predict_entities(text, list(labels), threshold=float(threshold))
                    for text in texts
                ]

        normalized: List[List[Dict]] = []
        for per_text in output:
            normalized.append([
                {
                    "text": entity.get("text"),
                    "label": entity.get("label"),
                    "start": entity.get("start"),
                    "end": entity.get("end"),
                    "score": entity.get("score"),
                }
                for entity in per_text
            ])
        return normalized

    def release(self) -> None:
        self.model = None
        try:
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
        except Exception:
            pass


def create_backend(model_dir: str, device: str, options: Dict) -> NerBackend:
    return GlinerBackend(model_dir, device, options)


register_provider(GlinerMulti21Provider())
