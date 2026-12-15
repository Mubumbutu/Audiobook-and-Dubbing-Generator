from __future__ import annotations

import argparse
import os
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = APP_ROOT / "models" / "number_normalizer" / "stanza_resources"
URALIC_HOME = APP_ROOT / "models" / "number_normalizer" / "uralic_home"
DEFAULT_LANGUAGES = ("pl", "en", "de")


def download_stanza_models(languages: list[str], model_dir: str | Path = MODEL_DIR) -> None:
    try:
        import stanza
    except Exception as exc:
        raise RuntimeError("Stanza is not installed in this environment.") from exc

    target = Path(model_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    os.environ["STANZA_RESOURCES_DIR"] = str(target)

    for language in languages:
        code = language.lower().replace("_", "-").split("-")[0]
        if not code:
            continue
        print(f"Downloading Stanza models: {code}", flush=True)
        stanza.download(
            code,
            processors="tokenize,pos,lemma,depparse",
            model_dir=str(target),
            verbose=True,
        )
        pipeline = stanza.Pipeline(
            lang=code,
            processors="tokenize,pos,lemma,depparse",
            dir=str(target),
            use_gpu=False,
            download_method=None,
            logging_level="ERROR",
            verbose=False,
        )
        probe = pipeline("Number model verification 123.")
        sentences = getattr(probe, "sentences", None) or []
        words = [word for sentence in sentences for word in getattr(sentence, "words", [])]
        if not words or not any(getattr(word, "upos", None) for word in words):
            raise RuntimeError(f"Stanza model verification did not produce POS-tagged words for {code}.")
        if not any(getattr(word, "deprel", None) for word in words):
            raise RuntimeError(f"Stanza model verification did not produce dependency parses for {code}.")
        print(f"Ready and verified: {code}", flush=True)


def download_spacy_model(model_name: str = "de_core_news_sm") -> None:
    try:
        import spacy
        from spacy.cli import download
    except Exception as exc:
        raise RuntimeError("spaCy is not installed in this environment.") from exc
    print(f"Downloading spaCy model: {model_name}", flush=True)
    download(model_name)
    spacy.load(model_name)
    print(f"Ready: {model_name}", flush=True)


def download_uralic_models(languages: list[str], home_dir: str | Path = URALIC_HOME) -> None:
    target = Path(home_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(target)
    os.environ["USERPROFILE"] = str(target)
    os.environ["NUMBER_NORMALIZER_URALIC_HOME"] = str(target)

    try:
        from uralicNLP import uralicApi
    except Exception as exc:
        raise RuntimeError("UralicNLP is not installed in this environment.") from exc

    for language in languages:
        code = language.lower()
        print(f"Downloading UralicNLP morphology model: {code}", flush=True)
        uralicApi.download(code)
        try:
            info = uralicApi.model_info(code)
            if info:
                print(info, flush=True)
        except Exception:
            pass
        if code == "deu":
            from NumNormalizer.languages.de.morphology import UralicGermanMorphology
            backend = UralicGermanMorphology(target)
            status = backend.diagnostics()
            print(status, flush=True)
            if not status.get("model_installed"):
                raise RuntimeError("The German transducers were downloaded, but UralicNLP did not detect them in the configured model directory.")
        print(f"Ready: {code}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local language resources for NumberNormalizer.")
    subparsers = parser.add_subparsers(dest="action", required=True)

    stanza_parser = subparsers.add_parser("stanza")
    stanza_parser.add_argument("languages", nargs="*", default=list(DEFAULT_LANGUAGES))
    stanza_parser.add_argument("--model-dir", default=str(MODEL_DIR))

    uralic_parser = subparsers.add_parser("uralic")
    uralic_parser.add_argument("languages", nargs="*", default=["deu"])
    uralic_parser.add_argument("--home-dir", default=str(URALIC_HOME))

    spacy_parser = subparsers.add_parser("spacy")
    spacy_parser.add_argument("model", nargs="?", default="de_core_news_sm")

    args = parser.parse_args()
    if args.action == "stanza":
        download_stanza_models(args.languages, args.model_dir)
        return 0
    if args.action == "uralic":
        download_uralic_models(args.languages, args.home_dir)
        return 0
    if args.action == "spacy":
        download_spacy_model(args.model)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
