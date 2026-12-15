from __future__ import annotations

import argparse
import json
import os
import unittest
from pathlib import Path

from NumNormalizer.api import get_normalizer, supported_languages


def main() -> int:
    parser = argparse.ArgumentParser(prog="number-normalizer")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check")
    tests_parser = subparsers.add_parser("test")
    tests_parser.add_argument("-v", "--verbose", action="store_true")
    tests_parser.add_argument("--native", action="store_true")
    subparsers.add_parser("probe-german")
    subparsers.add_parser("probe-derbi")
    args = parser.parse_args()

    if args.command == "check":
        normalizer = get_normalizer()
        print(json.dumps({"languages": supported_languages(), **normalizer.diagnostics()}, ensure_ascii=False, indent=2))
        return 0
    if args.command == "test":
        tests_dir = Path(__file__).resolve().parents[2] / "tests"
        if args.native:
            os.environ["NUMBER_NORMALIZER_NATIVE_TESTS"] = "1"
            pattern = "test_native_*.py"
        else:
            pattern = "test_*.py"
        suite = unittest.defaultTestLoader.discover(str(tests_dir), pattern=pattern)
        result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite)
        return 0 if result.wasSuccessful() else 1
    if args.command == "probe-german":
        from NumNormalizer.languages.de.morphology import UralicGermanMorphology
        root = Path(__file__).resolve().parents[2]
        model_home = root / "models" / "number_normalizer" / "uralic_home"
        backend = UralicGermanMorphology(model_home)
        result = backend.probe()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("available") else 2
    if args.command == "probe-derbi":
        from NumNormalizer.engine.models import GrammaticalRequest
        from NumNormalizer.languages.de.derbi_backend import DerbiGermanInflector
        backend = DerbiGermanInflector()
        if not backend._load():
            print(json.dumps(backend.diagnostics(), ensure_ascii=False, indent=2))
            return 2
        cases = [
            ("erste", GrammaticalRequest("de", "ordinal", "nom", "Masc", "Sing", features={"declension": "weak"}), "erste"),
            ("erste", GrammaticalRequest("de", "ordinal", "acc", "Masc", "Sing", features={"declension": "weak"}), "ersten"),
            ("erste", GrammaticalRequest("de", "ordinal", "dat", "Masc", "Sing", features={"declension": "weak"}), "ersten"),
            ("erste", GrammaticalRequest("de", "ordinal", "nom", "Masc", "Sing", features={"declension": "strong"}), "erster"),
            ("erste", GrammaticalRequest("de", "ordinal", "nom", "Fem", "Sing", features={"declension": "strong"}), "erste"),
            ("erste", GrammaticalRequest("de", "ordinal", "nom", "Neut", "Sing", features={"declension": "strong"}), "erstes"),
        ]
        results = []
        for lemma, request, expected in cases:
            actual = backend.inflect_ordinal(lemma, request)
            results.append({"case": request.grammatical_case, "gender": request.gender, "declension": request.features.get("declension"), "expected": expected, "actual": actual, "passed": actual == expected})
        print(json.dumps({"backend": backend.diagnostics(), "tests": results}, ensure_ascii=False, indent=2))
        return 0 if all(item["passed"] for item in results) else 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
