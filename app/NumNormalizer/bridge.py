from __future__ import annotations

import json
import sys
import traceback
from typing import Any

from NumNormalizer.api import convert_numbers_in_text, detect_language, get_normalizer


def _handle(request: dict[str, Any]) -> dict[str, Any]:
    action = request.get("action")
    if action == "normalize":
        value = convert_numbers_in_text(
            str(request.get("text", "")),
            str(request.get("language", "unknown")),
            request.get("options"),
        )
        return {"result": value}
    if action == "detect_language":
        return {"result": detect_language(str(request.get("text", "")), request.get("settings"))}
    if action == "diagnostics":
        return {"result": get_normalizer().diagnostics()}
    if action == "shutdown":
        return {"shutdown": True}
    raise ValueError(f"Unsupported bridge action: {action}")


def worker() -> int:
    for line in sys.stdin:
        try:
            request = json.loads(line)
            response = _handle(request)
        except Exception as exc:
            response = {"error": str(exc), "traceback": traceback.format_exc(limit=4)}
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        if response.get("shutdown"):
            break
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        return worker()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
