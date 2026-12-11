"""Stdio worker entry point for the version-isolated GLiNER N13 runtime."""

from __future__ import annotations

import contextlib
import json
import resource
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from app.domain.ner_input import NerInput
from app.ml.gliner_onnx import GlInerOnnx
from app.ml.ner_manifest import MANIFEST, read_json


def main() -> None:
    """Read only the NER input pair and return validated, unmodified model results."""
    model_path = Path(sys.argv[1])
    output = sys.stdout

    def send(data: object) -> None:
        print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=output, flush=True)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            model = GlInerOnnx(model_path, read_json(model_path / MANIFEST)["config"], int(sys.argv[2]))
    except Exception as exc:
        # Startup details concern the local artifacts and their dependencies.
        send({"startup_error": f"{type(exc).__name__}: {exc}"})
        return
    send({"ready": True})
    for line in sys.stdin:
        start = perf_counter()
        try:
            req, skills = json.loads(line)
            inp = NerInput.from_fields(req, skills)
            with contextlib.redirect_stdout(sys.stderr):
                spans = model.predict(inp)
            usage = resource.getrusage(resource.RUSAGE_SELF)
            send(
                {
                    "spans": [asdict(span) for span in spans],
                    "windows": model.windows,
                    "seconds": perf_counter() - start,
                    "rss_mib": usage.ru_maxrss / 1024,
                    "cpu_seconds": usage.ru_utime + usage.ru_stime,
                }
            )
        except Exception as exc:
            # Runtime diagnostics must not contain input text or tokenizer payload.
            send({"error": type(exc).__name__})


if __name__ == "__main__":
    main()
