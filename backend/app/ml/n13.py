"""Backend adapter for a single persistent, offline GLiNER worker."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from select import select
from threading import Lock
from time import perf_counter
from typing import Any

from app.domain.models import NormalizedVacancy, VacancyRequirement
from app.domain.ner_input import NerInput
from app.ml.ner_manifest import load_manifest
from app.ml.ner_result import RawSpan, decode_spans, logical_requirements

STARTUP_TIMEOUT_SECONDS = 300
PREDICTION_TIMEOUT_SECONDS = 120


def _remaining(deadline: float) -> float:
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise TimeoutError("Истекло время ожидания worker GLiNER N13")
    return remaining


class N13RequirementExtractor:
    """Isolate GLiNER's Transformers 4.x environment from the other ML models."""

    def __init__(self, path: str, python: str, threads: int) -> None:
        """Check artifacts and start one ORT session, reporting startup failures."""
        model = Path(path).resolve()
        self.version, self.config = load_manifest(model)
        interpreter = os.path.abspath(os.path.expanduser(python)) if os.sep in python else python
        self._command = [interpreter, "-m", "app.ml.ner_worker", str(model), str(threads)]
        self._env = os.environ | {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONIOENCODING": "utf-8",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        self._env.pop("PYTHONPATH", None)  # Keep the worker on its own pinned Transformers runtime.
        self._lock = Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._response_buffer = bytearray()
        self.windows = 0
        self.inference_seconds = 0.0
        self.peak_rss_mib = 0.0
        self.cpu_seconds = 0.0
        self._start()

    def _start(self) -> None:
        self._process = subprocess.Popen(  # noqa: S603
            self._command,
            cwd=Path(__file__).resolve().parents[2],
            env=self._env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        try:
            if self._process.stdin is None or self._process.stdout is None:
                raise RuntimeError("Канал GLiNER N13 недоступен")
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
            response = self._read(perf_counter() + STARTUP_TIMEOUT_SECONDS)
            if response.get("ready") is not True:
                raise RuntimeError(f"Не загрузился GLiNER N13: {response.get('startup_error', 'протокол запуска')}")
        except BaseException:
            self.close()
            raise

    def _read(self, deadline: float) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdout is None:
            raise RuntimeError("Канал GLiNER N13 недоступен")
        buffer = self._response_buffer
        while (end := buffer.find(b"\n")) < 0:
            ready, _, _ = select([process.stdout], [], [], _remaining(deadline))
            if not ready:
                raise TimeoutError("Истекло время чтения ответа GLiNER N13")
            chunk = process.stdout.read(65536)
            if chunk == b"":
                raise RuntimeError("Процесс GLiNER N13 завершился без ответа")
            if chunk is not None:
                buffer.extend(chunk)
        line = buffer[:end]
        del buffer[: end + 1]
        result = json.loads(line.decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("Некорректный ответ процесса GLiNER N13")
        return result

    def _request(self, inp: NerInput, deadline: float) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdin is None:
            raise RuntimeError("Канал GLiNER N13 недоступен")
        data = (json.dumps([inp.requirements_raw, inp.skills_raw], ensure_ascii=False) + "\n").encode()
        pending = memoryview(data)
        while pending:
            _, ready, _ = select([], [process.stdin], [], _remaining(deadline))
            if not ready:
                raise TimeoutError("Истекло время передачи входа GLiNER N13")
            written = process.stdin.write(pending)
            pending = pending[written or 0 :]
        return self._read(deadline)

    def predict_raw(self, inp: NerInput) -> list[RawSpan]:
        """Obtain only raw spans, with no vacancy identity, metadata or gold sent to the worker."""
        with self._lock:
            self.windows, self.inference_seconds = 0, 0.0
            if inp.empty:
                return []
            if self._process is None or self._process.poll() is not None:
                self.close()
                self._start()
            start = perf_counter()
            try:
                response = self._request(inp, start + PREDICTION_TIMEOUT_SECONDS)
            except (OSError, RuntimeError, ValueError):
                process = self._process
                if process is not None and process.poll() is None:
                    process.kill()
                self.close()
                raise
            if "error" in response:
                raise RuntimeError(f"Ошибка обработки GLiNER N13: {response['error']}")
            result = decode_spans(response["spans"], inp)
            self.windows = int(response["windows"])
            self.inference_seconds = perf_counter() - start
            self.peak_rss_mib = float(response["rss_mib"])
            self.cpu_seconds = float(response["cpu_seconds"])
            return result

    def extract(self, vacancy: NormalizedVacancy) -> list[VacancyRequirement]:
        """Map one vacancy into logical requirements."""
        return list(logical_requirements(vacancy.ner_input, self.predict_raw(vacancy.ner_input)))

    def extract_many(self, vacancies: Sequence[NormalizedVacancy]) -> list[list[VacancyRequirement]]:
        """Process vacancies sequentially outside the persistent cache entry point."""
        return [self.extract(vacancy) for vacancy in vacancies]

    def close(self) -> None:
        """Stop the worker and reclaim all runtime resources."""
        process, self._process = self._process, None
        self._response_buffer.clear()
        if process is None:
            return
        if process.stdin:
            with suppress(BrokenPipeError):
                process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            if process.stdout:
                process.stdout.close()
