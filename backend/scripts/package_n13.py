"""Verify and atomically package the private N13 FP32 model from research artifacts."""

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain.ner_input import CLASSES, NerInput
from app.ml.artifacts import fingerprint
from app.ml.gliner_onnx import GlInerOnnx
from app.ml.ner_manifest import MANIFEST, RUN_ID, RUNTIME, WINDOWS, file_digest, load_manifest, read_json, verify_files

# Published signature of the owner's tested export; the notebook takes the first
# 16 hex characters of SHA256 of sorted JSON (with default separators).
TESTED_EXPORT = "05b5a54db56fb794"


def check_graph(path, files):
    import onnx
    from onnx.external_data_helper import _get_all_tensors

    model = onnx.load(path, load_external_data=False)
    for tensor in _get_all_tensors(model):
        if tensor.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8):
            raise ValueError("Экспорт N13 содержит INT8/UINT8 тензор")
        for entry in tensor.external_data:
            if entry.key == "location" and entry.value not in files:
                raise ValueError("Неучтённый файл внешних весов ONNX")
    graph = model.graph
    inputs = {value.name: value for value in graph.input}
    if (
        not any(imp.domain in ("", "ai.onnx") and imp.version == 19 for imp in model.opset_import)
        or any("quantiz" in node.op_type.lower() or node.op_type.endswith("Integer") for node in graph.node)
        or not {"input_ids", "attention_mask", "span_idx", "span_mask"} <= inputs.keys()
        or not all(dim.dim_param for dim in inputs["input_ids"].type.tensor_type.shape.dim)
        or not any(
            out.name == "logits" and out.type.tensor_type.elem_type == onnx.TensorProto.FLOAT for out in graph.output
        )
    ):
        raise ValueError("Граф N13 не соответствует FP32 opset 19 с динамическим входом")
    del model, graph, inputs
    gc.collect()
    onnx.checker.check_model(str(path))


def package(run, export, out):
    experiment = read_json(run / "experiment.json")
    completed = read_json(run / "completed.json")
    sig = completed["signature"]
    config = {
        k: experiment[k] for k in ("run_id", "model", "seed", "checkpoint", "language", "gliner", "threshold", *WINDOWS)
    }
    config["labels"] = [[k, experiment["label_map"][k]] for k in CLASSES]
    if (
        completed["status"] != "completed"
        or sig["id"] != "N13"
        or config["run_id"] != RUN_ID
        or any(sig[k] != experiment[k] for k in ("model", "seed", "gliner", "language", "data_hashes", *WINDOWS))
        or sig["label_variants"][config["language"]] != experiment["label_map"]
        or experiment["precision"] != "fp32"
    ):
        raise ValueError("Не подтверждён завершённый запуск N13")
    checkpoint = run / experiment["checkpoint"]
    if export is not None:
        source = read_json(export / "export_manifest.json")
        signature = source["signature"]
        import hashlib

        signature_id = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[
            :16
        ]
        if (
            signature_id != TESTED_EXPORT
            or signature["config"] != experiment
            or signature["export_schema"] != "fp32_cpu_v1"
            or signature["opset"] != 19
            or signature["transformers"] != RUNTIME["transformers"]
            or signature["ort"] != RUNTIME["onnxruntime"]
            or signature["gliner"] != RUNTIME["gliner"]
        ):
            raise ValueError(f"Непроверенный экспорт N13: {signature_id}")
        verify_files(export, source["files"], manifest="export_manifest.json")
    else:
        source = None
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".n13-", dir=out.parent))
    try:
        if source is not None:
            for name in source["files"]:
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(export / name, target)
            if any(file_digest(checkpoint / name) != sha for name, sha in source["signature"]["checkpoint"].items()):
                raise ValueError("Экспорт не соответствует контрольным суммам обученного checkpoint")
            origin = fingerprint(source["signature"])
        else:
            from gliner import GLiNER

            gm = (
                GLiNER.from_pretrained(
                    str(checkpoint),
                    max_length=config["word_limit"],
                    max_width=config["width"],
                    strict=True,
                    map_location="cpu",
                    local_files_only=True,
                )
                .cpu()
                .float()
                .eval()
            )
            gm.export_to_onnx(
                save_dir=stage,
                onnx_filename="model.onnx",
                quantize=False,
                opset=19,
                labels=[value for _, value in config["labels"]],
                text="ТРЕБОВАНИЯ: Высшее образование. Опыт работы от 3 лет. Знание Python. НАВЫКИ: Ответственность.",
            )
            del gm
            gc.collect()
            origin = fingerprint({p.name: file_digest(p) for p in checkpoint.iterdir() if p.is_file()})
        files = {path.relative_to(stage).as_posix(): file_digest(path) for path in stage.rglob("*") if path.is_file()}
        if source is not None and files != source["files"]:
            raise ValueError("Контрольные суммы после копирования отличаются от экспорта")
        check_graph(stage / "model.onnx", files)
        manifest = {
            "schema": "cvfit-n13-onnx-v1",
            "config": config,
            "runtime": RUNTIME,
            "files": files,
            "export": {"precision": "fp32", "opset": 19, "source_signature": origin},
            "validation_sha256": experiment["data_hashes"]["ner_validation.jsonl"],
        }
        (stage / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        identity, _ = load_manifest(stage)
        model = GlInerOnnx(stage, config, threads=4)
        for text, skills, min_windows in (
            ("Знание Python", ("Python",), 1),
            ("Высшее образование. " * 75, ("Английский",), 1),
            ("Опыт работы от 3 лет. " * 125, ("Python", "", "Python"), 2),
        ):
            model.predict(NerInput(text, skills))
            if model.windows < min_windows:
                raise RuntimeError("Не выполнена проверка окон GLiNER")
        stage.chmod(0o755)
        stage.rename(out)
        return identity
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--export", type=Path, help="Reuse the tested FP32 export")
    modes.add_argument("--from-checkpoint", action="store_true", help="Export the trained checkpoint on CPU")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(package(args.run.resolve(), args.export.resolve() if args.export else None, args.output.resolve()))
