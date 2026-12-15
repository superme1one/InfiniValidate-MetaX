#!/usr/bin/env python3
"""Deterministic InfiniLM exact-token gate with a frozen v2 golden artifact.

Reference capture and comparison are deliberately separate modes.  Capture
creates a provenance-bound golden file but never reports gate acceptance.
Compare requires an existing golden, runs the same request at least three
times, first checks repeatability in the current environment, and only then
compares token IDs and decoded text with the frozen reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


GOLDEN_SCHEMA_VERSION = 2
RESULT_SCHEMA_VERSION = 2
GOLDEN_ARTIFACT_TYPE = "infinilm_exact_token_golden"
RESULT_ARTIFACT_TYPE = "infinilm_exact_token_gate_result"
GATE_ID = "model_exact_token_v2"

EXIT_OK = 0
EXIT_REFERENCE_INVALID = 2
EXIT_IDENTITY_MISMATCH = 3
EXIT_NONDETERMINISTIC = 4
EXIT_GOLDEN_MISMATCH = 5
EXIT_GENERATION_FAILED = 6

DEFAULT_PROMPT = (
    "InfiniValidate deterministic exact-token gate. "
    "Briefly explain why reproducible inference matters."
)

DEVICE_ALIASES = {
    "nvidia": "cuda",
    "cuda": "cuda",
    "iluvatar": "cuda",
    "metax": "cuda",
    "kunlun": "cuda",
    "hygon": "cuda",
    "qy": "cuda",
    "cambricon": "mlu",
    "mlu": "mlu",
    "ascend": "npu",
    "npu": "npu",
    "moore": "musa",
    "musa": "musa",
    "cpu": "cpu",
}

WEIGHT_PATTERNS = (
    "*.safetensors",
    "pytorch_model*.bin",
    "*.gguf",
    "*.pt",
    "*.pth",
)
WEIGHT_INDEX_PATTERNS = (
    "*.safetensors.index.json",
    "pytorch_model*.bin.index.json",
)
TOKENIZER_PATTERNS = (
    "tokenizer*",
    "tokenization*.py",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab*",
    "merges*",
    "sentencepiece*",
    "spiece.model",
    "*.tiktoken",
)
CPP_SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hh",
    ".hpp",
}
SOURCE_STATUS_VALUES = {"complete", "partial", "missing"}
BINARY_STATUS_VALUES = {
    "imported",
    "loaded",
    "resolved",
    "multiple_loaded",
    "multiple_resolved",
    "imported_unreadable",
    "loaded_unreadable",
    "resolved_unreadable",
    "missing",
}


class GateFailure(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        exit_code: int,
        stage: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.stage = stage
        self.details = details or {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-dir", type=Path, default=Path("InfiniCore"))
    parser.add_argument("--lm-dir", type=Path, default=Path("InfiniLM"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--golden-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--capture-reference",
        action="store_true",
        help="Capture a v2 golden artifact; this mode never accepts the gate.",
    )
    mode.add_argument(
        "--compare",
        action="store_true",
        help="Explicitly select comparison mode (also the default).",
    )
    parser.add_argument(
        "--overwrite-reference",
        action="store_true",
        help="Allow capture mode to replace an existing golden artifact.",
    )
    parser.add_argument(
        "--reference-producer",
        help="Required in capture mode: person/system that produced the reference.",
    )
    parser.add_argument(
        "--reference-source",
        help=(
            "Required in capture mode: immutable source identifier, such as a "
            "commit, image digest, or signed baseline artifact."
        ),
    )
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--prompt", default=DEFAULT_PROMPT)
    prompt.add_argument("--prompt-file", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--repeat-count",
        type=int,
        default=3,
        help="Repeated generations in the same loaded environment; minimum 3.",
    )
    parser.add_argument("--device", default="metax")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args(argv)
    if args.repeat_count < 3:
        parser.error("--repeat-count must be at least 3")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if not 0.0 < args.top_p <= 1.0:
        parser.error("--top-p must be in (0, 1]")
    if args.temperature <= 0.0:
        parser.error("--temperature must be positive")
    if args.tp <= 0:
        parser.error("--tp must be positive")
    if args.device_id < 0:
        parser.error("--device-id must be non-negative")
    if args.golden_json.expanduser().resolve() == args.output_json.expanduser().resolve():
        parser.error("--golden-json and --output-json must be different files")
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GateFailure(
            f"frozen golden reference does not exist: {path}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_load",
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise GateFailure(
            f"cannot read frozen golden reference {path}: {exc}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_load",
        ) from exc
    if not isinstance(payload, dict):
        raise GateFailure(
            "golden JSON root must be an object",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    return payload


def require_nonempty_string(
    container: dict[str, Any],
    key: str,
    location: str,
) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise GateFailure(
            f"{location}.{key} must be a non-empty string",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    return value


def validate_golden_schema(payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != GOLDEN_SCHEMA_VERSION:
        raise GateFailure(
            f"golden schema_version must be {GOLDEN_SCHEMA_VERSION}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
            details={"actual_schema_version": payload.get("schema_version")},
        )
    if payload.get("artifact_type") != GOLDEN_ARTIFACT_TYPE:
        raise GateFailure(
            f"golden artifact_type must be {GOLDEN_ARTIFACT_TYPE!r}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    reference = payload.get("reference")
    identity = payload.get("identity")
    expected = payload.get("expected")
    if not isinstance(reference, dict):
        raise GateFailure(
            "golden reference must be an object",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    if not isinstance(identity, dict):
        raise GateFailure(
            "golden identity must be an object",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    if not isinstance(expected, dict):
        raise GateFailure(
            "golden expected must be an object",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    require_nonempty_string(reference, "producer", "reference")
    require_nonempty_string(reference, "source", "reference")
    for name in (
        "model",
        "tokenizer",
        "prompt",
        "input_ids",
        "generation_settings",
        "implementation",
    ):
        value = identity.get(name)
        if not isinstance(value, dict):
            raise GateFailure(
                f"golden identity.{name} must be an object",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
    config = identity["model"].get("config")
    weights = identity["model"].get("weights")
    if not isinstance(config, dict) or not config.get("sha256"):
        raise GateFailure(
            "golden identity.model.config.sha256 is required",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    if not isinstance(weights, dict) or not weights.get("sha256"):
        raise GateFailure(
            "golden identity.model.weights.sha256 is required",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    for name in ("tokenizer", "prompt", "input_ids", "generation_settings"):
        if not identity[name].get("sha256"):
            raise GateFailure(
                f"golden identity.{name}.sha256 is required",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
    settings = identity["generation_settings"].get("value")
    if not isinstance(settings, dict):
        raise GateFailure(
            "golden identity.generation_settings.value must be an object",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    if identity["generation_settings"]["sha256"] != sha256_json(settings):
        raise GateFailure(
            "golden generation_settings SHA does not match its value",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    eos_token_id = settings.get("eos_token_id")
    if (
        settings.get("stop_on_eos") is not True
        or not isinstance(eos_token_id, list)
        or not eos_token_id
        or any(type(token) is not int for token in eos_token_id)
    ):
        raise GateFailure(
            "golden generation settings must bind stop_on_eos=true and "
            "a non-empty integer eos_token_id array",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )

    implementation = identity["implementation"]
    for name in ("infinilm_source", "infinicore_python_source"):
        source = implementation.get(name)
        if not isinstance(source, dict):
            raise GateFailure(
                f"golden identity.implementation.{name} must be an object",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
        status = source.get("status")
        digest = source.get("sha256")
        if status not in SOURCE_STATUS_VALUES:
            raise GateFailure(
                f"golden implementation {name} has invalid status {status!r}",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
        if status == "missing" and digest is not None:
            raise GateFailure(
                f"golden implementation {name} is missing but has a SHA",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
        if status != "missing" and not isinstance(digest, str):
            raise GateFailure(
                f"golden implementation {name} must have a manifest SHA",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
        required_checks = source.get("required_checks")
        if not isinstance(required_checks, dict):
            raise GateFailure(
                f"golden implementation {name}.required_checks must be an object",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
        if source.get("required_checks_sha256") != sha256_json(required_checks):
            raise GateFailure(
                f"golden implementation {name} required-check SHA is invalid",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
    runtime_binaries = implementation.get("runtime_binaries")
    if not isinstance(runtime_binaries, dict):
        raise GateFailure(
            "golden identity.implementation.runtime_binaries must be an object",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    for name in (
        "infinilm_extension",
        "libinfiniop",
        "libinfinicore_cpp_api",
    ):
        binary = runtime_binaries.get(name)
        if not isinstance(binary, dict):
            raise GateFailure(
                f"golden runtime binary {name} must be an object",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
        status = binary.get("status")
        digest = binary.get("sha256")
        if status not in BINARY_STATUS_VALUES:
            raise GateFailure(
                f"golden runtime binary {name} has invalid status {status!r}",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
        if status in {"imported", "loaded", "resolved", "multiple_loaded", "multiple_resolved"}:
            if not isinstance(digest, str) or not digest:
                raise GateFailure(
                    f"golden runtime binary {name} status={status} requires SHA",
                    exit_code=EXIT_REFERENCE_INVALID,
                    stage="reference_schema",
                )
        elif digest is not None:
            raise GateFailure(
                f"golden runtime binary {name} status={status} must use null SHA",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="reference_schema",
            )
    token_ids = expected.get("token_ids")
    decoded_text = expected.get("decoded_text")
    if (
        not isinstance(token_ids, list)
        or not token_ids
        or any(type(token) is not int for token in token_ids)
    ):
        raise GateFailure(
            "golden expected.token_ids must be a non-empty integer array",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    if not isinstance(decoded_text, str):
        raise GateFailure(
            "golden expected.decoded_text must be a string",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    if expected.get("token_ids_sha256") != sha256_json(token_ids):
        raise GateFailure(
            "golden expected.token_ids_sha256 does not match token_ids",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )
    if expected.get("decoded_text_sha256") != sha256_bytes(
        decoded_text.encode("utf-8")
    ):
        raise GateFailure(
            "golden expected.decoded_text_sha256 does not match decoded_text",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_schema",
        )


def resolve_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        if not args.prompt_file.is_file():
            raise GateFailure(
                f"prompt file does not exist: {args.prompt_file}",
                exit_code=EXIT_REFERENCE_INVALID,
                stage="configuration",
            )
        prompt = args.prompt_file.read_text(encoding="utf-8")
    else:
        prompt = args.prompt
    if not prompt:
        raise GateFailure(
            "prompt must not be empty",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="configuration",
        )
    return prompt


def collect_matching_files(root: Path, patterns: Iterable[str]) -> list[Path]:
    files: set[Path] = set()
    for pattern in patterns:
        files.update(path for path in root.rglob(pattern) if path.is_file())
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def hash_file_manifest(
    root: Path,
    files: list[Path],
    *,
    label: str,
) -> dict[str, Any]:
    manifest: list[dict[str, Any]] = []
    for ordinal, path in enumerate(files, start=1):
        relative_path = path.relative_to(root).as_posix()
        print(
            f"Hashing {label} {ordinal}/{len(files)}: {relative_path}",
            flush=True,
        )
        manifest.append(
            {
                "relative_path": relative_path,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "sha256": sha256_json(manifest),
        "file_count": len(manifest),
        "total_bytes": sum(item["bytes"] for item in manifest),
        "files": manifest,
    }


def hash_labeled_manifest(
    entries: Iterable[tuple[str, Path]],
    *,
    label: str,
) -> dict[str, Any]:
    unique: dict[str, Path] = {}
    for relative_name, path in entries:
        unique[relative_name] = path
    manifest: list[dict[str, Any]] = []
    ordered = sorted(unique.items())
    for ordinal, (relative_name, path) in enumerate(ordered, start=1):
        print(
            f"Hashing {label} {ordinal}/{len(ordered)}: {relative_name}",
            flush=True,
        )
        manifest.append(
            {
                "relative_path": relative_name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "sha256": sha256_json(manifest) if manifest else None,
        "file_count": len(manifest),
        "total_bytes": sum(item["bytes"] for item in manifest),
        "files": manifest,
    }


def source_manifest(
    entries: Iterable[tuple[str, Path]],
    *,
    label: str,
    required_checks: dict[str, bool],
    roots: dict[str, str],
) -> dict[str, Any]:
    manifest = hash_labeled_manifest(entries, label=label)
    if not manifest["files"]:
        status = "missing"
    elif all(required_checks.values()):
        status = "complete"
    else:
        status = "partial"
    return {
        "status": status,
        **manifest,
        "required_checks": required_checks,
        "required_checks_sha256": sha256_json(required_checks),
        "roots_at_run": roots,
    }


def build_execution_source_identity(
    args: argparse.Namespace,
    runtime: dict[str, Any],
) -> dict[str, Any]:
    infer_engine_file = Path(runtime["infer_engine_module"].__file__).resolve()
    infinilm_python_root = infer_engine_file.parent
    infinilm_csrc_root = (args.lm_dir / "csrc").expanduser().resolve()
    infinilm_entries: list[tuple[str, Path]] = [
        (
            f"python/infinilm/{path.relative_to(infinilm_python_root).as_posix()}",
            path,
        )
        for path in infinilm_python_root.rglob("*.py")
        if path.is_file()
    ]
    csrc_files: list[Path] = []
    if infinilm_csrc_root.is_dir():
        csrc_files = [
            path
            for path in infinilm_csrc_root.rglob("*")
            if path.is_file() and path.suffix.lower() in CPP_SOURCE_SUFFIXES
        ]
        infinilm_entries.extend(
            (
                f"csrc/{path.relative_to(infinilm_csrc_root).as_posix()}",
                path,
            )
            for path in csrc_files
        )
    infinilm_required = {
        "infer_engine_py": (infinilm_python_root / "infer_engine.py").is_file(),
        "csrc_engine_sources": any(
            path.is_relative_to(infinilm_csrc_root / "engine")
            for path in csrc_files
        ),
        "csrc_pybind_sources": any(
            path.is_relative_to(infinilm_csrc_root / "pybind11")
            for path in csrc_files
        ),
    }
    infinilm_source = source_manifest(
        infinilm_entries,
        label="InfiniLM execution source",
        required_checks=infinilm_required,
        roots={
            "python_package": str(infinilm_python_root),
            "csrc": str(infinilm_csrc_root),
            "imported_infer_engine": str(infer_engine_file),
        },
    )

    infinicore_module_file = Path(runtime["infinicore"].__file__).resolve()
    infinicore_python_root = infinicore_module_file.parent
    infinicore_files = [
        path
        for path in infinicore_python_root.rglob("*.py")
        if path.is_file()
    ]
    infinicore_required = {
        "package_init_py": (infinicore_python_root / "__init__.py").is_file(),
        "tensor_py": (infinicore_python_root / "tensor.py").is_file(),
        "context_py": (infinicore_python_root / "context.py").is_file(),
        "device_py": (infinicore_python_root / "device.py").is_file(),
    }
    infinicore_source = source_manifest(
        (
            (
                f"python/infinicore/{path.relative_to(infinicore_python_root).as_posix()}",
                path,
            )
            for path in infinicore_files
        ),
        label="InfiniCore Python execution source",
        required_checks=infinicore_required,
        roots={
            "python_package": str(infinicore_python_root),
            "imported_package_init": str(infinicore_module_file),
        },
    )
    return {
        "infinilm_source": infinilm_source,
        "infinicore_python_source": infinicore_source,
    }


def binary_record(path: Path) -> dict[str, Any]:
    requested = path
    try:
        real_path = path.resolve(strict=True)
    except OSError:
        real_path = path.resolve()
    record: dict[str, Any] = {
        "path": str(requested),
        "realpath": str(real_path),
        "exists": real_path.is_file(),
        "bytes": None,
        "sha256": None,
    }
    if real_path.is_file():
        record["bytes"] = real_path.stat().st_size
        record["sha256"] = sha256_file(real_path)
    return record


def binary_identity_from_paths(
    paths: Iterable[Path],
    *,
    source: str,
    present_status: str,
    multiple_status: str,
) -> dict[str, Any]:
    unique: dict[str, Path] = {}
    for path in paths:
        try:
            key = str(path.resolve(strict=True))
        except OSError:
            key = str(path.resolve())
        unique[key] = path
    records = [binary_record(path) for _, path in sorted(unique.items())]
    if not records:
        return {
            "status": "missing",
            "resolution_source": source,
            "sha256": None,
            "files": [],
            "reason": "no loaded or linker-resolved path was found",
        }
    if any(not record["exists"] or not record["sha256"] for record in records):
        return {
            "status": f"{present_status}_unreadable",
            "resolution_source": source,
            "sha256": None,
            "files": records,
            "reason": "one or more resolved binary paths are unreadable",
        }
    if len(records) == 1:
        digest = records[0]["sha256"]
        status = present_status
    else:
        digest = sha256_json(
            [
                {
                    "basename": Path(record["realpath"]).name,
                    "bytes": record["bytes"],
                    "sha256": record["sha256"],
                }
                for record in records
            ]
        )
        status = multiple_status
    return {
        "status": status,
        "resolution_source": source,
        "sha256": digest,
        "files": records,
        "reason": None,
    }


def imported_extension_identity(module: Any) -> dict[str, Any]:
    configured = getattr(module, "__file__", None)
    if not configured:
        return {
            "status": "missing",
            "resolution_source": "module.__file__",
            "sha256": None,
            "files": [],
            "reason": "imported module has no __file__",
        }
    return binary_identity_from_paths(
        [Path(configured)],
        source="module.__file__",
        present_status="imported",
        multiple_status="imported",
    )


def proc_maps_library_paths(soname: str) -> list[Path]:
    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return []
    paths: set[Path] = set()
    try:
        lines = maps_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines:
        fields = line.split(maxsplit=5)
        if len(fields) < 6:
            continue
        raw_path = fields[5]
        if raw_path.endswith(" (deleted)"):
            raw_path = raw_path[: -len(" (deleted)")]
        path = Path(raw_path)
        name = path.name
        if name == soname or name.startswith(f"{soname}."):
            paths.add(path)
    return sorted(paths, key=str)


def ldd_library_paths(extension_paths: Iterable[Path], soname: str) -> list[Path]:
    results: set[Path] = set()
    for extension_path in extension_paths:
        if not extension_path.is_file():
            continue
        try:
            completed = subprocess.run(
                ["ldd", str(extension_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            continue
        for line in completed.stdout.splitlines():
            stripped = line.strip()
            if not (
                stripped.startswith(f"{soname} ")
                or stripped.startswith(f"{soname}=>")
            ):
                continue
            if "=> not found" in stripped:
                continue
            if "=>" in stripped:
                candidate = stripped.split("=>", 1)[1].strip().split()[0]
            else:
                candidate = stripped.split()[0]
            if candidate.startswith("/"):
                results.add(Path(candidate))
    return sorted(results, key=str)


def resolved_library_identity(
    soname: str,
    extension_paths: Iterable[Path],
) -> dict[str, Any]:
    loaded = proc_maps_library_paths(soname)
    if loaded:
        return binary_identity_from_paths(
            loaded,
            source="/proc/self/maps",
            present_status="loaded",
            multiple_status="multiple_loaded",
        )
    resolved = ldd_library_paths(extension_paths, soname)
    if resolved:
        return binary_identity_from_paths(
            resolved,
            source="ldd",
            present_status="resolved",
            multiple_status="multiple_resolved",
        )
    return {
        "status": "missing",
        "resolution_source": "/proc/self/maps+ldd",
        "sha256": None,
        "files": [],
        "reason": f"{soname} was neither loaded nor resolved",
    }


def build_runtime_binary_identity(runtime: dict[str, Any]) -> dict[str, Any]:
    infinilm_extension = imported_extension_identity(runtime["infinilm_extension"])
    extension_paths: list[Path] = []
    for module_name in ("infinilm_extension", "infinicore_extension"):
        configured = getattr(runtime[module_name], "__file__", None)
        if configured:
            extension_paths.append(Path(configured))
    return {
        "infinilm_extension": infinilm_extension,
        "libinfiniop": resolved_library_identity(
            "libinfiniop.so",
            extension_paths,
        ),
        "libinfinicore_cpp_api": resolved_library_identity(
            "libinfinicore_cpp_api.so",
            extension_paths,
        ),
    }


def validate_model_path(model_path: Path) -> None:
    if not model_path.is_dir():
        raise GateFailure(
            f"model directory does not exist: {model_path}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="model_identity",
        )
    if not (model_path / "config.json").is_file():
        raise GateFailure(
            f"model config does not exist: {model_path / 'config.json'}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="model_identity",
        )


def build_filesystem_identity(model_path: Path) -> dict[str, Any]:
    validate_model_path(model_path)
    config_path = model_path / "config.json"
    weight_files = collect_matching_files(model_path, WEIGHT_PATTERNS)
    if not weight_files:
        raise GateFailure(
            f"no model weight files found under {model_path}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="model_identity",
        )
    weight_index_files = collect_matching_files(model_path, WEIGHT_INDEX_PATTERNS)
    tokenizer_files = collect_matching_files(model_path, TOKENIZER_PATTERNS)
    weight_set = set(weight_files)
    tokenizer_files = [path for path in tokenizer_files if path not in weight_set]
    if not tokenizer_files:
        raise GateFailure(
            f"no tokenizer identity files found under {model_path}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="tokenizer_identity",
        )
    config = {
        "relative_path": "config.json",
        "bytes": config_path.stat().st_size,
        "sha256": sha256_file(config_path),
    }
    weights = hash_file_manifest(
        model_path,
        sorted(
            set(weight_files) | set(weight_index_files),
            key=lambda path: path.relative_to(model_path).as_posix(),
        ),
        label="model weights",
    )
    tokenizer = hash_file_manifest(
        model_path,
        tokenizer_files,
        label="tokenizer",
    )
    return {
        "model": {
            "path_at_run": str(model_path.resolve()),
            "config": config,
            "weights": weights,
        },
        "tokenizer": tokenizer,
    }


def setup_import_paths(args: argparse.Namespace) -> None:
    paths = [args.core_dir / "python", args.lm_dir / "python"]
    for path in reversed(paths):
        resolved = str(path.expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


def import_runtime(args: argparse.Namespace) -> dict[str, Any]:
    setup_import_paths(args)
    try:
        # Import order is intentional.  InfiniCore must resolve its native
        # libraries before transformers/torch load overlapping dependencies.
        import infinicore
        from infinicore.lib import _infinicore
        import infinilm.infer_engine as infer_engine_module
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.lib import _infinilm
        from infinilm.modeling_utils import load_model_state_dict_by_file
        from transformers import AutoTokenizer
    except Exception as exc:
        raise GateFailure(
            f"runtime import failed: {type(exc).__name__}: {exc}",
            exit_code=EXIT_GENERATION_FAILED,
            stage="runtime_import",
        ) from exc
    return {
        "infinicore": infinicore,
        "infinicore_extension": _infinicore,
        "infinilm_extension": _infinilm,
        "infer_engine_module": infer_engine_module,
        "StaticKVCacheConfig": StaticKVCacheConfig,
        "DistConfig": DistConfig,
        "GenerationConfig": GenerationConfig,
        "InferEngine": InferEngine,
        "load_model_state_dict_by_file": load_model_state_dict_by_file,
        "AutoTokenizer": AutoTokenizer,
    }


def normalize_eos_token_ids(value: Any, *, source: str) -> list[int]:
    if type(value) is int:
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise GateFailure(
            f"{source} did not provide an integer or integer array eos_token_id",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="generation_identity",
            details={"source": source, "value": value},
        )
    if not values or any(type(token) is not int or token < 0 for token in values):
        raise GateFailure(
            f"{source} provided an invalid eos_token_id",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="generation_identity",
            details={"source": source, "value": value},
        )
    # Preserve declared order while removing duplicates.
    return list(dict.fromkeys(values))


def resolve_eos_token_ids(
    model_path: Path,
    tokenizer: Any,
) -> tuple[list[int], str]:
    config_path = model_path / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateFailure(
            f"cannot parse model config for eos_token_id: {exc}",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="generation_identity",
        ) from exc
    if isinstance(config, dict) and config.get("eos_token_id") is not None:
        return (
            normalize_eos_token_ids(
                config["eos_token_id"],
                source="model_config.eos_token_id",
            ),
            "model_config.eos_token_id",
        )
    tokenizer_eos = getattr(tokenizer, "eos_token_id", None)
    return (
        normalize_eos_token_ids(
            tokenizer_eos,
            source="tokenizer.eos_token_id",
        ),
        "tokenizer.eos_token_id",
    )


def generation_settings(
    args: argparse.Namespace,
    eos_token_ids: list[int],
    eos_source: str,
) -> dict[str, Any]:
    return {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "stop_on_eos": True,
        "eos_token_id": eos_token_ids,
        "eos_token_id_source": eos_source,
        "batch_size": 1,
        "cache_policy": "reset_before_each_repeat",
        "decoded_text_skip_special_tokens": True,
    }


def build_runtime_identity(
    args: argparse.Namespace,
    filesystem_identity: dict[str, Any],
    runtime: dict[str, Any],
    tokenizer: Any,
    prompt: str,
) -> tuple[dict[str, Any], list[int], dict[str, Any]]:
    input_ids = [int(value) for value in tokenizer.encode(prompt)]
    if not input_ids:
        raise GateFailure(
            "tokenizer produced no input token IDs",
            exit_code=EXIT_GENERATION_FAILED,
            stage="tokenization",
        )
    eos_token_ids, eos_source = resolve_eos_token_ids(args.model_path, tokenizer)
    settings = generation_settings(args, eos_token_ids, eos_source)
    implementation = {
        **build_execution_source_identity(args, runtime),
        "runtime_binaries": build_runtime_binary_identity(runtime),
    }
    identity = {
        **filesystem_identity,
        "prompt": {
            "text": prompt,
            "sha256": sha256_bytes(prompt.encode("utf-8")),
        },
        "input_ids": {
            "values": input_ids,
            "sha256": sha256_json(input_ids),
        },
        "generation_settings": {
            "value": settings,
            "sha256": sha256_json(settings),
        },
        "implementation": implementation,
    }
    return identity, input_ids, settings


def identity_digest(identity: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = identity
    for name in path:
        if not isinstance(value, dict):
            return None
        value = value.get(name)
    return value


def compare_identity(
    golden_identity: dict[str, Any],
    current_identity: dict[str, Any],
) -> dict[str, Any]:
    checks = [
        ("model_config_sha256", ("model", "config", "sha256")),
        ("model_weights_sha256", ("model", "weights", "sha256")),
        ("tokenizer_sha256", ("tokenizer", "sha256")),
        ("prompt_sha256", ("prompt", "sha256")),
        ("input_ids_sha256", ("input_ids", "sha256")),
        ("generation_settings_sha256", ("generation_settings", "sha256")),
    ]
    rows: list[dict[str, Any]] = []
    for name, path in checks:
        expected = identity_digest(golden_identity, path)
        actual = identity_digest(current_identity, path)
        rows.append(
            {
                "name": name,
                "expected": expected,
                "actual": actual,
                "passed": bool(expected) and expected == actual,
            }
        )
    state_checks = [
        (
            "infinilm_source_status",
            ("implementation", "infinilm_source", "status"),
        ),
        (
            "infinilm_source_sha256",
            ("implementation", "infinilm_source", "sha256"),
        ),
        (
            "infinilm_source_required_checks",
            ("implementation", "infinilm_source", "required_checks"),
        ),
        (
            "infinicore_python_source_status",
            ("implementation", "infinicore_python_source", "status"),
        ),
        (
            "infinicore_python_source_sha256",
            ("implementation", "infinicore_python_source", "sha256"),
        ),
        (
            "infinicore_python_source_required_checks",
            ("implementation", "infinicore_python_source", "required_checks"),
        ),
    ]
    for binary_name in (
        "infinilm_extension",
        "libinfiniop",
        "libinfinicore_cpp_api",
    ):
        state_checks.extend(
            [
                (
                    f"{binary_name}_status",
                    ("implementation", "runtime_binaries", binary_name, "status"),
                ),
                (
                    f"{binary_name}_sha256",
                    ("implementation", "runtime_binaries", binary_name, "sha256"),
                ),
            ]
        )
    for name, path in state_checks:
        expected = identity_digest(golden_identity, path)
        actual = identity_digest(current_identity, path)
        rows.append(
            {
                "name": name,
                "expected": expected,
                "actual": actual,
                # Missing is an explicit state for source/binary contracts.
                # Equality, including null SHA under a matching missing state,
                # is therefore intentional here.
                "passed": expected == actual,
            }
        )
    # Hashes are authoritative, but retain explicit value comparisons so the
    # report shows exactly which prompt, input, or settings were frozen.
    for name, path in (
        ("prompt_text", ("prompt", "text")),
        ("input_ids", ("input_ids", "values")),
        ("generation_settings", ("generation_settings", "value")),
    ):
        expected = identity_digest(golden_identity, path)
        actual = identity_digest(current_identity, path)
        rows.append(
            {
                "name": name,
                "expected": expected,
                "actual": actual,
                "passed": expected == actual,
            }
        )
    return {
        "passed": all(row["passed"] for row in rows),
        "checks": rows,
        "failed_checks": [row["name"] for row in rows if not row["passed"]],
    }


def output_token_ids(output_ids: Any) -> list[int]:
    token_ids: list[int] = []
    for step, output in enumerate(output_ids):
        array = output.to_numpy()
        values = [int(value) for value in array.reshape(-1).tolist()]
        if len(values) != 1:
            raise GateFailure(
                f"generation step {step} returned {len(values)} values for batch size 1",
                exit_code=EXIT_GENERATION_FAILED,
                stage="generation_output",
                details={"step": step, "values": values},
            )
        token_ids.append(values[0])
    if not token_ids:
        raise GateFailure(
            "generation returned no token IDs",
            exit_code=EXIT_GENERATION_FAILED,
            stage="generation_output",
        )
    return token_ids


def load_engine(
    args: argparse.Namespace,
    runtime: dict[str, Any],
    input_length: int,
) -> Any:
    python_device = DEVICE_ALIASES.get(args.device.strip().lower(), args.device)
    try:
        engine = runtime["InferEngine"](
            str(args.model_path),
            device=runtime["infinicore"].device(python_device, args.device_id),
            distributed_config=runtime["DistConfig"](args.tp),
            cache_config=runtime["StaticKVCacheConfig"](
                max_batch_size=1,
                max_cache_len=input_length + args.max_new_tokens,
            ),
        )
        engine.use_cache = True
        runtime["load_model_state_dict_by_file"](
            engine,
            str(args.model_path),
            dtype=engine.config.dtype,
        )
        return engine
    except GateFailure:
        raise
    except Exception as exc:
        raise GateFailure(
            f"model load failed: {type(exc).__name__}: {exc}",
            exit_code=EXIT_GENERATION_FAILED,
            stage="model_load",
        ) from exc


def run_repeats(
    args: argparse.Namespace,
    runtime: dict[str, Any],
    tokenizer: Any,
    engine: Any,
    input_ids: list[int],
    settings: dict[str, Any],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for repeat in range(1, args.repeat_count + 1):
        started = time.perf_counter()
        try:
            engine.reset_cache(
                runtime["StaticKVCacheConfig"](
                    max_batch_size=1,
                    max_cache_len=len(input_ids) + args.max_new_tokens,
                )
            )
            output_ids = engine.generate(
                input_ids=runtime["infinicore"].from_list([input_ids]),
                generation_config=runtime["GenerationConfig"](
                    max_new_tokens=settings["max_new_tokens"],
                    temperature=settings["temperature"],
                    top_k=settings["top_k"],
                    top_p=settings["top_p"],
                    eos_token_id=settings["eos_token_id"],
                    stop_on_eos=settings["stop_on_eos"],
                ),
                _measure_and_log_time=False,
            )
            token_ids = output_token_ids(output_ids)
            decoded_text = tokenizer.decode(token_ids, skip_special_tokens=True)
        except GateFailure:
            raise
        except Exception as exc:
            raise GateFailure(
                f"generation repeat {repeat} failed: {type(exc).__name__}: {exc}",
                exit_code=EXIT_GENERATION_FAILED,
                stage="generation",
                details={"repeat": repeat, "completed_runs": results},
            ) from exc
        elapsed = time.perf_counter() - started
        row = {
            "repeat": repeat,
            "token_ids": token_ids,
            "token_ids_sha256": sha256_json(token_ids),
            "decoded_text": decoded_text,
            "decoded_text_sha256": sha256_bytes(decoded_text.encode("utf-8")),
            "latency_sec": elapsed,
        }
        results.append(row)
        print(
            f"Repeat {repeat}/{args.repeat_count}: tokens={len(token_ids)} "
            f"token_sha256={row['token_ids_sha256']} "
            f"latency_ms={elapsed * 1000.0:.3f}",
            flush=True,
        )
    return results


def check_repeat_consistency(runs: list[dict[str, Any]]) -> dict[str, Any]:
    first = runs[0]
    comparisons: list[dict[str, Any]] = []
    for row in runs[1:]:
        token_match = row["token_ids"] == first["token_ids"]
        text_match = row["decoded_text"] == first["decoded_text"]
        comparisons.append(
            {
                "baseline_repeat": first["repeat"],
                "repeat": row["repeat"],
                "token_ids_match": token_match,
                "decoded_text_match": text_match,
                "passed": token_match and text_match,
            }
        )
    return {
        "repeat_count": len(runs),
        "passed": len(runs) >= 3 and all(row["passed"] for row in comparisons),
        "comparisons": comparisons,
    }


def token_mismatch_details(
    expected: list[int],
    actual: list[int],
) -> dict[str, Any]:
    common = min(len(expected), len(actual))
    mismatch_indices = [
        index for index in range(common) if expected[index] != actual[index]
    ]
    mismatch_count = len(mismatch_indices) + abs(len(expected) - len(actual))
    first_mismatch = mismatch_indices[0] if mismatch_indices else (
        common if len(expected) != len(actual) else None
    )
    return {
        "expected_length": len(expected),
        "actual_length": len(actual),
        "mismatch_count": mismatch_count,
        "first_mismatch_index": first_mismatch,
        "expected_at_first_mismatch": (
            expected[first_mismatch]
            if first_mismatch is not None and first_mismatch < len(expected)
            else None
        ),
        "actual_at_first_mismatch": (
            actual[first_mismatch]
            if first_mismatch is not None and first_mismatch < len(actual)
            else None
        ),
    }


def compare_expected(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> dict[str, Any]:
    token_match = actual["token_ids"] == expected["token_ids"]
    text_match = actual["decoded_text"] == expected["decoded_text"]
    return {
        "passed": token_match and text_match,
        "token_ids_match": token_match,
        "decoded_text_match": text_match,
        "token_details": token_mismatch_details(
            expected["token_ids"],
            actual["token_ids"],
        ),
        "expected_token_ids_sha256": expected["token_ids_sha256"],
        "actual_token_ids_sha256": actual["token_ids_sha256"],
        "expected_decoded_text_sha256": expected["decoded_text_sha256"],
        "actual_decoded_text_sha256": actual["decoded_text_sha256"],
        "expected_decoded_text": expected["decoded_text"],
        "actual_decoded_text": actual["decoded_text"],
    }


def runtime_environment(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "requested_device": args.device,
        "resolved_python_device": DEVICE_ALIASES.get(
            args.device.strip().lower(),
            args.device,
        ),
        "device_id": args.device_id,
        "tp": args.tp,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ix_visible_devices": os.environ.get("IX_VISIBLE_DEVICES"),
    }


def result_base(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "artifact_type": RESULT_ARTIFACT_TYPE,
        "gate_id": GATE_ID,
        "mode": mode,
        "status": "running",
        "accepted": None,
        "gate_evaluated": mode == "compare",
        "created_at": utc_now(),
        "golden_json": str(args.golden_json),
        "output_json": str(args.output_json),
        "repeat_count": args.repeat_count,
        "environment": runtime_environment(args),
    }


def capture_reference(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if not args.reference_producer or not args.reference_producer.strip():
        raise GateFailure(
            "--reference-producer is required in capture mode",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="configuration",
        )
    if not args.reference_source or not args.reference_source.strip():
        raise GateFailure(
            "--reference-source is required in capture mode",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="configuration",
        )
    if args.golden_json.exists() and not args.overwrite_reference:
        raise GateFailure(
            f"golden reference already exists: {args.golden_json}; "
            "use --overwrite-reference only after provenance review",
            exit_code=EXIT_REFERENCE_INVALID,
            stage="reference_capture",
        )
    prompt = resolve_prompt(args)
    filesystem_identity = build_filesystem_identity(args.model_path)
    runtime = import_runtime(args)
    try:
        tokenizer = runtime["AutoTokenizer"].from_pretrained(
            str(args.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception as exc:
        raise GateFailure(
            f"tokenizer load failed: {type(exc).__name__}: {exc}",
            exit_code=EXIT_GENERATION_FAILED,
            stage="tokenizer_load",
        ) from exc
    identity, input_ids, settings = build_runtime_identity(
        args,
        filesystem_identity,
        runtime,
        tokenizer,
        prompt,
    )
    engine = load_engine(args, runtime, len(input_ids))
    runs = run_repeats(
        args,
        runtime,
        tokenizer,
        engine,
        input_ids,
        settings,
    )
    repeatability = check_repeat_consistency(runs)
    if not repeatability["passed"]:
        raise GateFailure(
            "capture runs are not deterministic; frozen reference was not written",
            exit_code=EXIT_NONDETERMINISTIC,
            stage="repeatability",
            details={
                "repeatability": repeatability,
                "runs": runs,
                "identity": identity,
            },
        )
    first = runs[0]
    golden = {
        "schema_version": GOLDEN_SCHEMA_VERSION,
        "artifact_type": GOLDEN_ARTIFACT_TYPE,
        "created_at": utc_now(),
        "reference": {
            "producer": args.reference_producer.strip(),
            "source": args.reference_source.strip(),
            "capture_environment": runtime_environment(args),
            "capture_command": [sys.executable, *sys.argv],
        },
        "identity": identity,
        "expected": {
            "token_ids": first["token_ids"],
            "token_ids_sha256": first["token_ids_sha256"],
            "decoded_text": first["decoded_text"],
            "decoded_text_sha256": first["decoded_text_sha256"],
        },
        "capture": {
            "repeat_count": args.repeat_count,
            "same_environment_consistent": True,
            "repeatability": repeatability,
            "runs": runs,
        },
    }
    validate_golden_schema(golden)
    write_json(args.golden_json, golden)
    golden_artifact_sha256 = sha256_file(args.golden_json)
    result = result_base(args, "capture")
    result.update(
        {
            "status": "reference_captured",
            # Capture success is not gate acceptance.  A later, separate
            # compare invocation is required to produce accepted=true.
            "accepted": None,
            "gate_evaluated": False,
            "identity": identity,
            "repeatability": repeatability,
            "runs": runs,
            "reference": {
                "producer": args.reference_producer.strip(),
                "source": args.reference_source.strip(),
            },
            "golden_artifact_sha256": golden_artifact_sha256,
            "message": (
                "Reference captured only; no exact-token acceptance was "
                "performed in this invocation."
            ),
            "return_code": EXIT_OK,
        }
    )
    return result, EXIT_OK


def compare_with_reference(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    golden = read_json_object(args.golden_json)
    validate_golden_schema(golden)
    golden_artifact_sha256 = sha256_file(args.golden_json)
    prompt = resolve_prompt(args)
    filesystem_identity = build_filesystem_identity(args.model_path)
    runtime = import_runtime(args)
    try:
        tokenizer = runtime["AutoTokenizer"].from_pretrained(
            str(args.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception as exc:
        raise GateFailure(
            f"tokenizer load failed: {type(exc).__name__}: {exc}",
            exit_code=EXIT_GENERATION_FAILED,
            stage="tokenizer_load",
        ) from exc
    identity, input_ids, settings = build_runtime_identity(
        args,
        filesystem_identity,
        runtime,
        tokenizer,
        prompt,
    )
    identity_comparison = compare_identity(golden["identity"], identity)
    if not identity_comparison["passed"]:
        raise GateFailure(
            "current model/tokenizer/input identity does not match frozen reference",
            exit_code=EXIT_IDENTITY_MISMATCH,
            stage="identity_compare",
            details={
                "identity_comparison": identity_comparison,
                "current_identity": identity,
                "reference": golden["reference"],
                "golden_artifact_sha256": golden_artifact_sha256,
            },
        )

    engine = load_engine(args, runtime, len(input_ids))
    runs = run_repeats(
        args,
        runtime,
        tokenizer,
        engine,
        input_ids,
        settings,
    )
    repeatability = check_repeat_consistency(runs)
    if not repeatability["passed"]:
        raise GateFailure(
            "current environment is not deterministic across repeated generations",
            exit_code=EXIT_NONDETERMINISTIC,
            stage="repeatability",
            details={
                "identity_comparison": identity_comparison,
                "repeatability": repeatability,
                "runs": runs,
                "reference": golden["reference"],
                "golden_artifact_sha256": golden_artifact_sha256,
            },
        )

    golden_comparison = compare_expected(golden["expected"], runs[0])
    if not golden_comparison["passed"]:
        raise GateFailure(
            "repeatable current output does not match the frozen golden output",
            exit_code=EXIT_GOLDEN_MISMATCH,
            stage="golden_compare",
            details={
                "identity_comparison": identity_comparison,
                "repeatability": repeatability,
                "golden_comparison": golden_comparison,
                "runs": runs,
                "reference": golden["reference"],
                "golden_artifact_sha256": golden_artifact_sha256,
            },
        )

    result = result_base(args, "compare")
    result.update(
        {
            "status": "passed",
            "accepted": True,
            "gate_evaluated": True,
            "reference": golden["reference"],
            "golden_artifact_sha256": golden_artifact_sha256,
            "identity": identity,
            "identity_comparison": identity_comparison,
            "repeatability": repeatability,
            "golden_comparison": golden_comparison,
            "runs": runs,
            "return_code": EXIT_OK,
        }
    )
    return result, EXIT_OK


def failure_result(
    args: argparse.Namespace,
    mode: str,
    exc: Exception,
) -> tuple[dict[str, Any], int]:
    if isinstance(exc, GateFailure):
        exit_code = exc.exit_code
        stage = exc.stage
        details = exc.details
    else:
        exit_code = EXIT_GENERATION_FAILED
        stage = "unexpected"
        details = {}
    result = result_base(args, mode)
    result.update(
        {
            "status": "failed",
            "accepted": False,
            "gate_evaluated": mode == "compare",
            "failure_stage": stage,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            "details": details,
            "return_code": exit_code,
        }
    )
    return result, exit_code


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mode = "capture" if args.capture_reference else "compare"
    try:
        if mode == "capture":
            result, return_code = capture_reference(args)
        else:
            result, return_code = compare_with_reference(args)
    except Exception as exc:
        result, return_code = failure_result(args, mode, exc)
        print(
            f"MODEL_EXACT_TOKEN_GATE_FAILED stage={result['failure_stage']} "
            f"rc={return_code}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
    try:
        write_json(args.output_json, result)
    except Exception as exc:
        print(
            f"MODEL_EXACT_TOKEN_GATE_RESULT_WRITE_FAILED: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_GENERATION_FAILED
    print(f"Mode: {mode}", flush=True)
    print(f"Status: {result['status']}", flush=True)
    print(f"Accepted: {result['accepted']}", flush=True)
    print(f"Golden JSON: {args.golden_json}", flush=True)
    print(f"Result JSON: {args.output_json}", flush=True)
    print(f"Return code: {return_code}", flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
