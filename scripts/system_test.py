"""Run opt-in Linux end-to-end checks against a private local Ollama instance.

This downloads the explicitly versioned Ollama Linux archive and explicitly pulls
the configured models. It uses only a tiny synthetic fixture, never a benchmark.
Downloaded binaries and model weights are cached under ~/.cache by default.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from urllib.parse import quote

DEFAULT_OLLAMA_VERSION = "0.40.13"
DEFAULT_EMBEDDING_MODEL = "all-minilm:22m"
DEFAULT_DECISION_MODEL = "laya:322m-multilingual-bf16"
MAX_OLLAMA_ARCHIVE_BYTES = 5 * 1024**3


class SystemTestError(RuntimeError):
    """A setup or end-to-end system-test failure."""


def linux_asset(machine: str | None = None) -> str:
    """Return the official Ollama Linux archive name for a supported CPU."""
    if sys.platform != "linux":
        raise SystemTestError("The managed Ollama system test currently supports Linux only")
    architecture = (machine or platform.machine()).lower()
    assets = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}
    if architecture not in assets:
        raise SystemTestError(f"Unsupported Linux architecture: {architecture}")
    return f"ollama-linux-{assets[architecture]}.tar.zst"


def validate_version(value: str) -> str:
    """Accept a numeric Ollama release version and reject URL/path fragments."""
    version = value.removeprefix("v")
    if not version or any(not part.isdigit() for part in version.split(".")):
        raise SystemTestError("Ollama version must be numeric, for example 0.40.9")
    return version


def model_digest(catalog: object, model: str) -> str:
    """Resolve one exact installed model name to its reported registry digest."""
    if not isinstance(catalog, list):
        raise SystemTestError("Ollama returned an invalid model catalogue")
    matches = [item for item in catalog if isinstance(item, dict) and item.get("name") == model]
    if len(matches) != 1 or not isinstance(matches[0].get("digest"), str):
        raise SystemTestError(f"Could not resolve an unambiguous digest for {model}")
    return matches[0]["digest"]


def toml_string(value: str) -> str:
    """Encode a string using JSON's TOML-compatible basic string syntax."""
    return json.dumps(value, ensure_ascii=True)


def _download_archive(url: str, destination: Path) -> None:
    """Download an archive with a hard size bound and replace only on completion."""
    partial = destination.with_suffix(destination.suffix + ".partial")
    total = 0
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > MAX_OLLAMA_ARCHIVE_BYTES:
                    raise SystemTestError("Ollama archive exceeds the 5 GiB safety limit")
                out.write(block)
    except (OSError, urllib.error.URLError, SystemTestError) as error:
        partial.unlink(missing_ok=True)
        if isinstance(error, SystemTestError):
            raise
        raise SystemTestError(f"Could not download Ollama archive: {error}") from error
    partial.replace(destination)


def _safe_archive(archive: Path) -> None:
    """Reject absolute and parent-traversal paths before extracting the archive."""
    listing = subprocess.run(
        ["tar", "--zstd", "-tf", str(archive)],
        check=True,
        capture_output=True,
        text=True,
    )
    for name in listing.stdout.splitlines():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            raise SystemTestError(f"Unsafe path in Ollama archive: {name!r}")


def install_ollama(cache: Path, version: str, asset: str) -> Path:
    """Download and unpack the pinned portable archive into the user cache."""
    install = cache / "ollama" / version
    executable = install / "bin" / "ollama"
    if executable.is_file():
        return executable
    if shutil.which("zstd") is None:
        raise SystemTestError("Install the zstd command before running this system test")
    archive = cache / f"{asset}-{version}.tar.zst"
    cache.mkdir(parents=True, exist_ok=True)
    url = f"https://ollama.com/download/{asset}?version={quote(version)}"
    if not archive.is_file():
        print(f"Downloading pinned Ollama {version} archive: {url}", flush=True)
        _download_archive(url, archive)
    staging = Path(tempfile.mkdtemp(prefix="ollama-install-", dir=cache))
    try:
        _safe_archive(archive)
        subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(staging)], check=True)
        if not (staging / "bin" / "ollama").is_file() or not (staging / "lib" / "ollama").is_dir():
            raise SystemTestError("Ollama archive lacks the expected bin/lib layout")
        install.parent.mkdir(parents=True, exist_ok=True)
        if install.exists():
            shutil.rmtree(install)
        staging.replace(install)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return executable


def reserve_port() -> int:
    """Choose an available loopback TCP port for the private Ollama server."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _request_json(url: str, *, timeout: float = 2) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        raw = response.read(2_000_001)
    if len(raw) > 2_000_000:
        raise SystemTestError("Ollama API response exceeds the 2 MB system-test limit")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SystemTestError("Ollama returned invalid JSON") from error
    if not isinstance(payload, dict):
        raise SystemTestError("Ollama returned a non-object API response")
    return payload


def start_server(executable: Path, cache: Path, port: int) -> tuple[subprocess.Popen, dict]:
    """Start an isolated loopback server and wait for its local version endpoint."""
    model_dir = cache / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = cache / "server.log"
    log = log_path.open("ab")
    environment = {
        **os.environ,
        "OLLAMA_HOST": f"127.0.0.1:{port}",
        "OLLAMA_MODELS": str(model_dir),
        "OLLAMA_NO_CLOUD": "1",
    }
    process = subprocess.Popen(
        [str(executable), "serve"],
        cwd=executable.parent.parent,
        env=environment,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    endpoint = f"http://127.0.0.1:{port}"
    for _ in range(120):
        if process.poll() is not None:
            stop_server(process)
            log.close()
            raise SystemTestError(f"Ollama exited during startup; see {log_path}")
        try:
            version = _request_json(endpoint + "/api/version")
            log.close()
            return process, version
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            time.sleep(0.5)
    stop_server(process)
    log.close()
    raise SystemTestError(f"Ollama did not start; see {log_path}")


def stop_server(process: subprocess.Popen) -> None:
    """Stop the private Ollama process group, including any model runners."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def pull_model(executable: Path, environment: dict[str, str], model: str) -> None:
    """Explicitly pull one user-selected model through the isolated server."""
    print(f"Pulling model {model} into the isolated system-test store", flush=True)
    subprocess.run([str(executable), "pull", model], env=environment, check=True)


def _fixture(directory: Path) -> None:
    """Create a tiny authored synthetic corpus with one exact pair and one negative."""
    source = directory / "source"
    source.mkdir(parents=True)
    code = "def add(left, right):\n    return left + right\n"
    (source / "clone_a.py").write_text(code, encoding="utf-8")
    (source / "clone_b.py").write_text(code, encoding="utf-8")
    (source / "unrelated.py").write_text(
        'def emit_status():\n    print("ready")\n', encoding="utf-8"
    )


def _config(
    *,
    root: Path,
    output: Path,
    primary: str,
    threshold: float,
    base_url: str,
    embedding_model: str,
    embedding_digest: str,
    validation_model: str,
    validation_digest: str,
    target: str = "functional",
    decision: bool = False,
) -> str:
    """Build a closed-schema SemCloRe config with exact model digest pins."""
    config = f"""schema_version = 1

[input]
roots = [{toml_string(str(root))}]

[extraction]
min_lines = 1

[comparison]
unit = "file"
primary = {toml_string(primary)}
threshold = {threshold}
target = {toml_string(target)}

[report]
directory = {toml_string(str(output))}
formats = ["json"]
"""
    if primary == "ollama-cosine":
        config += f"""
[measures.ollama-cosine]
base_url = {toml_string(base_url)}
model = {toml_string(embedding_model)}
expected_model_digest = {toml_string(embedding_digest)}
cache_directory = ""
timeout_seconds = 600
"""
    if decision:
        config += f"""
[validation]
enabled = true
models = [{toml_string(validation_model)}]
base_url = {toml_string(base_url)}
expected_model_digests = {{{toml_string(validation_model)} = {toml_string(validation_digest)}}}
max_pairs = 1
concurrency = 1
"""
    return config


def _run_detection(config_path: Path, report_directory: Path, environment: dict[str, str]) -> dict:
    """Run one isolated CLI detection and return its JSON report."""
    command = [sys.executable, "-m", "semclore", "detect", "--config", str(config_path)]
    result = subprocess.run(command, capture_output=True, text=True, env=environment)
    if result.returncode:
        raise SystemTestError(
            f"System-test detection failed ({result.returncode}):\n{result.stderr}\n{result.stdout}"
        )
    report_path = report_directory / "results.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemTestError(f"Could not read system-test report {report_path}") from error
    if report.get("run", {}).get("status") != "complete":
        raise SystemTestError(f"SemCloRe returned an incomplete report: {report_path}")
    return report


def run(args: argparse.Namespace) -> int:
    """Install/run pinned Ollama, explicitly pull models, and execute three checks."""
    version = validate_version(args.ollama_version)
    asset = linux_asset(args.architecture)
    cache = Path(args.cache_dir).expanduser().resolve()
    if args.clean:
        shutil.rmtree(cache, ignore_errors=True)
    process = None
    try:
        executable = install_ollama(cache, version, asset)
        port = reserve_port()
        endpoint = f"http://127.0.0.1:{port}"
        environment = {
            **os.environ,
            "OLLAMA_HOST": f"127.0.0.1:{port}",
            "OLLAMA_MODELS": str(cache / "models"),
            "OLLAMA_NO_CLOUD": "1",
        }
        process, server_version = start_server(executable, cache, port)
        actual_version = str(server_version.get("version", ""))
        if actual_version != version:
            raise SystemTestError(
                f"Downloaded Ollama version {actual_version!r} does not match requested {version}"
            )
        for model in (args.embedding_model, args.decision_model):
            pull_model(executable, environment, model)
        catalog = _request_json(endpoint + "/api/tags").get("models")
        embedding_digest = model_digest(catalog, args.embedding_model)
        decision_digest = model_digest(catalog, args.decision_model)

        work = Path(tempfile.mkdtemp(prefix="semclore-system-test-"))
        try:
            run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{os.getpid()}"
            report_root = cache / "reports" / run_id
            fixture = work / "fixture"
            _fixture(fixture)
            cases = (
                ("textual", "token-jaccard", 1.0, False, "structural"),
                ("embedding", "ollama-cosine", -1.0, False, "functional"),
                ("decision", "token-jaccard", 1.0, True, "structural"),
            )
            for name, primary, threshold, decision, target in cases:
                config = work / f"{name}.toml"
                output = report_root / name
                config.write_text(
                    _config(
                        root=fixture / "source",
                        output=output,
                        primary=primary,
                        threshold=threshold,
                        base_url=endpoint,
                        embedding_model=args.embedding_model,
                        embedding_digest=embedding_digest,
                        validation_model=args.decision_model,
                        validation_digest=decision_digest,
                        target=target,
                        decision=decision,
                    ),
                    encoding="utf-8",
                )
                report = _run_detection(config, output, environment)
                pairs = report.get("pairs")
                if not isinstance(pairs, list):
                    raise SystemTestError(f"{name} check did not produce a pair list")
                if name in {"textual", "decision"} and len(pairs) != 1:
                    raise SystemTestError(f"{name} check expected exactly one lexical clone pair")
                if name == "embedding":
                    if len(pairs) != 3 or any(
                        isinstance(pair.get("primary_score"), bool)
                        or not isinstance(pair.get("primary_score"), (int, float))
                        or not math.isfinite(pair["primary_score"])
                        for pair in pairs
                    ):
                        raise SystemTestError(
                            "Embedding check did not return three finite pair scores"
                        )
                    activity = report["statistics"]["comparator_activity"]["ollama-cosine"]
                    if activity.get("model_digest") != embedding_digest:
                        raise SystemTestError("Embedding report did not preserve the model digest")
                if name == "decision":
                    annotation = pairs[0].get("validation")
                    if not isinstance(annotation, dict) or annotation.get("decision") not in {
                        "clone",
                        "not_clone",
                        "uncertain",
                    }:
                        raise SystemTestError("Decision check returned no valid native judgment")
            print("System test passed: textual, functional-target embeddings, native decisions")
            print(f"Ollama {actual_version}; embedding {args.embedding_model} ({embedding_digest})")
            print(f"Decision {args.decision_model} ({decision_digest})")
            print("Fixture is synthetic; thresholds test integration only, not detection quality.")
            print(f"Reports: {report_root}")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    finally:
        if process is not None:
            stop_server(process)
        if args.clean:
            shutil.rmtree(cache, ignore_errors=True)
    return 0


def parser() -> argparse.ArgumentParser:
    """Create arguments for the explicitly opt-in, managed Ollama test."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--ollama-version", default=DEFAULT_OLLAMA_VERSION)
    result.add_argument("--architecture", help="override Linux machine name for testing")
    result.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    result.add_argument("--decision-model", default=DEFAULT_DECISION_MODEL)
    result.add_argument(
        "--cache-dir",
        default="~/.cache/semclore/system-test",
        help="location for downloaded Ollama and isolated model weights",
    )
    result.add_argument(
        "--clean",
        action="store_true",
        help="remove the cache before and after the run (models must be downloaded again)",
    )
    return result


def main() -> int:
    """CLI boundary with a concise, nonzero failure status."""
    try:
        return run(parser().parse_args())
    except (SystemTestError, OSError, subprocess.CalledProcessError) as error:
        print(f"system-test: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
