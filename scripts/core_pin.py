"""Print the PyPI Base sdist coordinates from uv.lock."""

import json
import re
import sys
import tomllib
from pathlib import Path


def verify_source_pin(path: Path, version: str, digest: str) -> None:
    """Require exactly one logical Base requirement and one expected hash."""
    content = path.read_text(encoding="utf-8")
    logical = re.sub(r"\\[ \t]*\n", " ", content)
    pins = []
    for line in logical.splitlines():
        tokens = line.split("#", 1)[0].split()
        if tokens and re.match(
            r"lightspeed[-_.]+agent[-_.]+base(?=$|[^\w.-])", tokens[0], re.IGNORECASE
        ):
            pins.append(tokens)
    if pins != [[f"lightspeed-agent-base=={version}", f"--hash={digest}"]]:
        raise SystemExit(
            f"ERROR: {path}: expected exactly one Base sdist pin matching uv.lock"
        )


def _prefetch_manifests(package: dict) -> list[Path]:
    base = Path(package.get("path", "."))
    match package["type"]:
        case "pip":
            paths = package.get("requirements_files", []) + package.get(
                "requirements_build_files", []
            )
        case "rpm":
            paths = ["rpms.lock.yaml"]
        case "generic":
            paths = ["artifacts.lock.yaml"]
        case _:
            paths = []
    return [base / path for path in paths]


def verify_prefetch_inputs(root: Path) -> None:
    """Report missing manifests for both Service PipelineRuns."""
    import yaml  # pylint: disable=import-outside-toplevel

    required = {
        Path(f".konflux/requirements.hashes.{kind}.txt") for kind in ("wheel", "source")
    }
    problems = []
    for trigger in ("pull-request", "push"):
        pipeline = Path(f".tekton/lightspeed-service-{trigger}.yaml")
        try:
            document = yaml.safe_load((root / pipeline).read_text(encoding="utf-8"))
            (value,) = [
                p["value"]
                for p in document["spec"]["params"]
                if p["name"] == "prefetch-input"
            ]
            packages = json.loads(value)
            if isinstance(packages, dict):
                packages = [packages]
            if not isinstance(packages, list) or not all(
                isinstance(p, dict) for p in packages
            ):
                raise ValueError(
                    "prefetch-input must be an object or an array of objects"
                )
            runtime = {
                Path(package.get("path", ".")) / path
                for package in packages
                if package["type"] == "pip"
                for path in package.get("requirements_files", [])
            }
            problems.extend(
                f"{pipeline}: required Hermeto manifest not listed: {path}"
                for path in sorted(required - runtime)
            )
            problems.extend(
                f"{pipeline}: missing Hermeto prefetch manifest: {path}"
                for package in packages
                for path in _prefetch_manifests(package)
                if not (root / path).is_file()
            )
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            problems.append(f"{pipeline}: invalid prefetch-input: {exc}")
    if problems:
        raise SystemExit("\n".join(problems))


def project_version(path: Path) -> str:
    """Read the exact Base version from the project's runtime dependencies."""
    project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    requirements = [
        requirement
        for requirement in project["dependencies"]
        if re.match(
            r"\s*lightspeed[-_.]+agent[-_.]+base(?=$|[^\w.-])",
            requirement,
            re.IGNORECASE,
        )
    ]
    pin = (
        re.fullmatch(
            r"lightspeed-agent-base==([0-9]+\.[0-9]+\.[0-9]+)", requirements[0]
        )
        if len(requirements) == 1
        else None
    )
    if pin is None:
        raise SystemExit(
            f"ERROR: {path}: expected one exact lightspeed-agent-base==X.Y.Z pin"
        )
    return pin[1]


def main() -> None:
    """Print the project version or validate the locked sdist coordinates."""
    if sys.argv[1:] == ["--project-version"]:
        print(project_version(Path("pyproject.toml")))
        return
    lock = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))
    (base,) = (p for p in lock["package"] if p["name"] == "lightspeed-agent-base")
    url = base["sdist"]["url"]
    digest = base["sdist"]["hash"]
    version = base["version"]
    filename = f"lightspeed_agent_base-{version}.tar.gz"
    if (
        base["source"].get("registry") != "https://pypi.org/simple"
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
        or not re.fullmatch(
            rf"https://files\.pythonhosted\.org/packages/[0-9a-f/]+/{re.escape(filename)}",
            url,
        )
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    ):
        raise SystemExit(
            "ERROR: Expected a checksum-pinned PyPI Base sdist in uv.lock."
        )
    if sys.argv[1:] == ["--verify"]:
        verify_prefetch_inputs(Path.cwd())
        verify_source_pin(
            Path(".konflux/requirements.hashes.source.txt"), version, digest
        )
    else:
        print(url, digest, filename)


if __name__ == "__main__":
    main()
