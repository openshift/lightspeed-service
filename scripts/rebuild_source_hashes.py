"""Refresh the Service sdist manifest using only metadata in uv.lock."""

import argparse
import re
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".konflux/requirements.hashes.source.txt"
CORE = "lightspeed-agent-base"


def rebuild(source: Path, lock: Path, core_only: bool = False) -> None:
    """Refresh exact source pins, or replace only the explicit Base pin."""
    text = source.read_text(encoding="utf-8")
    pins = (
        [(CORE, None)]
        if core_only
        else re.findall(r"^([a-zA-Z0-9_.-]+)==([^\s;\\]+)", text, re.MULTILINE)
    )
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    entries = []
    for name, version in sorted(pins):
        matches = [
            p
            for p in packages
            if p["name"] == name and (version is None or p["version"] == version)
        ]
        if len(matches) != 1:
            pin = name if version is None else f"{name}=={version}"
            raise ValueError(
                f"Expected exactly one uv.lock entry for {pin}; source file unchanged"
            )
        package = matches[0]
        sdist = package.get("sdist", {})
        digest = sdist.get("hash", "")
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest) or not sdist.get(
            "url", ""
        ).startswith("https://files.pythonhosted.org/"):
            raise ValueError(
                f"No hash-pinned PyPI sdist for {name}=={package['version']}"
            )
        entries.append(f"{name}=={package['version']} --hash={digest}\n")
    if core_only:
        text = re.sub(
            rf"^{CORE}==[^\n]*(?:\\\n[ \t]+[^\n]*)*\n", "", text, flags=re.MULTILINE
        )
        text += entries[0]
    else:
        text = "--index-url https://pypi.org/simple\n" + "".join(entries)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=source.parent, delete=False
    ) as output:
        output.write(text)
    temporary = Path(output.name)
    try:
        temporary.chmod(source.stat().st_mode & 0o777)
        temporary.replace(source)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args()
    try:
        rebuild(SOURCE, ROOT / "uv.lock", args.core_only)
    except ValueError as error:
        raise SystemExit(str(error)) from error
