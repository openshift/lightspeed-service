"""Print the PyPI Base sdist coordinates from uv.lock."""

import re
import tomllib
from pathlib import Path


def main() -> None:
    """Validate and print the locked sdist URL, hash, and filename."""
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
    print(url, digest, filename)


if __name__ == "__main__":
    main()
