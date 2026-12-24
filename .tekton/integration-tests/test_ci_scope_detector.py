"""Offline smoke tests for the shared Konflux scope detector's failure semantics."""

# ruff: noqa: S101, S603, S607

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest
import yaml

TASK = Path(__file__).parent / "tasks" / "ci-scope-detector.yaml"


def test_detector_fail_open_on_bad_snapshot():
    """Run cluster tests when the snapshot cannot be parsed."""
    task = yaml.safe_load(TASK.read_text())
    script = task["spec"]["steps"][0]["script"]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "detect.sh"
        source.write_text(script)
        subprocess.run(["bash", "-n", str(source)], check=True)
        for snapshot in ("not json", json.dumps({"components": []})):
            env = dict(
                os.environ,
                SNAPSHOT=snapshot,
                COMPONENT_NAME="lightspeed-service",
                TARGET_BRANCH="main",
                ALLOWLIST="uv.lock",
                TIER_PATH=str(root / "tier"),
                RUN_PATH=str(root / "run"),
                REASON_PATH=str(root / "reason"),
            )
            subprocess.run(
                ["bash", str(source)], env=env, check=True, capture_output=True
            )
            assert (root / "tier").read_text() == "full"
            assert (root / "run").read_text() == "true"
            assert "invalid snapshot" in (root / "reason").read_text()


@pytest.mark.parametrize(
    ("paths", "branch", "tier", "run"),
    [
        (["docs/guide.md", "README.md"], "main", "docs-only", "false"),
        (
            ["uv.lock", ".konflux/requirements.hashes.wheel.txt"],
            "main",
            "build-only",
            "false",
        ),
        (["uv.lock", "src/app.py"], "main", "full", "true"),
        (["Containerfile"], "main", "full", "true"),
        (["uv.lock"], "unreachable", "full", "true"),
    ],
)
def test_detector_classifies_merge_base_diff(paths, branch, tier, run):
    """Classify changed paths and fail open when the branch cannot be fetched."""
    task = yaml.safe_load(TASK.read_text())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        repo = root / "origin"
        repo.mkdir()

        def git(*args):
            return subprocess.run(
                ["git", "-C", str(repo), *args],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

        git("init", "-b", "main")
        git("config", "user.email", "ci@example.invalid")
        git("config", "user.name", "CI")
        (repo / "base.txt").write_text("base")
        git("add", ".")
        git("commit", "-m", "base")
        git("switch", "-c", "change")
        for name in paths:
            file = repo / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("changed")
        git("add", ".")
        git("commit", "-m", "test change")
        revision = git("rev-parse", "HEAD")
        # Keep the snapshot URL HTTPS, but redirect git clone into the local fixture.
        # Rewrite only the clone URL in the test script; no production code changes.
        script = task["spec"]["steps"][0]["script"].replace(
            'git clone -q --filter=blob:none --no-checkout -- "$url"',
            'git clone -q --filter=blob:none --no-checkout -- "$FIXTURE_REPO"',
        )
        source = root / "detect.sh"
        source.write_text(script)
        env = dict(
            os.environ,
            FIXTURE_REPO=str(repo),
            SNAPSHOT=json.dumps(
                {
                    "components": [
                        {
                            "name": "lightspeed-service",
                            "source": {
                                "git": {
                                    "url": "https://example.invalid/repo",
                                    "revision": revision,
                                }
                            },
                        }
                    ]
                }
            ),
            COMPONENT_NAME="lightspeed-service",
            TARGET_BRANCH=branch,
            ALLOWLIST=task["spec"]["params"][3]["default"],
            TIER_PATH=str(root / "tier"),
            RUN_PATH=str(root / "run"),
            REASON_PATH=str(root / "reason"),
        )
        subprocess.run(["bash", str(source)], env=env, check=True, capture_output=True)
        assert (root / "tier").read_text() == tier
        assert (root / "run").read_text() == run
