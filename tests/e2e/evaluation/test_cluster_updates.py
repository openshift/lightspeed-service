"""Cluster-updates evaluation tests using OpenAI gpt-6-luna as judge."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"
LSEVAL_BIN = EVAL_DIR / ".venv" / "bin" / "lightspeed-eval"
SYSTEM_CONFIG = EVAL_DIR / "system_cluster_updates.yaml"
EVAL_DATA = EVAL_DIR / "eval_data_cluster_updates.yaml"


def _ensure_lseval_installed() -> None:
    """Install the pinned evaluator and its requirements if absent."""
    if LSEVAL_BIN.exists():
        return

    installer = EVAL_DIR / "install-lseval.sh"
    subprocess.run([str(installer)], check=True, cwd=str(PROJECT_ROOT))  # noqa: S603


def _resolve_ols_url() -> str:
    """Return the OLS base URL, preferring the live pytest client over env var."""
    client = getattr(pytest, "ols_url", None)
    if client:
        return client.rstrip("/")
    return os.getenv("OLS_URL", "http://localhost:8080").rstrip("/")


def _get_ols_token() -> str:
    """Extract the bearer token from the pytest HTTP client or environment."""
    client = getattr(pytest, "client", None)
    if client is not None:
        auth_header: str = client.headers.get("Authorization", "")
        token = auth_header.removeprefix("Bearer ").strip()
        if token:
            return token
    return os.getenv("API_KEY", "")


def _run_lseval(eval_data: Path, out_dir: Path) -> None:
    """Run lightspeed-eval with the given data file and assert artefacts are produced."""
    _ensure_lseval_installed()

    # Ensure output directory is writable
    out_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(out_dir, os.W_OK):
        raise PermissionError(f"Output directory is not writable: {out_dir}")

    ols_url = _resolve_ols_url()

    with open(SYSTEM_CONFIG, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    agent_config = config["agents"]["ols_conversational"]
    agent_config["api_base"] = ols_url
    if model_override := os.getenv("LSEVAL_OLS_MODEL"):
        agent_config["model"] = model_override

    # Use try/finally to ensure cleanup even on exceptions
    tmp_config_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, dir=str(EVAL_DIR)
        ) as tmp:
            yaml.dump(config, tmp)
            tmp_config_path = tmp.name

        env = os.environ.copy()
        # Library-read env vars must be set in the shell, not the config's
        # environment block (see lightspeed-evaluation docs on environment).
        env.setdefault("LITELLM_LOG", "ERROR")
        env.setdefault("LITELLM_DROP_PARAMS", "True")
        env.setdefault("DEEPEVAL_DISABLE_PROGRESS_BAR", "YES")

        # Validate OPENAI_API_KEY is present for the judge LLM
        if "OPENAI_API_KEY" not in env:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is required for cluster-updates evaluation. "
                "Ensure test-cluster-updates.sh exports it before running this test."
            )

        token = _get_ols_token()
        if token:
            env["API_KEY"] = token

        result = subprocess.run(  # noqa: S603
            [
                str(LSEVAL_BIN),
                "--system-config",
                tmp_config_path,
                "--eval-data",
                str(eval_data),
                "--output-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    finally:
        # Always clean up the temp file
        if tmp_config_path and os.path.exists(tmp_config_path):
            os.unlink(tmp_config_path)

    print("--- lightspeed-eval stdout ---")
    print(result.stdout)
    if result.stderr:
        print("--- lightspeed-eval stderr ---")
        print(result.stderr)

    assert result.returncode == 0, (
        f"lightspeed-eval exited with code {result.returncode}.\n"
        f"stderr:\n{result.stderr}"
    )

    csv_files = list(out_dir.glob("*_detailed.csv"))
    assert csv_files, f"No detailed CSV artefacts found in {out_dir}"

    json_files = list(out_dir.glob("*_summary.json"))
    assert json_files, f"No summary JSON artefacts found in {out_dir}"

    with open(json_files[0], encoding="utf-8") as fh:
        overall = json.load(fh)["summary_stats"]["overall"]
    assert overall["ERROR"] == 0, (
        f"{overall['ERROR']}/{overall['TOTAL']} evaluations errored "
        f"(error_rate={overall['error_rate']:.1f}%)."
    )


@pytest.mark.cluster_updates
def test_cluster_updates(request: pytest.FixtureRequest) -> None:
    """Run cluster-updates eval suite (18 conversations, 35 evaluations).

    Uses OpenAI gpt-6-luna as judge.
    """
    out_dir_base = request.config.option.eval_out_dir or str(
        EVAL_DIR / "results-cluster-updates"
    )
    _run_lseval(EVAL_DATA, Path(out_dir_base) / "cluster-updates")
