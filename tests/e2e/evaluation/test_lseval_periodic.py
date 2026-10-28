r"""LSEval evaluation tests for the periodic provider matrix.

All providers share the combined config ``eval/system_lseval.yaml`` (one named
agent per provider; OpenAI gpt-6-luna as judge). The model sent to OLS is defined
per named agent in the same file.

Periodic LSEval runs these providers: openai, watsonx, azure_openai, rhoai_vllm,
vertex_gemini, vertex_claude, bedrock_openai.

When ``PROVIDER`` is set to a single provider (typical CI), other parametrized providers
are skipped so the suite does not call OLS with the wrong backend.

Local usage
-----------
1. Start OLS locally with the provider you want to evaluate::

       OLS_CONFIG_FILE=olsconfig-openai.yaml make run   # example: openai

2. Export the judge LLM key (and for Watsonx/Azure, configure OLS and credentials accordingly)::

       export OPENAI_API_KEY=<your-key>

3. Run the eval for a single provider::

       pytest tests/e2e/evaluation/test_lseval_periodic.py \\
           -m lseval --lseval_provider openai \\
           --eval_out_dir /tmp/my-eval-results

   Or run all matrix providers (skip others when ``PROVIDER`` is a single backend)::

       pytest tests/e2e/evaluation/test_lseval_periodic.py -m lseval
"""

import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest
import yaml

# LSEval periodic provider matrix (operator-backed backends under test)
_LSEVAL_PERIODIC_PROVIDERS = (
    "openai",
    "watsonx",
    "azure_openai",
    "rhoai_vllm",
    "vertex_gemini",
    "vertex_claude",
    "bedrock_openai",
)

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"
LSEVAL_BIN = EVAL_DIR / ".venv" / "bin" / "lightspeed-eval"
EVAL_DATA_FULL = EVAL_DIR / "eval_data.yaml"

# Combined lseval system config: one named agent per provider.
SYSTEM_CONFIG = EVAL_DIR / "system_lseval.yaml"


def _skip_reason_for_provider(
    request: pytest.FixtureRequest, provider: str
) -> str | None:
    """Return a skip reason when this provider should not run, else None."""
    selected = request.config.option.lseval_provider
    if selected and selected != provider:
        return f"--lseval_provider={selected!r}: skipping provider {provider!r}"
    cluster_raw = os.getenv("PROVIDER", "").strip()
    if not cluster_raw:
        return None
    cluster_providers = {p.strip() for p in cluster_raw.split() if p.strip()}
    if len(cluster_providers) != 1:
        return None
    only = next(iter(cluster_providers))
    if provider != only:
        return f"PROVIDER={only!r} on cluster; skipping lseval for {provider!r}"
    return None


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


def _evaluator_env() -> dict[str, str]:
    """Build the environment for the evaluator subprocess.

    Library-read variables must be set in the shell, not the config's
    environment block (see lightspeed-evaluation docs on environment).
    """
    env = os.environ.copy()
    env.setdefault("LITELLM_LOG", "ERROR")
    env.setdefault("LITELLM_DROP_PARAMS", "True")
    env.setdefault("DEEPEVAL_DISABLE_PROGRESS_BAR", "YES")

    token = _get_ols_token()
    if token:
        env["API_KEY"] = token
    return env


def _run_lseval(
    eval_data: Path, out_dir: Path, system_config: Path, provider: str
) -> None:
    """Run lightspeed-eval with the given data file and assert artefacts are produced.

    Args:
        eval_data: Path to the evaluation dataset YAML.
        out_dir: Directory where evaluation artefacts are written.
        system_config: Combined lseval system config YAML (one agent per provider).
        provider: OLS provider under evaluation; selects the agent to run.
    """
    _ensure_lseval_installed()
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("evaluation_*"):
        stale.unlink()

    ols_url = _resolve_ols_url()

    with open(system_config, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    agents = config["agents"]
    agents["default"]["agent"] = [provider]
    agents[provider]["api_base"] = ols_url

    if model_override := os.getenv("LSEVAL_OLS_MODEL"):
        agents[provider]["model"] = model_override

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, dir=str(EVAL_DIR)
    ) as tmp:
        yaml.dump(config, tmp)
        tmp_config_path = tmp.name

    env = _evaluator_env()

    try:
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
        summary_json = json.load(fh)
    overall = summary_json["summary_stats"]["overall"]

    error_rate = overall["error_rate"]
    total = overall["TOTAL"]
    errors = overall["ERROR"]
    passed = total - errors

    judge_tokens = overall.get("total_judge_llm_tokens", -1)
    judge_detail = (
        "0 → OLS calls failed before judge was reached"
        if judge_tokens == 0
        else "judge was called"
    )
    print(
        f"\n--- EVAL SUMMARY ---\n"
        f"Total={total}  Passed={passed}  Errors={errors}  "
        f"error_rate={error_rate:.1f}%\n"
        f"Judge LLM tokens used: {judge_tokens} ({judge_detail})\n"
    )

    if errors:
        with open(csv_files[0], encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            error_rows = [r for r in reader if r.get("result") == "ERROR"]
        if error_rows:
            print("First 3 error reasons from detailed CSV:")
            for row in error_rows[:3]:
                print(
                    f"  turn={row.get('turn_id','?')} reason={row.get('reason','?')[:200]}"
                )

    assert passed > 0, f"All {total} evaluations errored — zero successful results."


@pytest.mark.lseval
@pytest.mark.parametrize("provider", _LSEVAL_PERIODIC_PROVIDERS)
def test_lseval_periodic(request: pytest.FixtureRequest, provider: str) -> None:
    """Run LSEval full dataset for the given OLS provider (see eval system YAML judge).

    Args:
        request: Pytest fixture request object.
        provider: OLS provider under evaluation (parametrized).
    """
    if reason := _skip_reason_for_provider(request, provider):
        pytest.skip(reason)

    out_dir_base = request.config.option.eval_out_dir or str(
        EVAL_DIR / "results-lseval-periodic"
    )
    _run_lseval(
        EVAL_DATA_FULL,
        Path(out_dir_base) / "lseval" / provider,
        SYSTEM_CONFIG,
        provider,
    )
