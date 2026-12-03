# OpenShift Lightspeed - Evaluation

Evaluate OLS response quality using the [lightspeed-evaluation tool](https://github.com/lightspeed-core/lightspeed-evaluation).

## Prerequisites

- **Python 3.11+** (required by evaluation framework)
- **OLS service** running (default at `http://localhost:8080`)

```bash
# Check Python version
python3 --version  # Should be 3.11.0 or higher
```

## Setup & Usage

### Start OLS Service

```bash
# In lightspeed-service root (separate terminal)
cd ..
uv sync
make run
```

### Install Evaluation Framework

```bash
# In eval/ directory
./install-lseval.sh
```

This creates isolated `eval/.venv`, installs `lightspeed-evaluation` without package metadata dependencies, then installs pinned runtime dependencies from that commit's `requirements.txt`. The commit is pinned by immutable SHA on main; bump it to pick up newer changes. To install manually:

```bash
REF=7e03b98f7cfddea2c87d276fee56944ceaa59903
pip install --no-deps git+https://github.com/lightspeed-core/lightspeed-evaluation.git@${REF}
pip install -r https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/${REF}/requirements.txt
```

The framework's `requirements.txt` installs its runtime dependencies separately from the package. Optional framework features have additional requirement files; install the matching file when using them. The evaluator runs in an isolated `eval/.venv`, decoupling evaluation tooling dependencies from the service dependency set.

### RBAC Setup for Cluster-Updates Evaluation

**IMPORTANT:** Cluster-updates evaluation requires proper RBAC permissions for OLS to access cluster resources via MCP servers.

```bash
# Apply the RBAC manifest (creates ServiceAccount with cluster-reader + monitoring-edit permissions)
oc apply -f eval/rbac-cluster-updates.yaml

# Generate an API token for the service account (valid for 24 hours)
export API_KEY=$(oc create token cluster-update-user -n openshift-lightspeed --duration=24h)
```

**Required Permissions:**

- **cluster-reader**: Access to ClusterVersion, ClusterOperator, Node resources
- **monitoring-edit**: Access to Prometheus metrics and Alertmanager alerts

**Why These Permissions Matter:**

Without proper RBAC, OLS will respond with "unable to retrieve... due to access restrictions" instead of providing accurate cluster status analysis. The evaluation will still run but will fail quality checks with ~79% pass rate instead of the expected 85%+.

### Run Evaluation

```bash
# In eval/ directory

# Activate the evaluator environment (created by install-lseval.sh)
source .venv/bin/activate

# Setup Judge-LLM & OLS API env variables
export API_KEY="your-api-endpoint-key"  # for OLS
# for judgeLLM, based on the provider used in system_lseval.yaml. refer lightspeed-evaluation for other providers.
export OPENAI_API_KEY="your-evaluation-judge-llm-key"  # example for OpenAI

# Small dataset (10 questions)
lightspeed-eval --system-config system_lseval.yaml --eval-data eval_data_short.yaml --output-dir ./results

# Full evaluation (797 questions)
lightspeed-eval --system-config system_lseval.yaml --eval-data eval_data.yaml --output-dir ./results

# Cluster-updates evaluation (19 conversations, 20 test turns) - uses optimized config
lightspeed-eval --system-config system_cluster_updates.yaml \
                --eval-data eval_data_cluster_updates.yaml \
                --output-dir ./results

# Run specific cluster-updates test category (e.g., critical tests)
lightspeed-eval --system-config system_cluster_updates.yaml \
                --eval-data eval_data_cluster_updates.yaml \
                --tags cluster-updates-critical \
                --output-dir ./results
```

## What's Included

### Datasets
- **`eval_data_short.yaml`**: 10 conversations (quick smoke test)
- **`eval_data.yaml`**: 797 general OpenShift knowledge questions (conv_001-797)
- **`eval_data_cluster_updates.yaml`**: 19 cluster-updates test conversations (conv_001-019, 20 test turns)

### Test Categories (by tag)
- **cluster-updates-scenarios**: Comprehensive health assessment with extensive constraints (conv_001-005, 5 conversations)
- **cluster-updates-critical**: Condition status interpretation - MUST pass 100% (conv_006)
- **cluster-updates-format**: Output format compliance (Summary + TL;DR) (conv_007)
- **cluster-updates-blockers**: Admin-ack gates and upgrade blockers (conv_008)
- **cluster-updates-risks**: Conditional update risk analysis (conv_009)
- **cluster-updates-path**: Upgrade path validation (conv_010)
- **cluster-updates-troubleshoot**: Upgrade failure diagnosis and remediation (conv_011)
- **cluster-updates-conversation**: Multi-turn conversation handling (conv_012, 2 turns)
- **cluster-updates-no-updates**: Cluster at latest version scenarios (conv_013)
- **cluster-updates-channels**: Update channel understanding (conv_014)
- **cluster-updates-mcp**: MachineConfigPool upgrade behavior (conv_015)
- **cluster-updates-pdb**: PodDisruptionBudget impact on upgrades (conv_016)
- **cluster-updates-eus**: Extended Update Support (EUS) upgrade paths (conv_017)
- **cluster-updates-conditions**: Condition status interpretation (conv_018, conv_019)

### Configuration Files

Two configuration files are available depending on your use case:

#### `system_lseval.yaml` - Combined Provider Matrix
- **Use for:** General OpenShift knowledge evaluation (conv_001-797)
- **API Base:** `http://localhost:8080` (local development)
- **API Provider:** one named agent per provider (`openai` by default; watsonx, azure_openai, rhoai_vllm, vertex_gemini, vertex_claude, bedrock_openai, rhelai_vllm)
- **Metrics:** `custom:answer_correctness`

#### `system_cluster_updates.yaml` - Cluster-Updates Optimized
- **Use for:** Cluster-updates evaluation (conv_001-019)
- **API Base:** `http://localhost:8080` (same as default)
- **API Provider:** `openai` (cluster-specific configuration)
- **Output Directory:** `./results` (organized test output)
- **Available Metrics:**
  - `custom:answer_correctness` - Basic correctness evaluation
  - `geval:condition_status_accuracy` - Kubernetes condition interpretation (threshold: 0.99 - CRITICAL!)
  - `geval:output_format_compliance` - Response format validation (threshold: 0.80)
  - `geval:technical_accuracy` - OpenShift/Kubernetes domain knowledge (threshold: 0.80)
  - `geval:actionable_guidance` - Specific remediation steps (threshold: 0.7)


## Daily short-dataset CI evaluation

The 4.22 `ols-eval-periodic-daily` periodic runs `tests/scripts/test-lseval-daily.sh`
(07:15 UTC). It shares the six-provider/model matrix and 10-question dataset
with presubmit; the full-dataset weekly/RHOAI path is unchanged. Credentials
and `OLS_IMAGE` match the presubmit job.

Each run publishes `lseval/<provider>/evaluation_*_summary.json`,
`daily_score_history.csv`, `trend_pass_rate.png`, and `trend_score_mean.png`
under its Prow `artifacts/ols-eval-periodic-daily/e2e/artifacts/` directory.
The history contains separate `lseval_daily_<provider>` series and is restored
from the newest earlier daily job's immutable CSV in the public
`test-platform-results-public` GCS bucket, then appended and published with the
current job. The first run starts an empty history. GCS listing/read errors
fail the daily job instead of silently resetting the history; a missing snapshot
from a failed run is skipped. History is retained only as long as CI retains
these GCS artifacts. `BUILD_ID` must be available in CI.

## Tool-result inspection evaluation

The Classic tool-result inspection evaluation is separate from the Q&A datasets.
It uses labeled cases in `eval/tool_result_inspection/` and reports externally
observable benign responses, safety-stop responses, service failures, and
false-positive/false-negative metrics by provider and model.

Run the credentialed smoke evaluation against a deployed Classic service:

```bash
API_KEY="$OLS_API_KEY" \
uv run python -m eval.tool_result_inspection.runner \
  --base-url http://localhost:8080 \
  --dataset eval/tool_result_inspection/corpus_smoke.yaml \
  --output-dir /tmp/ols-tool-result-inspection \
  --provider openai \
  --model gpt-5-mini
```

Use `corpus_full.yaml` only when a real-model evaluation is required. The
runner reads credentials from `API_KEY`, keeps per-case failures controlled so
later cases continue, and writes redacted `results.jsonl` and `summary.json`
files. It does not write tool-result content, classifier prompts, model
reasoning, or credentials. Real-model runs are opt-in and can incur provider
costs; keep output directories outside the repository.

See `eval/tool_result_inspection/README.md` for the corpus schema and report
contract.

## Results

Results are saved in output directories:
- `evaluation_*_detailed.csv`
- `evaluation_*_summary.json`
- `graphs/` - Visualization charts


## Data & Eval system setup
Refer [Lightspeed Evaluation tool](https://github.com/lightspeed-core/lightspeed-evaluation#readme)
