#!/bin/bash
set -eou pipefail

# Input env variables:
# - [PROVIDERNAME]_PROVIDER_KEY_PATH - path to a file containing the credentials
#   to be used with the llm provider. For Bedrock providers this is a
#   discriminator string ("iam" or "iam_role") instead of a file path;
#   see ensure_bedrock_iam_secret() in ols_installer.py.
# - OLS_IMAGE - pullspec for the ols image to deploy on the cluster
# - BEDROCK_AWS_ACCESS_KEY_ID        - (Bedrock IAM) AWS access key ID
# - BEDROCK_AWS_SECRET_ACCESS_KEY    - (Bedrock IAM) AWS secret access key
# - BEDROCK_ROLE_AWS_ACCESS_KEY_ID   - (Bedrock IAM role) AWS access key ID
# - BEDROCK_ROLE_AWS_SECRET_ACCESS_KEY - (Bedrock IAM role) AWS secret access key
# - BEDROCK_ROLE_ARN                 - (Bedrock IAM role) AWS role ARN


# Script flow:
# 1) Install OLS into a namespace on the cluster with valid config/api tokens and exposed via a route
# 2) Setup a service account w/ permission to access OLS
# 3) Wait for the ols api server to be available
# 4) Invoke the test-e2e Makefile target

make install-deps && make install-deps-test

DIR="${BASH_SOURCE%/*}"
if [[ ! -d "$DIR" ]]; then DIR="$PWD"; fi
. "$DIR/utils.sh"

# install operator-sdk 
export ARCH=$(case $(uname -m) in x86_64) echo -n amd64 ;; aarch64) echo -n arm64 ;; *) echo -n $(uname -m) ;; esac)
export OS=$(uname | awk '{print tolower($0)}')
export OPERATOR_SDK_DL_URL=https://github.com/operator-framework/operator-sdk/releases/download/v1.36.1
curl -LO ${OPERATOR_SDK_DL_URL}/operator-sdk_${OS}_${ARCH}
mkdir -p $HOME/.local/bin
chmod +x operator-sdk_${OS}_${ARCH} && mv operator-sdk_${OS}_${ARCH} $HOME/.local/bin/operator-sdk
export PATH=$HOME/.local/bin:$PATH
operator-sdk version

function run_litellm_suite() (
  # Filter before provisioning: run_suite filters only after setup here.
  if [[ -n "${E2E_MATRIX_FILTER:-}" ]]; then
    case " $E2E_MATRIX_FILTER " in
      (*" litellm_openai "*|*" litellm_anthropic "*) ;;
      (*) echo "E2E_MATRIX_FILTER matched no LiteLLM entries - skipping setup"; return 0 ;;
    esac
  fi
  set -euo pipefail
  umask 077
  local tmp settings
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  settings=$(bash "$DIR/e2e-install-litellm-proxy.sh" openshift-lightspeed gpt-6-luna "$OPENAI_PROVIDER_KEY_PATH")
  export LITELLM_BASE_URL LITELLM_ANTHROPIC_BASE_URL
  LITELLM_BASE_URL=$(printf '%s\n' "$settings" | awk -F= '$1 == "LITELLM_BASE_URL" {print $2}')
  [[ "$LITELLM_BASE_URL" == https://*/v1 ]]
  LITELLM_ANTHROPIC_BASE_URL=${LITELLM_BASE_URL%/v1}
  oc -n openshift-lightspeed extract secret/llm-creds-litellm --to="$tmp"
  test -s "$tmp/LITELLM_API_KEY"
  oc -n openshift-lightspeed create configmap litellm-e2e-ca \
    --from-file=ca-bundle.crt="$tmp/litellm-ca.crt" --dry-run=client -o yaml | oc apply -f -
  set +e
  E2E_MATRIX_CREDENTIAL_PROVIDERS="openai anthropic" \
    E2E_MATRIX_CREDENTIAL_KEY_PATHS="$tmp/LITELLM_API_KEY $tmp/LITELLM_API_KEY" \
    run_suite "litellm_matrix" "tool_calling or litellm_smoke" \
      "litellm_openai:openai:ci-openai litellm_anthropic:anthropic:ci-claude" \
      "$tmp/LITELLM_API_KEY $tmp/LITELLM_API_KEY" "multi" "$OLS_IMAGE" "litellm"
)

function run_suites() {
  local rc=0

  set +e
  # If changes are done in this file, please make sure they reflect in test-e2e-cluster-periodics.sh

  # runsuite arguments:
  # suiteid test_tags provider provider_keypath model ols_image os_config_suffix
  # empty test_tags means run all tests
  run_suite "azure_openai" "not certificates and not (tool_calling and not smoketest and not rag) and not byok1 and not byok2 and not quota_limits and not data_export" "azure_openai" "$AZUREOPENAI_PROVIDER_KEY_PATH" "gpt-6-luna" "$OLS_IMAGE" "default"
  (( rc = rc || $? ))

  run_suite "openai" "not azure_entra_id and not certificates and not (tool_calling and not smoketest and not rag) and not byok1 and not byok2 and not quota_limits and not data_export" "openai" "$OPENAI_PROVIDER_KEY_PATH" "gpt-6-luna" "$OLS_IMAGE" "default"
  (( rc = rc || $? ))

  # MCP e2e: run early while CR is still default openai shape; avoids races after tool_calling (introspection true).
  run_suite "openai_mcp" "mcp and not mcp_approval_timeout" "openai" "$OPENAI_PROVIDER_KEY_PATH" "gpt-6-luna" "$OLS_IMAGE" "mcp"
  (( rc = rc || $? ))
  run_suite "openai_mcp_timeout" "mcp_approval_timeout" "openai" "$OPENAI_PROVIDER_KEY_PATH" "gpt-6-luna" "$OLS_IMAGE" "mcp_timeout"
  (( rc = rc || $? ))

  # Run inspection for the audited provider/model matrix in PR CI. Set the flag
  # to 0 to skip these runs locally. All providers share one deployment (the
  # mcp_inspection_all OLSConfig) and the tests select provider/model per
  # request, so the matrix runs without redeploying between providers.
  if [[ "${RUN_TOOL_RESULT_INSPECTION_E2E:-1}" == "1" ]]; then
    run_suite "tool_result_inspection" "inspection" "openai azure_openai google_vertex google_vertex_anthropic rhoai_vllm rhelai_vllm" "$OPENAI_PROVIDER_KEY_PATH $AZUREOPENAI_PROVIDER_KEY_PATH $VERTEX_PROVIDER_KEY_PATH $VERTEX_PROVIDER_KEY_PATH $OPENAI_PROVIDER_KEY_PATH $OPENAI_PROVIDER_KEY_PATH" "multi" "$OLS_IMAGE" "mcp_inspection_all"
    (( rc = rc || $? ))
  fi

  run_suite "google_vertex" "not azure_entra_id and not certificates and not (tool_calling and not smoketest) and not byok1 and not byok2 and not quota_limits and not data_export" "google_vertex" "$VERTEX_PROVIDER_KEY_PATH" "gemini-3.1-flash-lite" "$OLS_IMAGE" "default"
  (( rc = rc || $? ))

  run_suite "google_vertex_anthropic" "not azure_entra_id and not certificates and not (tool_calling and not smoketest) and not byok1 and not byok2 and not quota_limits and not data_export" "google_vertex_anthropic" "$VERTEX_PROVIDER_KEY_PATH" "claude-haiku-5-5" "$OLS_IMAGE" "default"
  (( rc = rc || $? ))

  # The anthropic suite needs a credential the Konflux integration-test
  # pipeline does not provide; skip it there instead of failing on the
  # unbound variable under set -u.
  if [ -n "${ANTHROPIC_PROVIDER_KEY_PATH:-}" ]; then
    run_suite "anthropic" "not azure_entra_id and not certificates and not (tool_calling and not smoketest) and not byok1 and not byok2 and not quota_limits and not data_export" "anthropic" "$ANTHROPIC_PROVIDER_KEY_PATH" "claude-haiku-5-5" "$OLS_IMAGE" "default"
    (( rc = rc || $? ))
  else
    echo "Skipping anthropic suite: ANTHROPIC_PROVIDER_KEY_PATH is not set" >&2
  fi

  # smoke tests for RHOAI VLLM-compatible provider
  run_suite "rhoai_vllm" "smoketest" "rhoai_vllm" "$OPENAI_PROVIDER_KEY_PATH" "gpt-4.1-mini" "$OLS_IMAGE" "default"
  (( rc = rc || $? ))

  # smoke tests for RHELAI VLLM-compatible provider
  run_suite "rhelai_vllm" "smoketest" "rhelai_vllm" "$OPENAI_PROVIDER_KEY_PATH" "gpt-4.1-mini" "$OLS_IMAGE" "default"
  (( rc = rc || $? ))

  # Tool-calling matrix: provision credentials for every provider in the
  # shared CR. Keep Bedrock and Watsonx out until OLS-5148/OLS-5147 land.
  E2E_MATRIX_CREDENTIAL_PROVIDERS="openai azure_openai google_vertex_anthropic google_vertex"
  E2E_MATRIX_CREDENTIAL_KEY_PATHS="$OPENAI_PROVIDER_KEY_PATH $AZUREOPENAI_PROVIDER_KEY_PATH $VERTEX_PROVIDER_KEY_PATH $VERTEX_PROVIDER_KEY_PATH"
  run_suite "tool_calling_matrix" "tool_calling" "openai_tool_calling:openai:gpt-6-luna azure_openai_tool_calling:azure_openai:gpt-6-luna google_vertex_anthropic_tool_calling:google_vertex_anthropic:claude-haiku-5-5 google_vertex_tool_calling:google_vertex:gemini-3.1-flash-lite" "$OPENAI_PROVIDER_KEY_PATH $AZUREOPENAI_PROVIDER_KEY_PATH $VERTEX_PROVIDER_KEY_PATH $VERTEX_PROVIDER_KEY_PATH" "multi" "$OLS_IMAGE" "tool_calling_all"
  (( rc = rc || $? ))

  run_suite "gpt6_tool_calling_matrix" "gpt6_tool_calling" "openai_gpt6_tool_calling:openai:gpt-6-luna azure_openai_gpt6_tool_calling:azure_openai:gpt-6-luna" "$OPENAI_PROVIDER_KEY_PATH $AZUREOPENAI_PROVIDER_KEY_PATH" "multi" "$OLS_IMAGE" "gpt6_tool_calling_all"
  (( rc = rc || $? ))


  # quota limits tests, independent of provider therefore only testing one
  run_suite "quota_limits" "quota_limits" "openai" "$OPENAI_PROVIDER_KEY_PATH" "gpt-6-luna" "$OLS_IMAGE" "quota"
  (( rc = rc || $? ))

  # exporter test
  run_suite "data_export" "data_export" "openai" "$OPENAI_PROVIDER_KEY_PATH" "gpt-6-luna" "$OLS_IMAGE" "data_export"
  (( rc = rc || $? ))

  if [[ -n "${LITELLM_ANTHROPIC_TOKEN_FILE:-}" ]]; then
    run_litellm_suite
    (( rc = rc || $? ))
  fi

  check_matrix_filter_matches
  (( rc = rc || $? ))

  cleanup_ols_operator 

  set -e

  return $rc
}

function finish() {
    stop_e2e_mock_mcp
    if [ "${LOCAL_MODE:-0}" -eq 1 ]; then
      # When running locally, cleanup the tmp files
      rm -rf "$ARTIFACT_DIR"
    fi
}
trap finish EXIT

# ARTIFACT_DIR is defined when running in a prow job, content
# in this location is automatically collected at the end of the test job
# If ARTIFACT_DIR is not defined, we are running locally on a developer machine
if [ -z "${ARTIFACT_DIR:-}" ]; then
    # temp directory for generated resource yamls
    export ARTIFACT_DIR=$(mktemp -d)
    # Clean up the tmpdir on exit
    readonly LOCAL_MODE=1
fi

start_e2e_mock_mcp
run_suites
