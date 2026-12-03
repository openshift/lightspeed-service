"""Integration tests for basic OLS REST API endpoints."""

# we add new attributes into pytest instance, which is not recognized
# properly by linters
# pyright: reportAttributeAccessIssue=false

import json
import re

import pytest
import requests

from ols.constants import (
    HTTP_REQUEST_HEADERS_TO_REDACT,
    SERVICE_NAME,
)
from ols.utils import suid
from tests.e2e.utils import client as client_utils
from tests.e2e.utils import cluster as cluster_utils
from tests.e2e.utils import cluster_api
from tests.e2e.utils import metrics as metrics_utils
from tests.e2e.utils import response as response_utils
from tests.e2e.utils.adapt_ols_config import wait_for_olsconfig
from tests.e2e.utils.constants import (
    BASIC_ENDPOINTS_TIMEOUT,
    CONVERSATION_ID,
    LLM_REST_API_TIMEOUT,
    NON_LLM_REST_API_TIMEOUT,
    OLS_USER_DATA_COLLECTION_INTERVAL_SHORT,
    OLS_USER_DATA_PATH,
)
from tests.e2e.utils.data_collector_control import prepare_for_data_collection_test
from tests.e2e.utils.decorators import retry
from tests.e2e.utils.postgres import (
    read_conversation_history,
    read_conversation_history_count,
    retrieve_connection,
)
from tests.e2e.utils.retry import retry_until_timeout_or_success
from tests.e2e.utils.wait_for_ols import wait_for_ols


@pytest.fixture(name="postgres_connection", scope="module")
def fixture_postgres_connection():
    """Fixture with Postgres connection."""
    return retrieve_connection()


@pytest.mark.smoketest
@retry(max_attempts=3, wait_between_runs=10)
def test_readiness():
    """Test handler for /readiness REST API endpoint."""
    endpoint = "/readiness"
    with metrics_utils.RestAPICallCounterChecker(pytest.metrics_client, endpoint):
        response = pytest.client.get(endpoint, timeout=LLM_REST_API_TIMEOUT)
        assert response.status_code == requests.codes.ok
        response_utils.check_content_type(response, "application/json")
        assert response.json() == {"ready": True, "reason": "service is ready"}


@pytest.mark.smoketest
@retry(max_attempts=3, wait_between_runs=10)
def test_liveness():
    """Test handler for /liveness REST API endpoint."""
    endpoint = "/liveness"
    with metrics_utils.RestAPICallCounterChecker(pytest.metrics_client, endpoint):
        response = pytest.client.get(endpoint, timeout=BASIC_ENDPOINTS_TIMEOUT)
        assert response.status_code == requests.codes.ok
        response_utils.check_content_type(response, "application/json")
        assert response.json() == {"alive": True}


def test_metrics() -> None:
    """Check if service provides metrics endpoint with expected metrics."""
    response = pytest.metrics_client.get("/metrics", timeout=BASIC_ENDPOINTS_TIMEOUT)
    assert response.status_code == requests.codes.ok
    assert response.text is not None

    # counters that are expected to be part of metrics
    expected_counters = (
        "ols_rest_api_calls_total",
        "ols_llm_calls_total",
        "ols_llm_calls_failures_total",
        "ols_llm_token_sent_total",
        "ols_llm_token_received_total",
        "ols_provider_model_configuration",
    )

    # check if all counters are present
    for expected_counter in expected_counters:
        assert f"{expected_counter} " in response.text

    # check the duration histogram presence
    assert 'response_duration_seconds_count{path="/metrics"}' in response.text
    assert 'response_duration_seconds_sum{path="/metrics"}' in response.text


def test_model_provider():
    """Read configured model and provider from metrics."""
    model, provider = metrics_utils.get_enabled_model_and_provider(
        pytest.metrics_client
    )

    # enabled model must be one of our expected combinations
    assert (model, provider) in {
        ("gpt-6-luna", "openai"),
        ("gpt-6-luna", "azure_openai"),
        ("ibm/granite-4-h-small", "watsonx"),
        ("anthropic.claude-haiku-5-5", "bedrock"),
        ("openai.gpt-6-luna", "bedrock"),
        ("gemini-3.1-flash-lite", "google_vertex"),
        ("claude-haiku-5-5", "google_vertex_anthropic"),
        ("claude-haiku-5-5", "anthropic"),
    }


def test_one_default_model_provider():
    """Check if one model and provider is selected as default."""
    states = metrics_utils.get_enable_status_for_all_models(pytest.metrics_client)
    enabled_states = [state for state in states if state is True]
    assert (
        len(enabled_states) == 1
    ), "one model and provider should be selected as default"


@pytest.mark.cluster
def test_improper_token():
    """Test accessing /v1/query endpoint using improper auth. token."""
    response = pytest.client.post(
        "/v1/query",
        json={"query": "what is foo in bar?"},
        timeout=NON_LLM_REST_API_TIMEOUT,
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert response.status_code == requests.codes.forbidden


@pytest.mark.cluster
def test_forbidden_user():
    """Test scenarios where we expect an unauthorized response.

    Test accessing /v1/query endpoint using the metrics user w/ no ols permissions,
    Test accessing /metrics endpoint using the ols user w/ no ols-metrics permissions.
    """
    response = pytest.metrics_client.post(
        "/v1/query",
        json={"query": "what is foo in bar?"},
        timeout=NON_LLM_REST_API_TIMEOUT,
    )
    assert response.status_code == requests.codes.forbidden
    response = pytest.client.get("/metrics", timeout=BASIC_ENDPOINTS_TIMEOUT)
    assert response.status_code == requests.codes.forbidden


@pytest.mark.data_export
def test_transcripts_storing_cluster():
    """Test if the transcripts are stored properly."""
    transcripts_path = OLS_USER_DATA_PATH + "/transcripts"
    cluster_utils.wait_for_running_pod()
    pod_name = cluster_utils.get_pod_by_prefix()[0]

    # there are multiple tests running agains cluster, so transcripts
    # can be already present - we need to ensure the storage is empty
    # for this test
    transcripts = cluster_utils.list_path(pod_name, transcripts_path)
    if transcripts:
        cluster_utils.remove_dir(pod_name, transcripts_path)
        assert cluster_utils.list_path(pod_name, transcripts_path) == []

    response = pytest.client.post(
        "/v1/query",
        json={
            "query": "what is kubernetes?",
            "attachments": [
                {
                    "attachment_type": "log",
                    "content_type": "text/plain",
                    # Sample content
                    "content": "Kubernetes is a core component of OpenShift.",
                }
            ],
        },
        timeout=LLM_REST_API_TIMEOUT,
    )
    assert response.status_code == requests.codes.ok

    transcript = cluster_utils.get_single_existing_transcript(
        pod_name, transcripts_path
    )

    assert transcript["metadata"]  # just check if it is not empty
    assert transcript["redacted_query"] == "what is kubernetes?"
    # we don't want llm response influence this test
    assert "llm_response" in transcript
    assert "rag_chunks" in transcript
    assert isinstance(transcript["rag_chunks"], list)
    assert "truncated" in transcript

    # check the attachment node existence and its content
    assert "attachments" in transcript

    expected_attachment_node = [
        {
            "attachment_type": "log",
            "content_type": "text/plain",
            "content": "Kubernetes is a core component of OpenShift.",
        }
    ]
    assert transcript["attachments"] == expected_attachment_node
    assert isinstance(transcript["tool_calls"], list)


@retry(max_attempts=3, wait_between_runs=10)
def test_openapi_endpoint():
    """Test handler for /opanapi REST API endpoint."""
    response = pytest.client.get("/openapi.json", timeout=BASIC_ENDPOINTS_TIMEOUT)
    assert response.status_code == requests.codes.ok
    response_utils.check_content_type(response, "application/json")

    payload = response.json()
    assert payload is not None, "Incorrect response"

    # check the metadata nodes
    for attribute in ("openapi", "info", "components", "paths"):
        assert (
            attribute in payload
        ), f"Required metadata attribute {attribute} not found"

    # check application description
    info = payload["info"]
    assert "description" in info, "Service description not provided"
    assert f"{SERVICE_NAME} service API specification" in info["description"]

    # elementary check that all mandatory endpoints are covered
    paths = payload["paths"]
    for endpoint in ("/readiness", "/liveness", "/v1/query", "/v1/feedback"):
        assert endpoint in paths, f"Endpoint {endpoint} is not described"

    # retrieve pre-generated OpenAPI schema
    with open("docs/openapi.json", encoding="utf-8") as fin:
        expected_schema = json.load(fin)

    # remove node that is not included in pre-generated OpenAPI schema
    del payload["info"]["license"]

    # compare schemas (as dicts)
    assert (
        payload == expected_schema
    ), "OpenAPI schema returned from service does not have expected content."


def test_cache_existence(postgres_connection):
    """Test the cache existence."""
    if postgres_connection is None:
        pytest.skip("Postgres is not accessible.")

    value = read_conversation_history_count(postgres_connection)
    # check if history exists at all
    assert value is not None


def test_conversation_in_postgres_cache(postgres_connection) -> None:
    """Check how/if the conversation is stored in cache."""
    if postgres_connection is None:
        pytest.skip("Postgres is not accessible.")

    cid = suid.get_suid()
    client_utils.perform_query(pytest.client, cid, "what is kubernetes?")

    conversation, updated_at = read_conversation_history(postgres_connection, cid)
    assert conversation is not None
    assert updated_at is not None

    # deserialize conversation into list of messages
    deserialized = json.loads(conversation)
    assert deserialized is not None

    # we expect one question + one answer
    assert len(deserialized) == 2

    # question check
    assert "what is kubernetes?" in deserialized[0].content

    # trivial check for answer (exact check is done in different tests)
    assert "Kubernetes" in deserialized[1].content

    # second question
    client_utils.perform_query(pytest.client, cid, "what is openshift virtualization?")

    conversation, updated_at = read_conversation_history(postgres_connection, cid)
    assert conversation is not None

    # unpickle conversation into list of messages
    deserialized = json.loads(conversation, errors="strict")
    assert deserialized is not None

    # we expect one question + one answer
    assert len(deserialized) == 4

    # first question
    assert "what is kubernetes?" in deserialized[0].content

    # first answer
    assert "Kubernetes" in deserialized[1].content

    # second question
    assert "what is openshift virtualization?" in deserialized[2].content

    # second answer
    assert "OpenShift" in deserialized[3].content


def _exporter_upload_completed(logs: str) -> bool:
    """Require successful upload and report an HTTP failure without its body."""
    failure = re.search(r"Data upload failed with response code: (\d{3})", logs)
    if failure:
        pytest.fail(f"Exporter upload failed with HTTP {failure.group(1)}")
    return all(
        marker in logs
        for marker in (
            "Collected 1 files",
            "Uploading data chunk",
            "Data uploaded with request_id:",
        )
    )


@pytest.fixture(name="paused_export_operator")
def fixture_paused_export_operator():
    """Prevent reconciliation from undoing the test's manual exporter mode."""
    operator = "lightspeed-operator-controller-manager"
    try:
        cluster_api.scale_deployment(operator, 0)
        assert retry_until_timeout_or_success(
            30,
            3,
            lambda: not cluster_utils.get_pod_by_prefix(
                prefix=operator, fail_not_found=False
            ),
            "Waiting for operator to scale down",
        ), "Operator did not stop before exporter setup"
        yield
    finally:
        cluster_api.scale_deployment(operator, 1)


@pytest.mark.data_export
@pytest.mark.usefixtures("paused_export_operator")
def test_user_data_collection():
    """Test user data collection and upload to ingress.

    This test runs in isolation with the 'data_export' marker.
    It patches the exporter to use manual mode so it uses the ConfigMap token.
    """

    def filter_logs(logs: str, last_log_line: str) -> str:
        filtered_logs = []
        new_logs = False
        for line in logs.split("\n"):
            if line == last_log_line:
                new_logs = True
                continue
            if new_logs:
                filtered_logs.append(line)
        return "\n".join(filtered_logs)

    def get_last_log_line(logs: str) -> str:
        return [line for line in logs.split("\n") if line][-1]

    # Prepare: patch to manual mode, set short interval, configure stage ingress
    controller = prepare_for_data_collection_test(
        short_interval_seconds=OLS_USER_DATA_COLLECTION_INTERVAL_SHORT
    )

    data_collection_container_name = "lightspeed-to-dataverse-exporter"
    pod_name = controller.pod_name

    # Get baseline logs
    container_log = cluster_utils.get_container_log(
        pod_name, data_collection_container_name
    )
    last_log_line = get_last_log_line(container_log)

    def new_exporter_logs() -> str:
        return filter_logs(
            cluster_utils.get_container_log(pod_name, data_collection_container_name),
            last_log_line,
        )

    def empty_cycle_completed() -> bool:
        logs = new_exporter_logs()
        if "Uploading data chunk" in logs:
            pytest.fail("Exporter attempted an unexpected upload")
        return "No data marked for collection in" in logs

    assert retry_until_timeout_or_success(
        30, 2, empty_cycle_completed, "Waiting for an empty exporter collection cycle"
    ), "Exporter did not report an empty collection cycle"

    last_log_line = get_last_log_line(
        cluster_utils.get_container_log(pod_name, data_collection_container_name)
    )

    # Create new data via feedback endpoint
    response = pytest.client.post(
        "/v1/feedback",
        json={
            "conversation_id": CONVERSATION_ID,
            "user_question": "what is OCP4?",
            "llm_response": "Openshift 4 is ...",
            "sentiment": 1,
        },
        timeout=BASIC_ENDPOINTS_TIMEOUT,
    )
    assert response.status_code == requests.codes.ok

    assert retry_until_timeout_or_success(
        30,
        2,
        lambda: _exporter_upload_completed(new_exporter_logs()),
        "Waiting for the exporter to collect and upload feedback",
    ), "Exporter did not report collecting one file and successfully uploading it"

    # Verify data was cleaned up after upload
    user_data = cluster_utils.list_path(pod_name, f"{OLS_USER_DATA_PATH}/feedback/")
    assert user_data == []


@pytest.mark.cluster
def test_http_header_redaction():
    """Test that sensitive HTTP headers are redacted from the logs."""
    for header in HTTP_REQUEST_HEADERS_TO_REDACT:
        endpoint = "/liveness"
        with metrics_utils.RestAPICallCounterChecker(pytest.metrics_client, endpoint):
            response = pytest.client.get(
                endpoint,
                headers={f"{header}": "some_value"},
                timeout=BASIC_ENDPOINTS_TIMEOUT,
            )
            assert response.status_code == requests.codes.ok
            response_utils.check_content_type(response, "application/json")
            assert response.json() == {"alive": True}

    container_log = cluster_utils.get_container_log(
        cluster_utils.get_pod_by_prefix()[0], "lightspeed-service-api"
    )

    for header in HTTP_REQUEST_HEADERS_TO_REDACT:
        assert f'"{header}":"XXXXX"' in container_log
        assert f'"{header}":"some_value"' not in container_log


@pytest.mark.azure_entra_id
def test_azure_entra_id():
    """Test single question via Azure Entra ID credentials."""
    response = pytest.client.post(
        "/v1/query",
        json={
            "query": "what is kubernetes?",
            "provider": "azure_openai_with_entra_id",
            "model": "gpt-6-luna",
        },
        timeout=LLM_REST_API_TIMEOUT,
    )
    assert response.status_code == requests.codes.ok

    response_utils.check_content_type(response, "application/json")
    json_response = response.json()

    # checking a few major information from response
    assert re.search(
        r"kubernetes|openshift",
        json_response["response"],
        re.IGNORECASE,
    )


@pytest.mark.certificates
def test_generated_service_certs_rotation():
    """Verify OLS responds after certificate rotation."""
    service_tls = cluster_utils.get_certificate_secret_name()
    cluster_utils.delete_resource(
        resource="secret", name=service_tls, namespace="openshift-lightspeed"
    )
    # Readiness gate only; verify=False fallback is acceptable here because
    # the retried query below validates the service is functional end-to-end.
    assert wait_for_ols(
        pytest.ols_url, timeout=300, interval=10
    ), "OLS did not become ready after service certificate rotation"

    response: requests.Response | None = None
    last_error: Exception | None = None

    def _query_succeeds() -> bool:
        nonlocal response, last_error
        last_error = None
        try:
            response = pytest.client.post(
                "/v1/query",
                json={"query": "what is kubernetes?"},
                timeout=LLM_REST_API_TIMEOUT,
            )
            return response.status_code == requests.codes.ok
        except Exception as e:
            last_error = e
            raise

    assert retry_until_timeout_or_success(
        6,
        30,
        _query_succeeds,
        "Retrying query while route stabilizes after service cert rotation",
    ), (
        "OLS query failed after service cert rotation: "
        f"{last_error or (f'status {response.status_code}' if response else 'unknown')}"
    )


@pytest.mark.certificates
def test_ca_service_certs_rotation():
    """Verify OLS responds after ca certificate rotation."""
    original_pods = cluster_utils.get_pod_by_prefix()
    cluster_utils.delete_resource(
        resource="secret", name="signing-key", namespace="openshift-service-ca"
    )

    def _new_pod_is_running():
        current_pods = cluster_utils.get_pod_by_prefix(fail_not_found=False)
        return len(current_pods) >= 1 and any(
            pod not in original_pods for pod in current_pods
        )

    assert retry_until_timeout_or_success(
        60,
        10,
        _new_pod_is_running,
        "Waiting for operator to roll pods after CA cert rotation",
    ), "Timed out waiting for pod rollout after CA certificate rotation"

    cluster_utils.wait_for_running_pod()
    # Readiness gate only; verify=False fallback is acceptable here because
    # the retried query below validates the service is functional end-to-end.
    assert wait_for_ols(
        pytest.ols_url, timeout=300, interval=10
    ), "OLS did not become ready after CA certificate rotation"

    response: requests.Response | None = None
    last_error: Exception | None = None

    def _query_succeeds() -> bool:
        nonlocal response, last_error
        last_error = None
        try:
            response = pytest.client.post(
                "/v1/query",
                json={"query": "what is kubernetes?"},
                timeout=LLM_REST_API_TIMEOUT,
            )
            return response.status_code == requests.codes.ok
        except Exception as e:
            last_error = e
            raise

    assert retry_until_timeout_or_success(
        6,
        30,
        _query_succeeds,
        "Retrying query while route stabilizes after CA cert rotation",
    ), (
        "OLS query failed after CA cert rotation: "
        f"{last_error or (f'status {response.status_code}' if response else 'unknown')}"
    )


def _query_until_ready(description):
    """Retry a query until the app-server is fully functional again.

    Config changes redeploy the app-server; its rollout can complete while
    the LLM dependencies are still starting up, so /v1/query may transiently
    return 500/503 or a non-JSON error body (OLS-5068). Such failures occur
    before the quota charge, so retries do not affect quota accounting —
    except a client timeout after a server-side commit, which can persist a
    charge the test then tolerates (see ClusterQuotaLimiter assertion).
    """
    response: requests.Response | None = None
    last_error: Exception | None = None

    def _query_succeeds() -> bool:
        nonlocal response, last_error
        last_error = None
        try:
            response = pytest.client.post(
                "/v1/query",
                json={"query": "what is kubernetes?"},
                timeout=LLM_REST_API_TIMEOUT,
            )
            if response.status_code != requests.codes.ok:
                return False
            response.json()  # raises JSONDecodeError on non-JSON error bodies
            return True
        except Exception as e:
            last_error = e
            raise

    assert retry_until_timeout_or_success(
        6,
        30,
        _query_succeeds,
        description,
    ), (
        "OLS query did not succeed after quota limiter change: "
        f"{last_error or (f'status {response.status_code}' if response is not None else 'unknown')}"
    )
    return response


def _set_quota_limiters(limiters: list[dict]) -> None:
    """Apply quota changes through the operator and wait for the current spec."""
    cluster_api.patch_resource(
        "olsconfig",
        "cluster",
        {"spec": {"ols": {"quotaHandlersConfig": {"limitersConfig": limiters}}}},
    )
    wait_for_olsconfig()


@pytest.mark.quota_limits
def test_quota_limits():
    """Verify OLS quota limits."""
    response = _query_until_ready("Retrying initial query while route stabilizes")

    # assert that the available quota is
    # less than the initial one hardcoded in the olsconfig
    assert (
        response.json()["available_quotas"]["UserQuotaLimiter"] < 11111
    ), "available quota was not used or user limits were ignored"
    assert response.json()["input_tokens"] > 0, "input tokens were not populated"
    config = cluster_api.read_resource("olsconfig", "cluster")
    limiters = config["spec"]["ols"]["quotaHandlersConfig"]["limitersConfig"]
    cluster_limiter = next(
        limiter for limiter in limiters if limiter["type"] == "cluster_limiter"
    )
    cluster_quota = cluster_limiter["initialQuota"]
    _set_quota_limiters([cluster_limiter])
    response = _query_until_ready(
        "Retrying query while route stabilizes after limiter change"
    )
    payload = response.json()
    quotas = payload["available_quotas"]
    assert "UserQuotaLimiter" not in quotas, "Removed user quota limiter still applies"
    assert payload["input_tokens"] > 0, "input tokens were not populated"
    charged_tokens = payload["input_tokens"] + payload["output_tokens"]
    # Exact equality would fail if a retried attempt was abandoned by a
    # client timeout after the server committed its charge; tolerate any
    # such extra charges while still requiring the final charge to apply.
    assert (
        quotas["ClusterQuotaLimiter"] <= cluster_quota - charged_tokens
    ), "cluster quota was not decremented by the charged tokens"
    _set_quota_limiters([])
    response = _query_until_ready(
        "Retrying query while route stabilizes after limiter removal"
    )

    with pytest.raises(KeyError):
        assert not response.json()["available_quotas"][
            "UserQuotaLimiter"
        ], "available quota populated after being removed from config"
    with pytest.raises(KeyError):
        assert not response.json()["available_quotas"][
            "ClusterQuotaLimiter"
        ], "available quota populated after being removed from config"
    assert response.json()["input_tokens"] > 0, "input tokens were not populated"
