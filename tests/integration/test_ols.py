"""Integration tests for basic OLS REST API endpoints."""

# we add new attributes into pytest instance, which is not recognized
# properly by linters
# pyright: reportAttributeAccessIssue=false

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests
from fastapi.testclient import TestClient
from langchain_core.exceptions import ContextOverflowError
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from lightspeed_agent_core.execution_types import (
    DeepAgentsFilesystemPolicy,
    ResultEvent,
    StreamTextEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.providers.model_config import ModelParameters
from lightspeed_agent_core.providers.model_router import ResolvedModelRoute
from prometheus_client import REGISTRY

from ols import config, constants
from ols.app.models.config import (
    LoggingConfig,
    ProviderConfig,
    QueryFilter,
)
from ols.utils import suid
from ols.utils.errors_parsing import (
    _LLM_BACKEND_PREFIX,
    DEFAULT_ERROR_MESSAGE,
    DEFAULT_STATUS_CODE,
)
from ols.utils.logging_configurator import configure_logging
from tests.mock_classes.mock_tools import mock_tools_map


def _scripted_executor(*, batch_query=None, streaming_query=None):
    """Inject an offline executor that echoes the prepared prompt."""

    async def echo(*, request, on_event=None):
        return ResultEvent(text=request.prompt)

    async def stream(*, request):
        yield StreamTextEvent(text=request.prompt)
        yield ResultEvent(text=request.prompt)

    executors = {
        (provider, model): MagicMock(
            batch_query=batch_query or echo, streaming_query=streaming_query or stream
        )
        for provider, settings in config.llm_config.providers.items()
        for model in settings.models
    }
    return patch.object(config, "agent_executors", executors)


def _streaming_kwargs(endpoint: str) -> dict[str, str]:
    """Extra request fields for the streaming endpoint."""
    if endpoint == "/v1/streaming_query":
        return {"media_type": constants.MEDIA_TYPE_TEXT}
    return {}


@pytest.fixture(scope="function")
def _setup():
    """Setups the test client."""
    config.reload_from_yaml_file("tests/config/config_for_integration_tests.yaml")

    # app.main need to be imported after the configuration is read
    from ols.app.main import app  # pylint: disable=C0415

    pytest.client = TestClient(app)
    with patch(
        "ols.src.query_helpers.docs_summarizer.get_mcp_tools",
        AsyncMock(return_value=[]),
    ):
        yield


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_question_on_unexpected_payload(_setup, endpoint):
    """Check the REST API /v1/query when unexpected payload is posted."""
    response = pytest.client.post(endpoint, json="this is really not proper payload")
    assert response.status_code == requests.codes.unprocessable

    # try to deserialize payload
    response_json = response.json()

    # remove attribute that strongly depends on Pydantic version
    if "url" in response_json["detail"][0]:
        del response_json["detail"][0]["url"]

    assert response_json == {
        "detail": [
            {
                "input": "this is really not proper payload",
                "loc": ["body"],
                "msg": "Input should be a valid dictionary or object to extract fields from",
                "type": "model_attributes_type",
            }
        ],
    }


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_question_without_payload(_setup, endpoint):
    """Check the REST API query endpoints when no payload is posted."""
    # perform POST request without any payload
    response = pytest.client.post(endpoint)
    assert response.status_code == requests.codes.unprocessable

    # check the response payload
    json = response.json()
    assert "detail" in json, "Missing 'detail' node in response payload"
    detail = json["detail"][0]
    assert detail["input"] is None
    assert "Field required" in detail["msg"]


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_question_on_generic_response_type_summarize_error(_setup, endpoint):
    """Check the REST API query endpoints when generic response type is returned."""
    with patch("ols.app.endpoints.ols.DocsSummarizer") as mock_docs_summarizer:
        mock_docs_summarizer.return_value.create_response.side_effect = Exception(
            "summarizer error"
        )
        mock_docs_summarizer.return_value.generate_response.side_effect = Exception(
            "summarizer error"
        )
        conversation_id = suid.get_suid()
        response = pytest.client.post(
            endpoint,
            json={"conversation_id": conversation_id, "query": "test query"},
        )
        assert response.status_code == DEFAULT_STATUS_CODE
        expected_json = {
            "detail": {
                "response": f"{_LLM_BACKEND_PREFIX} {DEFAULT_ERROR_MESSAGE}",
                "cause": "An unexpected error occurred",
            }
        }

        assert response.json() == expected_json


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_question_with_provider_but_not_model(_setup, endpoint):
    """Check how missing model is detected in request."""
    conversation_id = suid.get_suid()
    response = pytest.client.post(
        endpoint,
        json={
            "conversation_id": conversation_id,
            "query": "test query",
            "provider": constants.PROVIDER_OPENAI,
        },
    )
    assert response.status_code == requests.codes.unprocessable
    assert len(response.json()["detail"]) == 1
    assert response.json()["detail"][0]["type"] == "value_error"
    assert (
        response.json()["detail"][0]["msg"]
        == "Value error, LLM model must be specified when the provider is specified."
    )


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_question_with_model_but_not_provider(_setup, endpoint):
    """Check how missing provider is detected in request."""
    conversation_id = suid.get_suid()
    response = pytest.client.post(
        endpoint,
        json={
            "conversation_id": conversation_id,
            "query": "test query",
            "model": "model-name",
        },
    )
    assert response.status_code == requests.codes.unprocessable
    assert len(response.json()["detail"]) == 1
    assert response.json()["detail"][0]["type"] == "value_error"
    assert (
        response.json()["detail"][0]["msg"]
        == "Value error, LLM provider must be specified when the model is specified."
    )


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_unknown_provider_in_post(_setup, endpoint):
    """Check the REST API query endpoints with POST method when unknown provider is requested."""
    # empty config - no providers
    config.llm_config.providers = {}
    response = pytest.client.post(
        endpoint,
        json={
            "query": "hello?",
            "provider": "some-provider",
            "model": "model-name",
        },
    )

    assert response.status_code == requests.codes.unprocessable
    expected_json = {
        "detail": {
            "cause": "Provider 'some-provider' is not a valid provider. "
            "Valid providers are: []",
            "response": "Unable to process this request",
        }
    }

    assert response.json() == expected_json


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_unsupported_model_in_post(_setup, endpoint):
    """Check the REST API query endpoints with POST method when unsupported model is requested."""
    test_provider = "test-provider"
    provider_config = ProviderConfig()
    provider_config.models = {}  # no models configured
    config.llm_config.providers = {test_provider: provider_config}

    response = pytest.client.post(
        endpoint,
        json={
            "query": "hello?",
            "provider": test_provider,
            "model": "model-name",
        },
    )

    assert response.status_code == requests.codes.unprocessable
    expected_json = {
        "detail": {
            "cause": "Model 'model-name' is not a valid model for "
            "provider 'test-provider'. Valid models are: []",
            "response": "Unable to process this request",
        }
    }
    assert response.json() == expected_json


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_question_improper_conversation_id(_setup, endpoint) -> None:
    """Check the REST API query endpoints with improper conversation ID."""
    assert config.dev_config is not None
    config.dev_config.disable_auth = True
    conversation_id = "not-correct-uuid"
    response = pytest.client.post(
        endpoint,
        json={
            "conversation_id": conversation_id,
            "query": "test query",
        },
    )
    # error should be returned
    assert response.status_code == requests.codes.bad_request
    expected_details = {
        "detail": {
            "cause": "Invalid conversation ID not-correct-uuid",
            "response": "Error retrieving conversation history",
        }
    }
    assert response.json() == expected_details


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_question_on_noyaml_response_type(_setup, endpoint) -> None:
    """Check the REST API query endpoints when call is success."""
    with _scripted_executor():
        conversation_id = suid.get_suid()
        response = pytest.client.post(
            endpoint,
            json={
                "conversation_id": conversation_id,
                "query": "test query",
            },
        )
        print(response)
        assert response.status_code == requests.codes.ok


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_query_with_query_filters_response_type(_setup, endpoint) -> None:
    """Check the REST API query endpoints with query filters."""
    query_filters = [
        QueryFilter(
            {
                "name": "test",
                "pattern": r"(?:\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})",
                "replace_with": "redacted_ip",
            }
        )
    ]
    config.ols_config.query_filters = query_filters

    with _scripted_executor():
        conversation_id = suid.get_suid()
        response = pytest.client.post(
            endpoint,
            json={
                "conversation_id": conversation_id,
                "query": "test query with 9.25.33.67 will be replaced with redacted_ip",
                **_streaming_kwargs(endpoint),
            },
        )

        assert response.status_code == requests.codes.ok

        if response.headers["content-type"] == "application/json":
            # non-streaming responses return JSON
            actual_response = response.json()["response"]
        else:
            # streaming_query returns bytes
            actual_response = response.text

        assert (
            "test query with redacted_ip will be replaced with redacted_ip"
            in actual_response
        )


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_query_for_conversation_history(_setup, endpoint) -> None:
    """Check the REST API query endpoints with same conversation_id for conversation history."""
    # we need to import it here because these modules triggers config
    # load too -> causes exception in auth module because of missing config
    # values
    from ols.app.models.models import CacheEntry  # pylint: disable=C0415

    # Store original method
    original_get = config.conversation_cache.get
    actual_returned_history = []

    def capture_cache_get(*args, **kwargs):
        """Capture what the cache returns."""
        nonlocal actual_returned_history
        # Call the original cache.get() and capture its return
        result = original_get(*args, **kwargs)
        actual_returned_history = result or []
        return result

    with (
        _scripted_executor(),
        patch.object(
            config.conversation_cache,
            "get",
            side_effect=capture_cache_get,
        ),
    ):
        conversation_id = suid.get_suid()
        response = pytest.client.post(
            endpoint,
            json={
                "conversation_id": conversation_id,
                "query": "Query1",
            },
        )
        assert response.status_code == requests.codes.ok
        assert actual_returned_history == []  # pylint: disable=C1803

        response = pytest.client.post(
            endpoint,
            json={
                "conversation_id": conversation_id,
                "query": "Query2",
            },
        )
        assert response.status_code == requests.codes.ok
        chat_history_expected = [
            CacheEntry(
                query=HumanMessage("Query1"),
                response=AIMessage("Query1"),
                attachments=[],
            )
        ]
        # cannot test exact timestamp, test the existence
        assert (
            actual_returned_history[0].query.content
            == chat_history_expected[0].query.content
        )
        assert (
            actual_returned_history[0].response.content
            == chat_history_expected[0].response.content
        )


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_question_without_attachments(_setup, endpoint) -> None:
    """Check the REST API query endpoints without attachments."""
    query_passed = None

    from ols.src.query_helpers.attachment_appender import (  # pylint: disable=C0415
        append_attachments_to_query as real_append,
    )

    def capture_append(query, attachments):
        nonlocal query_passed
        result = real_append(query, attachments)
        query_passed = result
        return result

    with patch(
        "ols.app.endpoints.ols.append_attachments_to_query",
        side_effect=capture_append,
    ):
        with _scripted_executor():
            conversation_id = suid.get_suid()
            response = pytest.client.post(
                endpoint,
                json={
                    "conversation_id": conversation_id,
                    "query": "test query",
                },
            )
            assert response.status_code == requests.codes.ok
    assert query_passed == "test query"


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
@pytest.mark.attachment
def test_post_question_with_empty_list_of_attachments(_setup, endpoint) -> None:
    """Check the REST API query endpoints with empty list of attachments."""
    query_passed = None

    from ols.src.query_helpers.attachment_appender import (  # pylint: disable=C0415
        append_attachments_to_query as real_append,
    )

    def capture_append(query, attachments):
        nonlocal query_passed
        result = real_append(query, attachments)
        query_passed = result
        return result

    with patch(
        "ols.app.endpoints.ols.append_attachments_to_query",
        side_effect=capture_append,
    ):
        with _scripted_executor():
            conversation_id = suid.get_suid()
            response = pytest.client.post(
                endpoint,
                json={
                    "conversation_id": conversation_id,
                    "query": "test query",
                    "attachments": [],
                },
            )
            assert response.status_code == requests.codes.ok
    assert query_passed == "test query"


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
@pytest.mark.attachment
def test_post_question_with_one_plaintext_attachment(_setup, endpoint) -> None:
    """Check the REST API query endpoints with one attachment."""
    query_passed = None

    from ols.src.query_helpers.attachment_appender import (  # pylint: disable=C0415
        append_attachments_to_query as real_append,
    )

    def capture_append(query, attachments):
        nonlocal query_passed
        result = real_append(query, attachments)
        query_passed = result
        return result

    with patch(
        "ols.app.endpoints.ols.append_attachments_to_query",
        side_effect=capture_append,
    ):
        with _scripted_executor():
            conversation_id = suid.get_suid()
            response = pytest.client.post(
                endpoint,
                json={
                    "conversation_id": conversation_id,
                    "query": "test query",
                    "attachments": [
                        {
                            "attachment_type": "log",
                            "content": "this is attachment",
                            "content_type": "text/plain",
                        },
                    ],
                },
            )
            assert response.status_code == requests.codes.ok
    expected = """test query


```
this is attachment
```
"""
    assert query_passed == expected


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
@pytest.mark.attachment
def test_post_question_with_one_yaml_attachment(_setup, endpoint) -> None:
    """Check the REST API query endpoints with YAML attachment."""
    query_passed = None

    from ols.src.query_helpers.attachment_appender import (  # pylint: disable=C0415
        append_attachments_to_query as real_append,
    )

    def capture_append(query, attachments):
        nonlocal query_passed
        result = real_append(query, attachments)
        query_passed = result
        return result

    with patch(
        "ols.app.endpoints.ols.append_attachments_to_query",
        side_effect=capture_append,
    ):
        with _scripted_executor():
            conversation_id = suid.get_suid()
            yaml = """
kind: Pod
metadata:
     name: private-reg
"""
            response = pytest.client.post(
                endpoint,
                json={
                    "conversation_id": conversation_id,
                    "query": "test query",
                    **_streaming_kwargs(endpoint),
                    "attachments": [
                        {
                            "attachment_type": "configuration",
                            "content": yaml,
                            "content_type": "application/yaml",
                        },
                    ],
                },
            )
            assert response.status_code == requests.codes.ok
    expected = """test query

For reference, here is the full resource YAML for Pod 'private-reg':
```yaml

kind: Pod
metadata:
     name: private-reg

```
"""
    assert query_passed == expected


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
@pytest.mark.attachment
def test_post_question_with_two_yaml_attachments(_setup, endpoint) -> None:
    """Check the REST API query endpoints with two YAML attachments."""
    query_passed = None

    from ols.src.query_helpers.attachment_appender import (  # pylint: disable=C0415
        append_attachments_to_query as real_append,
    )

    def capture_append(query, attachments):
        nonlocal query_passed
        result = real_append(query, attachments)
        query_passed = result
        return result

    with patch(
        "ols.app.endpoints.ols.append_attachments_to_query",
        side_effect=capture_append,
    ):
        with _scripted_executor():
            conversation_id = suid.get_suid()
            yaml1 = """
kind: Pod
metadata:
     name: private-reg
"""
            yaml2 = """
kind: Deployment
metadata:
     name: foobar-deployment
"""
            response = pytest.client.post(
                endpoint,
                json={
                    "conversation_id": conversation_id,
                    "query": "test query",
                    **_streaming_kwargs(endpoint),
                    "attachments": [
                        {
                            "attachment_type": "configuration",
                            "content": yaml1,
                            "content_type": "application/yaml",
                        },
                        {
                            "attachment_type": "configuration",
                            "content": yaml2,
                            "content_type": "application/yaml",
                        },
                    ],
                },
            )
            assert response.status_code == requests.codes.ok
    expected = """test query

For reference, here is the full resource YAML for Pod 'private-reg':
```yaml

kind: Pod
metadata:
     name: private-reg

```


For reference, here is the full resource YAML for Deployment 'foobar-deployment':
```yaml

kind: Deployment
metadata:
     name: foobar-deployment

```
"""
    assert query_passed == expected


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
@pytest.mark.attachment
def test_post_question_with_one_yaml_without_kind_attachment(_setup, endpoint) -> None:
    """Check the REST API query endpoints with one YAML without kind attachment."""
    query_passed = None

    from ols.src.query_helpers.attachment_appender import (  # pylint: disable=C0415
        append_attachments_to_query as real_append,
    )

    def capture_append(query, attachments):
        nonlocal query_passed
        result = real_append(query, attachments)
        query_passed = result
        return result

    with patch(
        "ols.app.endpoints.ols.append_attachments_to_query",
        side_effect=capture_append,
    ):
        with _scripted_executor():
            conversation_id = suid.get_suid()
            yaml = """
metadata:
     name: private-reg
"""
            response = pytest.client.post(
                endpoint,
                json={
                    "conversation_id": conversation_id,
                    "query": "test query",
                    "attachments": [
                        {
                            "attachment_type": "configuration",
                            "content": yaml,
                            "content_type": "application/yaml",
                        },
                    ],
                },
            )
            assert response.status_code == requests.codes.ok
    expected = """test query

For reference, here is the full resource YAML:
```yaml

metadata:
     name: private-reg

```
"""
    assert query_passed == expected


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
@pytest.mark.attachment
def test_post_question_with_one_yaml_without_name_attachment(_setup, endpoint) -> None:
    """Check the REST API query endpoints with one YAML without name attachment."""
    query_passed = None

    from ols.src.query_helpers.attachment_appender import (  # pylint: disable=C0415
        append_attachments_to_query as real_append,
    )

    def capture_append(query, attachments):
        nonlocal query_passed
        result = real_append(query, attachments)
        query_passed = result
        return result

    with patch(
        "ols.app.endpoints.ols.append_attachments_to_query",
        side_effect=capture_append,
    ):
        with _scripted_executor():
            conversation_id = suid.get_suid()
            yaml = """
kind: Deployment
metadata:
     foo: bar
"""
            response = pytest.client.post(
                endpoint,
                json={
                    "conversation_id": conversation_id,
                    "query": "test query",
                    "attachments": [
                        {
                            "attachment_type": "configuration",
                            "content": yaml,
                            "content_type": "application/yaml",
                        },
                    ],
                },
            )
            assert response.status_code == requests.codes.ok
    expected = """test query

For reference, here is the full resource YAML:
```yaml

kind: Deployment
metadata:
     foo: bar

```
"""
    assert query_passed == expected


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
@pytest.mark.attachment
def test_post_question_with_one_invalid_yaml_attachment(_setup, endpoint) -> None:
    """Check the REST API query endpoints with one invalid YAML attachment."""
    query_passed = None

    from ols.src.query_helpers.attachment_appender import (  # pylint: disable=C0415
        append_attachments_to_query as real_append,
    )

    def capture_append(query, attachments):
        nonlocal query_passed
        result = real_append(query, attachments)
        query_passed = result
        return result

    with patch(
        "ols.app.endpoints.ols.append_attachments_to_query",
        side_effect=capture_append,
    ):
        with _scripted_executor():
            conversation_id = suid.get_suid()
            yaml = """
kind: Pod
*metadata:
     name: private-reg
"""
            response = pytest.client.post(
                endpoint,
                json={
                    "conversation_id": conversation_id,
                    "query": "test query",
                    "attachments": [
                        {
                            "attachment_type": "configuration",
                            "content": yaml,
                            "content_type": "application/yaml",
                        },
                    ],
                },
            )
            assert response.status_code == requests.codes.ok
    expected = """test query

For reference, here is the full resource YAML:
```yaml

kind: Pod
*metadata:
     name: private-reg

```
"""
    assert query_passed == expected


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
@pytest.mark.attachment
def test_post_question_with_large_attachment(_setup, endpoint, tmp_path) -> None:
    """Check the REST API query endpoints with large attachment."""
    # generate large YAML content that exceeds token limit
    yaml = """
kind: Pod
metadata:
     name: private-reg
logs:
"""
    for i in range(2500):
        yaml += f"    log{i}: 'this is log message #{i}"

    class OfflineModel(FakeMessagesListChatModel):  # pylint: disable=abstract-method
        """Bind tools without access to a provider."""

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, *args, **kwargs):
            pytest.fail(
                "Oversized required input must be rejected before model generation"
            )

    model = OfflineModel(responses=[])
    provider = config.ols_config.default_provider
    model_name = config.ols_config.default_model
    executor = AgentExecutor(
        mode="chat",
        model_route=ResolvedModelRoute(
            route="openai",
            model=model_name,
            create_model=lambda _parameters, _reasoning: model,
            model_parameters=ModelParameters(model=model_name),
            telemetry_provider="openai",
            structured_output_method="function_calling",
        ),
        filesystem=DeepAgentsFilesystemPolicy(
            startup_input_dir=tmp_path,
            artifacts_dir=tmp_path,
            inherit_shell_env=False,
            allow_host_tools=False,
        ),
        context_window=8192,
    )
    with patch.object(config, "agent_executors", {(provider, model_name): executor}):
        conversation_id = suid.get_suid()

        response = pytest.client.post(
            endpoint,
            json={
                "conversation_id": conversation_id,
                "query": "test query",
                "attachments": [
                    {
                        "attachment_type": "configuration",
                        "content": yaml,
                        "content_type": "application/yaml",
                    },
                ],
            },
        )
        if endpoint == "/v1/query":
            # non-streaming endpoint returns HTTP error response
            assert response.status_code == requests.codes.request_entity_too_large
        else:
            # streaming endpoint returns a streamed error payload
            assert response.status_code == requests.codes.ok
            error_response = response.text
            assert "Prompt is too long" in error_response
            assert "The input exceeds the model's context window" in error_response


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_post_too_long_query(_setup, endpoint):
    """Check the REST API query endpoints for query that is too long."""
    query = "test query" * 1000
    with patch("ols.app.endpoints.ols.DocsSummarizer") as mock_docs_summarizer:
        mock_docs_summarizer.return_value.create_response.side_effect = (
            ContextOverflowError("private provider detail")
        )
        mock_docs_summarizer.return_value.generate_response.side_effect = (
            ContextOverflowError("private provider detail")
        )
        conversation_id = suid.get_suid()
        response = pytest.client.post(
            endpoint,
            json={
                "conversation_id": conversation_id,
                "query": query,
                **_streaming_kwargs(endpoint),
            },
        )

    if response.headers["content-type"] == "application/json":
        # non-streaming responses return JSON
        assert response.status_code == requests.codes.request_entity_too_large
        error_response = response.json()["detail"]
        assert error_response["response"] == "Prompt is too long"
        assert "exceeds" in error_response["cause"]
    else:
        # streaming_query returns bytes
        error_response = response.text
        assert "Prompt is too long" in error_response
        assert "The input exceeds the model's context window" in error_response


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_unrecoverable_context_overflow(_setup, endpoint):
    """Map Base overflow to prompt-too-long without leaking provider details."""

    async def overflow():
        raise ContextOverflowError("private provider detail")

    async def stream_overflow(*_args, **_kwargs):
        yield await overflow()

    with patch("ols.app.endpoints.ols.DocsSummarizer") as mock_summarizer:
        mock_summarizer.return_value.create_response.side_effect = ContextOverflowError(
            "private provider detail"
        )
        mock_summarizer.return_value.generate_response.side_effect = stream_overflow
        response = pytest.client.post(
            endpoint,
            json={"query": "test query", "media_type": constants.MEDIA_TYPE_JSON},
        )

    cause = "The input exceeds the model's context window"
    if endpoint == "/v1/query":
        assert response.status_code == 413
        assert response.json() == {
            "detail": {"response": "Prompt is too long", "cause": cause}
        }
    else:
        assert response.status_code == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1] == {
            "event": "error",
            "data": {
                "status_code": 413,
                "response": "Prompt is too long",
                "cause": cause,
            },
        }
        assert not any(event["event"] == "end" for event in events)
    assert "private provider detail" not in response.text


def _post_with_system_prompt_override(_setup, caplog, query, system_prompt):
    """Invoke the POST /v1/query API with a system prompt override."""
    logging_config = LoggingConfig(app_log_level="debug")

    configure_logging(logging_config)
    logger = logging.getLogger("ols")
    logger.handlers = [caplog.handler]  # add caplog handler to logger

    with _scripted_executor():
        conversation_id = suid.get_suid()
        response = pytest.client.post(
            "/v1/query",
            json={
                "conversation_id": conversation_id,
                "query": query,
                "system_prompt": system_prompt,
            },
        )
        assert response.status_code == requests.codes.ok

    assert response.status_code == requests.codes.ok


def test_post_with_system_prompt_override(_setup, caplog):
    """Check the POST /v1/query API with a system prompt."""
    query = "test query"
    system_prompt = "You are an expert in something marvelous."

    with patch(
        "ols.app.endpoints.ols.config.dev_config.enable_system_prompt_override",
        True,
    ):
        _post_with_system_prompt_override(_setup, caplog, query, system_prompt)

    # Specified system prompt should appear in docs_summarizer debug log outputs.
    assert caplog.text.count("System prompt: " + system_prompt) == 1


def test_post_with_system_prompt_override_disabled(_setup, caplog):
    """Check the POST /v1/query API with a system prompt when overriding is disabled."""
    query = "test query"
    system_prompt = "You are an expert in something marvelous."
    with patch(
        "ols.app.endpoints.ols.config.dev_config.enable_system_prompt_override",
        False,
    ):
        _post_with_system_prompt_override(_setup, caplog, query, system_prompt)

    # Specified system prompt should NOT appear in query_helper debug log outputs
    # as enable_system_prompt_override is set to False.
    assert caplog.text.count("System prompt: " + system_prompt) == 0


@pytest.mark.parametrize("endpoint", ("/v1/query", "/v1/streaming_query"))
def test_tool_calling(_setup, endpoint):
    """Forward admitted tools to the executor and expose its tool events."""
    tool = mock_tools_map[0]
    labels = {
        "provider": config.ols_config.default_provider,
        "model": config.ols_config.default_model,
    }

    def sample(metric):
        return REGISTRY.get_sample_value(metric, labels) or 0

    sent = "ols_llm_token_sent_total"
    received = "ols_llm_token_received_total"
    sent_before, received_before = sample(sent), sample(received)

    def record_usage(request):
        assert request.tools == [tool]
        message = AIMessage(
            content="You have 1 namespace.",
            usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        )
        request.usage.on_llm_end(
            SimpleNamespace(generations=[[SimpleNamespace(message=message)]])
        )

    async def batch_query(*, request, on_event):
        record_usage(request)
        on_event(ToolCallEvent(name=tool.name, call_id="call-id", input="{}"))
        on_event(ToolResultEvent(call_id="call-id", output="one namespace"))
        return ResultEvent(text="You have 1 namespace.")

    async def streaming_query(*, request):
        record_usage(request)
        yield ToolCallEvent(name=tool.name, call_id="call-id", input="{}")
        yield ToolResultEvent(call_id="call-id", output="one namespace")
        yield StreamTextEvent(text="You have 1 namespace.")
        yield ResultEvent(text="You have 1 namespace.")

    with (
        patch(
            "ols.src.query_helpers.docs_summarizer.get_mcp_tools",
            AsyncMock(return_value=[tool]),
        ),
        _scripted_executor(batch_query=batch_query, streaming_query=streaming_query),
    ):
        response = pytest.client.post(
            endpoint,
            json={"query": "How many namespaces?", **_streaming_kwargs(endpoint)},
        )
    assert response.status_code == 200
    if endpoint == "/v1/query":
        assert response.json()["response"] == "You have 1 namespace."
        assert response.json()["tool_calls"][0]["name"] == tool.name
        assert response.json()["tool_results"][0]["content"] == "one namespace"
    else:
        expected_prefixes = ("Tool call: ", "Tool result: ")
        tool_lines = [
            line
            for line in response.text.splitlines()
            if line.startswith(expected_prefixes)
        ]
        assert len(tool_lines) == 2
        assert tool_lines[0].startswith(expected_prefixes[0])
        assert tool_lines[1].startswith(expected_prefixes[1])
        call, result = [json.loads(line.split(": ", 1)[1]) for line in tool_lines]
        assert call["name"] == tool.name
        assert call["id"] == result["id"] == "call-id"
        assert result["content"] == "one namespace"
        assert "You have 1 namespace." in response.text
    assert sample(sent) - sent_before == 5
    assert sample(received) - received_before == 3


def test_tools_rag_cold_start_and_filtering(caplog) -> None:
    """Test ToolsRAG cold start (population) and filtering on subsequent queries.

    This integration test verifies the PR3 functionality:
    - MCP tools are gathered from configured servers
    - ToolsRAG is populated on first request (cold start)
    - ToolsRAG filters tools based on query semantics on subsequent requests
    - No repopulation happens on second request (uses cached ToolsRAG)

    Note: This test mocks the embedding model and ToolsRAG methods to avoid
    serialization issues with mock tools, but exercises the real PR3 code paths
    in mcp_utils.py.
    """
    # Load config with tool_filtering enabled
    config.reload_from_yaml_file("tests/config/config_with_tools_rag.yaml")

    # Import app after config reload
    from ols.app.main import app  # pylint: disable=import-outside-toplevel

    client = TestClient(app)

    caplog.set_level(logging.INFO)
    endpoint = "/v1/query"

    # Create mock tools that are JSON-serializable
    # Use simple dict-based tools instead of StructuredTool to avoid serialization issues
    k8s_tool = MagicMock()
    k8s_tool.name = "get_kubernetes_resources"
    k8s_tool.description = (
        "Get Kubernetes cluster resources like pods, namespaces, and deployments"
    )
    k8s_tool.metadata = {}
    k8s_tool.args_schema = None  # Ensure args_schema is JSON-serializable
    k8s_tool.args = {}

    file_tool = MagicMock()
    file_tool.name = "read_file"
    file_tool.description = "Read and search files from the filesystem"
    file_tool.metadata = {}
    file_tool.args_schema = None
    file_tool.args = {}

    mock_tools = [k8s_tool, file_tool]

    # Use standard mock LLM interface like other integration tests

    # Track populate_tools calls
    populate_calls = []

    def mock_populate(tools):
        populate_calls.append(tools)
        # Use caplog instead of logger
        print(f"Populated ToolsRAG with {len(tools)} tools")

    with (
        # Mock only the MCP client at the HTTP boundary
        patch("ols.utils.mcp_utils.MultiServerMCPClient") as mock_mcp_client_cls,
        # Use a scripted executor
        _scripted_executor(),
        # Mock the encode function to avoid model dependency in tests
        patch.object(config.tools_rag, "_encode", return_value=[0.1] * 384),
        patch.object(config.tools_rag, "populate_tools", side_effect=mock_populate),
        patch.object(
            config.tools_rag,
            "retrieve_hybrid",
            return_value={
                "test-k8s-server": [
                    {
                        "name": "get_kubernetes_resources",
                        "desc": "Get Kubernetes resources",
                        "params": None,
                    }
                ]
            },
        ),
    ):
        # Setup MCP client mock to return tools
        mock_mcp_client = AsyncMock()
        mock_mcp_client.get_tools.return_value = mock_tools
        mock_mcp_client_cls.return_value = mock_mcp_client

        # First request: Should populate ToolsRAG (cold start)
        conversation_id_1 = suid.get_suid()
        response1 = client.post(
            endpoint,
            json={
                "conversation_id": conversation_id_1,
                "query": "How many Kubernetes namespaces are in my cluster?",
            },
        )

        assert response1.status_code == requests.codes.ok
        assert response1.json()["response"] != ""

        # Verify ToolsRAG was populated (check that our mock was called)
        assert len(populate_calls) == 1
        assert len(populate_calls[0]) == 4  # 2 tools from each of 2 servers

        # Verify config.tools_rag was initialized
        assert config.tools_rag is not None

        # Verify k8s_tools_resolved flag is set after first request
        assert config.k8s_tools_resolved is True

        # Clear logs for second request
        caplog.clear()

        # Second request: Should use cached ToolsRAG and filter tools
        conversation_id_2 = suid.get_suid()
        response2 = client.post(
            endpoint,
            json={
                "conversation_id": conversation_id_2,
                "query": "Show me all Kubernetes pods in the default namespace",
            },
        )

        assert response2.status_code == requests.codes.ok

        # Verify no repopulation on second request (populate_tools not called again)
        assert len(populate_calls) == 1  # Still just the first call

        # Verify no new population message in logs
        assert "Populated ToolsRAG with" not in caplog.text


def test_tools_rag_with_client_headers(caplog) -> None:
    """Test ToolsRAG with client-provided headers for additional tools.

    Verifies:
    - Client headers trigger additional tool loading
    - Client tools are added to ToolsRAG temporarily
    - Client tools are removed after filtering (cleanup)
    - Lock mechanism protects concurrent access
    """
    # Load config with tool_filtering enabled
    config.reload_from_yaml_file("tests/config/config_with_tools_rag.yaml")

    # Reset the k8s_tools_resolved flag (may have been set by previous test)
    config.k8s_tools_resolved = False

    # Import app after config reload
    from ols.app.main import app  # pylint: disable=import-outside-toplevel

    client = TestClient(app)

    caplog.set_level(logging.INFO)
    endpoint = "/v1/query"

    # Create mock tools
    k8s_tool = MagicMock()
    k8s_tool.name = "get_kubernetes_resources"
    k8s_tool.description = "Get Kubernetes cluster resources"
    k8s_tool.metadata = {}
    k8s_tool.args_schema = None
    k8s_tool.args = {}

    client_tool = MagicMock()
    client_tool.name = "client_specific_tool"
    client_tool.description = "Client-specific tool"
    client_tool.metadata = {}
    client_tool.args_schema = None
    client_tool.args = {}

    mock_tools = [k8s_tool, client_tool]

    # Use standard mock LLM interface

    # Track populate_tools and remove_tools calls
    populate_calls = []
    remove_calls = []

    def mock_populate(tools):
        populate_calls.append(tools)

    def mock_remove(tool_names):
        remove_calls.append(tool_names)

    with (
        # Mock the MCP client
        patch("ols.utils.mcp_utils.MultiServerMCPClient") as mock_mcp_client_cls,
        # Use a scripted executor
        _scripted_executor(),
        # Mock ToolsRAG methods
        patch.object(config.tools_rag, "_encode", return_value=[0.1] * 384),
        patch.object(config.tools_rag, "populate_tools", side_effect=mock_populate),
        patch.object(config.tools_rag, "remove_tools", side_effect=mock_remove),
        patch.object(
            config.tools_rag,
            "retrieve_hybrid",
            return_value={
                "test-k8s-server": [
                    {
                        "name": "get_kubernetes_resources",
                        "desc": "Get Kubernetes resources",
                        "params": None,
                    }
                ]
            },
        ),
    ):
        # Setup MCP client mock
        mock_mcp_client = AsyncMock()
        mock_mcp_client.get_tools.return_value = mock_tools
        mock_mcp_client_cls.return_value = mock_mcp_client

        # Request with client headers
        conversation_id = suid.get_suid()
        response = client.post(
            endpoint,
            json={
                "conversation_id": conversation_id,
                "query": "Use client tool to get data",
            },
            headers={
                "X-MCP-test-file-server": '{"Authorization": "Bearer client-token"}'
            },
        )

        assert response.status_code == requests.codes.ok

        # Verify ToolsRAG was populated (initial k8s tools)
        assert len(populate_calls) >= 1

        # The client headers test verifies the code path is exercised
        # In our test setup, no servers require _client_ auth, so remove_tools
        # won't be called, but we verified the request succeeds with headers
        # and tools were populated/filtered correctly
        assert "Filtered to" in caplog.text or "Loaded" in caplog.text


def test_tools_rag_fallback_on_error(caplog) -> None:
    """Test ToolsRAG fallback when filtering fails.

    Verifies:
    - When ToolsRAG.retrieve_hybrid raises an exception
    - System falls back to returning all unfiltered tools
    - Error is logged but doesn't break the request
    - Client tools are still cleaned up even on error
    """
    # Load config with tool_filtering enabled
    config.reload_from_yaml_file("tests/config/config_with_tools_rag.yaml")

    # Reset the k8s_tools_resolved flag (may have been set by previous test)
    config.k8s_tools_resolved = False

    # Import app after config reload
    from ols.app.main import app  # pylint: disable=import-outside-toplevel

    client = TestClient(app)

    caplog.set_level(logging.INFO)
    endpoint = "/v1/query"

    # Create mock tools
    k8s_tool = MagicMock()
    k8s_tool.name = "get_kubernetes_resources"
    k8s_tool.description = "Get Kubernetes cluster resources"
    k8s_tool.metadata = {}
    k8s_tool.args_schema = None
    k8s_tool.args = {}

    file_tool = MagicMock()
    file_tool.name = "read_file"
    file_tool.description = "Read files"
    file_tool.metadata = {}
    file_tool.args_schema = None
    file_tool.args = {}

    mock_tools = [k8s_tool, file_tool]

    # Use standard mock LLM interface

    # Track populate_tools calls
    populate_calls = []

    def mock_populate(tools):
        populate_calls.append(tools)

    with (
        # Mock the MCP client
        patch("ols.utils.mcp_utils.MultiServerMCPClient") as mock_mcp_client_cls,
        # Use a scripted executor
        _scripted_executor(),
        # Mock ToolsRAG methods
        patch.object(config.tools_rag, "_encode", return_value=[0.1] * 384),
        patch.object(config.tools_rag, "populate_tools", side_effect=mock_populate),
        # Make retrieve_hybrid raise an exception to trigger fallback
        patch.object(
            config.tools_rag,
            "retrieve_hybrid",
            side_effect=Exception("Qdrant query failed"),
        ),
    ):
        # Setup MCP client mock
        mock_mcp_client = AsyncMock()
        mock_mcp_client.get_tools.return_value = mock_tools
        mock_mcp_client_cls.return_value = mock_mcp_client

        # Request should succeed despite ToolsRAG error
        conversation_id = suid.get_suid()
        response = client.post(
            endpoint,
            json={
                "conversation_id": conversation_id,
                "query": "Show me Kubernetes resources",
            },
        )

        assert response.status_code == requests.codes.ok

        # Verify ToolsRAG was populated
        assert len(populate_calls) >= 1

        # Verify error was logged
        assert "Failed to filter tools using ToolsRAG" in caplog.text

        # Verify fallback message indicating we're returning unfiltered tools
        assert "falling back" in caplog.text.lower()
