"""Handlers for OLS health REST API endpoints.

These endpoints are used to check if service is live and prepared to accept
requests. Note that these endpoints can be accessed using GET or HEAD HTTP
methods. For HEAD HTTP method, just the HTTP response code is used.
"""

import asyncio
import concurrent.futures
import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, status
from lightspeed_agent_core.execution_types import ProviderQueryOptions, ResultEvent

from ols import config
from ols.app.models.models import (
    LivenessResponse,
    NotAvailableResponse,
    ReadinessResponse,
)

router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)
llm_is_ready_persistent_state: bool = False  # pylint: disable=C0103
llm_is_ready_timestamp = 0  # pylint: disable=C0103

LLM_READINESS_TIMEOUT = 30
# Base counts graph steps, including middleware, not just model calls.
LLM_READINESS_MAX_TURNS = 10


def llm_is_ready() -> bool:
    """Check if the LLM can be loaded and is ready to serve.

    If so, store the success to `llm_is_ready_persistent_state` to cache
    the result for future calls.
    """
    global llm_is_ready_persistent_state, llm_is_ready_timestamp  # pylint: disable=global-statement
    last_called, llm_is_ready_timestamp = llm_is_ready_timestamp, int(time.time())
    if llm_is_ready_persistent_state is True and (
        not config.ols_config.expire_llm_is_ready_persistent_state
        or config.ols_config.expire_llm_is_ready_persistent_state < 0
        or (llm_is_ready_timestamp - last_called)
        < config.ols_config.expire_llm_is_ready_persistent_state
    ):
        return True
    # Reset `llm_is_ready_persistent_state`
    llm_is_ready_persistent_state = False
    try:
        provider = config.ols_config.default_provider
        model = config.ols_config.default_model
        if provider is None or model is None:
            raise ValueError("No default provider and model configured")
        agent = config.get_agent_executor((provider, model))

        async def probe() -> ResultEvent:
            return await agent.batch_query(
                request=ProviderQueryOptions(
                    prompt="Hello there!",
                    system_prompt="Respond with a short greeting.",
                    owner_id="ols-readiness-probe",
                    max_turns=LLM_READINESS_MAX_TURNS,
                    cwd=".",
                )
            )

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(lambda: asyncio.run(probe()))
        try:
            response = future.result(timeout=LLM_READINESS_TIMEOUT)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        if isinstance(response, ResultEvent):
            logger.info("LLM connection checked - LLM is ready")
            llm_is_ready_persistent_state = True
            return True
        raise ValueError("Unexpected response from LLM readiness probe")
    except concurrent.futures.TimeoutError:
        logger.error("LLM readiness check timed out after %ds", LLM_READINESS_TIMEOUT)
        return False
    except Exception as e:
        logger.error("LLM connection check failed with - %s", e)
        return False


def index_is_ready() -> bool:
    """Check if the index is loaded."""
    ref = config.ols_config.reference_content
    if ref is None or not ref.indexes:
        return True
    return config.rag_index is not None


def cache_is_ready() -> bool:
    """Check if the cache is ready."""
    if config.conversation_cache is None:
        return False
    return config.conversation_cache.ready()


get_readiness_responses: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "Service is ready",
        "model": ReadinessResponse,
    },
    503: {
        "description": "Service is not ready",
        "model": NotAvailableResponse,
    },
}


@router.get("/readiness", responses=get_readiness_responses)
def readiness_probe_get_method() -> ReadinessResponse:
    """Ready status of service."""
    if not index_is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "response": "Service is not ready",
                "cause": "Index is not ready",
            },
        )
    if not llm_is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "response": "Service is not ready",
                "cause": "LLM is not ready",
            },
        )
    if not cache_is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "response": "Service is not ready",
                "cause": "Cache is not ready",
            },
        )

    return ReadinessResponse(ready=True, reason="service is ready")


get_liveness_responses: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "Service is alive",
        "model": LivenessResponse,
    },
}


@router.get("/liveness", responses=get_liveness_responses)
def liveness_probe_get_method() -> LivenessResponse:
    """Live status of service."""
    return LivenessResponse(alive=True)
