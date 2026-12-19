"""Provide authenticated OpenShift API access for cluster tests."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

from kubernetes import client, config
from kubernetes.stream import ws_client
from openshift.dynamic import DynamicClient
from websocket import WebSocket

REQUEST_TIMEOUT = 120
_WEBSOCKET_TIMEOUT = ContextVar("websocket_timeout", default=REQUEST_TIMEOUT)


@contextmanager
def websocket_timeout(timeout: int) -> Iterator[None]:
    """Apply the exec timeout to the Kubernetes client's WebSocket handshake."""
    token = _WEBSOCKET_TIMEOUT.set(timeout)
    try:
        yield
    finally:
        _WEBSOCKET_TIMEOUT.reset(token)


class BoundedWebSocket(WebSocket):
    """Supply the connection timeout omitted by Kubernetes' WebSocket factory."""

    def connect(self, url: str, **options: Any) -> None:
        """Bound connection setup without changing process-wide socket defaults."""
        options.setdefault("timeout", _WEBSOCKET_TIMEOUT.get())
        super().connect(url, **options)


class ClusterDynamicClient(DynamicClient):
    """Bound resource and discovery requests with the former CLI timeout."""

    def request(self, method: str, path: str, body: Any = None, **params: Any) -> Any:
        """Supply a default timeout, preserving explicit operation timeouts."""
        if params.get("_request_timeout") is None:
            params["_request_timeout"] = REQUEST_TIMEOUT
        return super().request(method, path, body=body, **params)


@lru_cache(maxsize=1)
def get_client() -> DynamicClient:
    """Load credentials and bound Kubernetes WebSockets in the E2E process."""
    ws_client.WebSocket = BoundedWebSocket
    configuration = client.Configuration()
    if os.getenv("KUBERNETES_SERVICE_HOST") and not os.getenv("KUBECONFIG"):
        config.load_incluster_config(client_configuration=configuration)
    else:
        config.load_kube_config(
            config_file=os.getenv("KUBECONFIG") or None,
            client_configuration=configuration,
        )
    return ClusterDynamicClient(client.ApiClient(configuration))
