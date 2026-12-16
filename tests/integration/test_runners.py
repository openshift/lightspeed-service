"""Integration tests for runners."""

import socket
import ssl
import threading
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest
import uvicorn

from ols import config, constants
from ols.runners.quota_scheduler import start_quota_scheduler
from ols.runners.uvicorn import start_uvicorn
from ols.utils.ssl import split_ciphers

MINIMAL_CONFIG_FILE = "tests/config/valid_config.yaml"
CORRECT_CONFIG_FILE = "tests/config/config_for_integration_tests.yaml"
QUOTA_LIMITERS_CONFIG_FILE = (
    "tests/config/config_for_integration_tests_quota_limiters.yaml"
)


def _run_start_uvicorn_and_assert(
    *,
    host: str,
    port: int,
    ssl_keyfile,
    ssl_certfile,
    ssl_keyfile_password,
    ssl_ciphers: str,
    min_tls_version,
    access_log: bool,
    expected_ciphersuites=None,
) -> None:
    """Call start_uvicorn with mocked uvicorn internals and assert expectations."""
    fake_uvicorn_config = SimpleNamespace(
        ssl=SimpleNamespace(minimum_version=None, set_ciphersuites=Mock()),
        loaded=False,
    )
    fake_uvicorn_config.load = Mock(
        side_effect=lambda: setattr(fake_uvicorn_config, "loaded", True)
    )
    fake_server = SimpleNamespace(run=Mock())

    with (
        patch("ols.runners.uvicorn.socket.has_dualstack_ipv6", return_value=True),
        patch("ols.runners.uvicorn.uvicorn.Config") as mocked_config,
        patch("ols.runners.uvicorn.uvicorn.Server") as mocked_server,
        patch("ols.runners.uvicorn._bind_dual_stack_socket") as mocked_bind,
    ):
        mocked_config.return_value = fake_uvicorn_config
        mocked_server.return_value = fake_server
        start_uvicorn(config)

        mocked_config.assert_called_once_with(
            "ols.app.main:app",
            host=host,
            port=port,
            workers=1,
            log_level=30,
            ssl_keyfile=ssl_keyfile,
            ssl_certfile=ssl_certfile,
            ssl_keyfile_password=ssl_keyfile_password,
            ssl_version=ssl.PROTOCOL_TLS_SERVER,
            ssl_ciphers=ssl_ciphers,
            access_log=access_log,
        )
        assert fake_uvicorn_config.loaded is True
        assert fake_uvicorn_config.ssl.minimum_version == min_tls_version
        if expected_ciphersuites is not None and hasattr(
            ssl.SSLContext, "set_ciphersuites"
        ):
            fake_uvicorn_config.ssl.set_ciphersuites.assert_called_once_with(
                expected_ciphersuites
            )
        mocked_server.assert_called_once_with(fake_uvicorn_config)
        fake_server.run.assert_called_once_with(
            sockets=[mocked_bind.return_value] if host == "::" else None
        )


def test_start_uvicorn_minimal_setup():
    """Test the function to start Uvicorn server."""
    config.reload_from_yaml_file(MINIMAL_CONFIG_FILE)
    default_ciphers = split_ciphers(constants.DEFAULT_SSL_CIPHERS)

    _run_start_uvicorn_and_assert(
        host="::",
        port=8080,
        ssl_keyfile=None,
        ssl_certfile=None,
        ssl_keyfile_password=None,
        ssl_ciphers=default_ciphers.tls12 or "DEFAULT",
        expected_ciphersuites=default_ciphers.tls13,
        min_tls_version=None,
        access_log=False,
    )


def test_start_uvicorn_full_setup():
    """Test the function to start Uvicorn server."""
    config.reload_from_yaml_file(CORRECT_CONFIG_FILE)
    custom_ciphers = split_ciphers(
        "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256, TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384"
    )

    _run_start_uvicorn_and_assert(
        host="::",
        port=8080,
        ssl_keyfile="tests/config/key",
        ssl_certfile="tests/config/empty_cert.crt",
        ssl_keyfile_password="* this is password *",  # noqa: S106
        ssl_ciphers=custom_ciphers.tls12 or "DEFAULT",
        expected_ciphersuites=custom_ciphers.tls13,
        min_tls_version=ssl.TLSVersion.TLSv1_3,
        access_log=False,
    )


@pytest.mark.filterwarnings("ignore")
def test_start_quota_scheduler():
    """Test the function to start Quota scheduler."""
    config.reload_from_yaml_file(QUOTA_LIMITERS_CONFIG_FILE)
    with (
        patch("ols.runners.quota_scheduler.sleep", side_effect=Exception()),
        patch("psycopg2.connect"),
    ):
        # just try to enter the endless loop
        start_quota_scheduler(config)


@pytest.mark.skipif(
    not socket.has_dualstack_ipv6(), reason="requires dual-stack loopback"
)
def test_start_uvicorn_dual_stack_listener(monkeypatch):
    """Serve a liveness request on each address family using the same listener."""
    config.reload_from_yaml_file(MINIMAL_CONFIG_FILE)
    config.dev_config.uvicorn_port_number = 0
    config.dev_config.disable_tls = True
    config.dev_config.run_on_localhost = False
    bound = Queue()

    class TestServer(uvicorn.Server):
        """Expose the bound port and server so the test can probe and stop it."""

        def run(self, sockets=None):
            bound.put((self, sockets[0].getsockname()[1]))
            super().run(sockets=sockets)

    monkeypatch.setattr(uvicorn, "Server", TestServer)
    thread = threading.Thread(target=start_uvicorn, args=(config,), daemon=True)
    thread.start()
    server, port = bound.get(timeout=30)
    try:
        assert server.config.port == 0
        with httpx.Client(trust_env=False, timeout=10) as client:
            for host in ("127.0.0.1", "[::1]"):
                response = client.get(f"http://{host}:{port}/liveness")
                assert response.status_code == 200
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()
