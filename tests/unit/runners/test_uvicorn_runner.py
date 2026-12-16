"""Unit tests for runners."""

import errno
import ssl as stdlib_ssl
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from ols import constants
from ols.app.models.config import Config, TLSSecurityProfile
from ols.runners.uvicorn import start_uvicorn
from ols.utils import tls
from ols.utils.ssl import split_ciphers


@pytest.fixture
def default_config():
    """Fixture providing default configuration."""
    return Config(
        {
            "llm_providers": [],
            "ols_config": {
                "default_provider": "test_default_provider",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "logging_config": {
                    "app_log_level": "error",
                },
                "authentication_config": {"module": "foo"},
            },
            "dev_config": {"disable_tls": "true"},
        }
    )


def _assert_start_uvicorn(
    config: Config,
    *,
    host: str,
    port: int,
    min_tls_version,
    ssl_ciphers,
    expected_ciphersuites=None,
) -> None:
    """Assert the Uvicorn runner configures and starts the server."""
    fake_ssl_context = SimpleNamespace(
        minimum_version=None,
        set_ciphersuites=Mock(),
    )
    fake_uvicorn_config = SimpleNamespace(
        ssl=fake_ssl_context,
        loaded=False,
    )
    fake_uvicorn_config.load = Mock(
        side_effect=lambda: setattr(fake_uvicorn_config, "loaded", True)
    )
    fake_server = SimpleNamespace(run=Mock())

    with (
        patch(
            "ols.runners.uvicorn.socket.has_dualstack_ipv6", return_value=host == "::"
        ),
        patch("ols.runners.uvicorn.uvicorn.Config") as mocked_config,
        patch("ols.runners.uvicorn.uvicorn.Server") as mocked_server,
        patch("ols.runners.uvicorn._bind_dual_stack_socket") as mocked_bind,
    ):
        mocked_config.return_value = fake_uvicorn_config
        mocked_server.return_value = fake_server
        start_uvicorn(config)

        if host == "::":
            mocked_bind.assert_called_once_with(port)
        else:
            mocked_bind.assert_not_called()

        mocked_config.assert_called_once_with(
            "ols.app.main:app",
            host=host,
            port=port,
            workers=1,
            log_level=30,
            ssl_keyfile=None,
            ssl_certfile=None,
            ssl_keyfile_password=None,
            ssl_version=constants.DEFAULT_SSL_VERSION,
            ssl_ciphers=ssl_ciphers,
            access_log=False,
        )
        assert fake_uvicorn_config.loaded is True
        assert fake_ssl_context.minimum_version == min_tls_version

        if expected_ciphersuites is not None:
            fake_ssl_context.set_ciphersuites.assert_called_once_with(
                expected_ciphersuites
            )
        else:
            fake_ssl_context.set_ciphersuites.assert_not_called()

        mocked_server.assert_called_once_with(fake_uvicorn_config)
        fake_server.run.assert_called_once_with(
            sockets=[mocked_bind.return_value] if host == "::" else None
        )


def test_start_uvicorn(default_config):
    """Test the function to start Uvicorn server."""
    default_ciphers = split_ciphers(constants.DEFAULT_SSL_CIPHERS)
    _assert_start_uvicorn(
        default_config,
        host="::",
        port=8080,
        min_tls_version=None,
        ssl_ciphers=default_ciphers.tls12 or "DEFAULT",
        expected_ciphersuites=default_ciphers.tls13,
    )


def test_start_uvicorn_without_dual_stack(default_config):
    """Use Uvicorn's IPv4 host binding when dual-stack sockets are unavailable."""
    ciphers = split_ciphers(constants.DEFAULT_SSL_CIPHERS)
    _assert_start_uvicorn(
        default_config,
        host="0.0.0.0",  # noqa: S104
        port=8080,
        min_tls_version=None,
        ssl_ciphers=ciphers.tls12 or "DEFAULT",
        expected_ciphersuites=ciphers.tls13,
    )


def test_start_uvicorn_does_not_retry_an_occupied_port(default_config):
    """A port conflict is not an IPv6 capability failure."""
    with (
        patch("ols.runners.uvicorn.socket.has_dualstack_ipv6", return_value=True),
        patch("ols.runners.uvicorn.uvicorn.Config"),
        patch("ols.runners.uvicorn.uvicorn.Server") as server,
        patch(
            "ols.runners.uvicorn._bind_dual_stack_socket",
            side_effect=OSError(errno.EADDRINUSE, "address in use"),
        ),
        pytest.raises(OSError) as exc,
    ):
        start_uvicorn(default_config)
    assert exc.value.errno == errno.EADDRINUSE
    server.return_value.run.assert_not_called()


def test_start_uvicorn_with_tls(default_config):
    """Test the function to start Uvicorn server with TLS enabled."""
    default_config.dev_config.disable_tls = False
    default_ciphers = split_ciphers(constants.DEFAULT_SSL_CIPHERS)
    _assert_start_uvicorn(
        default_config,
        host="::",
        port=8443,
        min_tls_version=None,
        ssl_ciphers=default_ciphers.tls12 or "DEFAULT",
        expected_ciphersuites=default_ciphers.tls13,
    )


def test_start_uvicorn_on_localhost(default_config):
    """Test the function to start Uvicorn server."""
    default_config.dev_config.run_on_localhost = True
    default_ciphers = split_ciphers(constants.DEFAULT_SSL_CIPHERS)
    _assert_start_uvicorn(
        default_config,
        host="localhost",
        port=8080,
        min_tls_version=None,
        ssl_ciphers=default_ciphers.tls12 or "DEFAULT",
        expected_ciphersuites=default_ciphers.tls13,
    )


def test_start_uvicorn_on_non_default_port(default_config):
    """Test the function to start Uvicorn server on a non-default port."""
    default_config.dev_config.uvicorn_port_number = 8081
    default_ciphers = split_ciphers(constants.DEFAULT_SSL_CIPHERS)
    _assert_start_uvicorn(
        default_config,
        host="::",
        port=8081,
        min_tls_version=None,
        ssl_ciphers=default_ciphers.tls12 or "DEFAULT",
        expected_ciphersuites=default_ciphers.tls13,
    )


@pytest.mark.parametrize(
    "profile_type,min_tls_version",
    [
        ("IntermediateType", stdlib_ssl.TLSVersion.TLSv1_2),
        ("ModernType", stdlib_ssl.TLSVersion.TLSv1_3),
    ],
)
def test_start_uvicorn_applies_min_tls_version(
    default_config, profile_type, min_tls_version
):
    """Test the function to start Uvicorn server with a TLS security profile."""
    default_config.dev_config.disable_tls = False
    default_config.ols_config.tls_security_profile = TLSSecurityProfile(
        {"type": profile_type}
    )
    cipher_str = tls.ciphers_for_tls_profile(profile_type)
    ciphers = split_ciphers(cipher_str)
    _assert_start_uvicorn(
        default_config,
        host="::",
        port=8443,
        min_tls_version=min_tls_version,
        ssl_ciphers=ciphers.tls12 or "DEFAULT",
        expected_ciphersuites=ciphers.tls13,
    )
