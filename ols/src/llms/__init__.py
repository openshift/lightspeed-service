"""Interface to LLMs."""

from importlib import import_module
from pkgutil import iter_modules

from ols.core import providers


def import_providers() -> None:
    """Import provider modules to register their adapters."""
    for module in iter_modules(providers.__path__, prefix=f"{providers.__name__}."):
        import_module(module.name)


import_providers()
