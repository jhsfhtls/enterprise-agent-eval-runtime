"""FastAPI REST interface bound to 127.0.0.1:8110 by default."""

from eae_runtime.api.app import DEFAULT_HOST, DEFAULT_PORT, create_app

__all__ = ["DEFAULT_HOST", "DEFAULT_PORT", "create_app"]
