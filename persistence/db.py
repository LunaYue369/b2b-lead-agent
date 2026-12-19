"""Connects to Postgres. Two connection strings: pooled for the application, direct for migrations and the
checkpointer.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
from collections.abc import Iterator

import psycopg

ENV_PATH = pathlib.Path(__file__).resolve().parent.parent / ".env"

POOLED_VAR = "DATABASE_URL"
DIRECT_VAR = "DATABASE_URL_DIRECT"


def _load_env_file() -> dict[str, str]:
    if not ENV_PATH.exists():
        return {}

    out: dict[str, str] = {}
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip()
    return out


def connection_url(*, direct: bool = False) -> str:
    """Return one of the two connection strings."""
    var = DIRECT_VAR if direct else POOLED_VAR
    url = os.environ.get(var) or _load_env_file().get(var)
    if not url:
        raise RuntimeError(
            f"{var} is not set, neither in the environment nor in {ENV_PATH.name}. "
            f"It is the {'direct' if direct else 'pooled'} Postgres connection string "
            f"(connection pooling {'off' if direct else 'on'})."
        )
    return url


@contextlib.contextmanager
def connect(*, direct: bool = False, autocommit: bool = False) -> Iterator[psycopg.Connection]:
    """Open a connection that closes itself after use."""
    conn = psycopg.connect(connection_url(direct=direct), autocommit=autocommit)
    try:
        yield conn
        if not autocommit:
            conn.commit()
    except Exception:
        if not autocommit:
            conn.rollback()
        raise
    finally:
        conn.close()
