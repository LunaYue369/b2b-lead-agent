from __future__ import annotations

import pytest

from adapters import apify, website
from delivery import send
from persistence import db
from triggers import harvest
from triggers.interactive_discovery.drafting import nodes as drafting_nodes
from triggers.interactive_discovery.query import nodes

_LLM_CLIENT_SITES = (
    (harvest, "build_llm_client"),
    (nodes, "build_llm_client"),
    (drafting_nodes, "build_llm_client"),
)


@pytest.fixture
def allow_real_db():
    return True


@pytest.fixture
def allow_real_llm():
    return True


@pytest.fixture
def allow_real_slack():
    return True


@pytest.fixture
def allow_real_web():
    return True


@pytest.fixture(autouse=True)
def _no_production_access(monkeypatch, request):
    if "allow_real_db" not in request.fixturenames:

        def no_db(*args, **kwargs):
            raise RuntimeError(
                "A test tried to connect to the production database and was blocked by tests/conftest.py. "
                "Use a fake cursor or stub the step that connects; "
                "a test that really needs the database must ask for the allow_real_db fixture."
            )

        monkeypatch.setattr(db, "connect", no_db)
        monkeypatch.setattr(db, "connection_url", no_db)

    if "allow_real_llm" not in request.fixturenames:

        def no_llm(*args, **kwargs):
            raise RuntimeError(
                "A test tried to build a real OpenAI client and was blocked by tests/conftest.py. "
                "Pass a fake client that answers from a script (see tests/test_intent.py) "
                "or stub the node that calls the model; "
                "a test that really needs the model must ask for the allow_real_llm fixture."
            )

        for module, name in _LLM_CLIENT_SITES:
            monkeypatch.setattr(module, name, no_llm)

    if "allow_real_slack" not in request.fixturenames:

        def no_slack(*args, **kwargs):
            raise RuntimeError(
                "A test tried to build a real Slack client and was blocked by tests/conftest.py. "
                "Pass a recording fake client (see tests/test_send.py) "
                "or stub the node that sends (see _stub_deliver in tests/test_interactive_graph.py); "
                "a test that really needs Slack must ask for the allow_real_slack fixture."
            )

        monkeypatch.setattr(send, "build_client", no_slack)

    if "allow_real_web" not in request.fixturenames:

        def no_web(*args, **kwargs):
            raise RuntimeError(
                "A test tried to call a contact actor or fetch a real website and was blocked by "
                "tests/conftest.py. "
                "For actors, feed the recorded samples in tests/fixtures/ to the translation code; "
                "for websites, replace website.httpx.get with a fake (see tests/test_contact_adapters.py); "
                "a test that really needs the network must ask for the allow_real_web fixture."
            )

        monkeypatch.setattr(apify, "run_actor", no_web)
        monkeypatch.setattr(website.httpx, "get", no_web)
