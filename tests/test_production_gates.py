from __future__ import annotations

import pytest


def test_tests_cannot_reach_the_production_database():
    from persistence import db

    with pytest.raises(RuntimeError, match="blocked by tests/conftest.py"), db.connect():
        pass


def test_tests_cannot_build_a_real_llm_client():
    from triggers import harvest
    from triggers.interactive_discovery.drafting import nodes as drafting_nodes
    from triggers.interactive_discovery.query import nodes

    for module in (harvest, nodes, drafting_nodes):
        with pytest.raises(RuntimeError, match="blocked by tests/conftest.py"):
            module.build_llm_client()


def test_tests_cannot_build_a_real_slack_client():
    from delivery import send

    with pytest.raises(RuntimeError, match="blocked by tests/conftest.py"):
        send.build_client()


def test_tests_cannot_open_the_production_checkpointer():
    from triggers.interactive_discovery import runner

    with pytest.raises(RuntimeError, match="blocked by tests/conftest.py"), runner.open_saver():
        pass
    with pytest.raises(RuntimeError, match="blocked by tests/conftest.py"):
        runner.setup_checkpointer()
