from __future__ import annotations

import pytest

from triggers.harvest import load_run_config
from triggers.scheduled_discovery.main import main


def test_the_real_config_file_loads():
    config = load_run_config()
    assert config.max_posts_per_query >= 1
    assert config.seen_days >= 1
    assert 0 <= config.review_score <= 100
    assert config.idle_in_transaction_minutes > 5


def test_a_missing_key_blows_up_instead_of_defaulting(tmp_path):
    path = tmp_path / "discovery.yaml"
    path.write_text("max_posts_per_query: 40\nseen_days: 10\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_run_config(path)


def test_replay_without_no_persist_is_refused():
    with pytest.raises(SystemExit):
        main(["--replay", "data/harvest_2026-08-27_010047.json"])


def test_replay_with_no_persist_gets_past_the_guard(monkeypatch):

    def blow_up():
        raise RuntimeError("got past the gate")

    monkeypatch.setattr("triggers.scheduled_discovery.main.load_selection_config", blow_up)
    with pytest.raises(RuntimeError, match="got past the gate"):
        main(["--replay", "data/harvest_2026-08-27_010047.json", "--no-persist"])


def _assessment(score, icp_fit):
    from models import Assessment, DeterministicScores, LlmAssessment

    return Assessment(
        llm=LlmAssessment(
            icp_fit=icp_fit,
            signal_strength=8,
            seniority=8,
            moq_fit=8,
            analysis="x",
            evidence_quotes=("y",),
        ),
        det=DeterministicScores(recency=4, reachability=2, corroboration=6),
        score=score,
    )


def test_the_annotation_band_leaves_out_category_mismatches(capsys):
    from models import DiscoveryResult, RunStatus
    from triggers.harvest import load_run_config
    from triggers.scheduled_discovery.main import report_result

    result = DiscoveryResult(
        run_id=1,
        status=RunStatus.COMPLETED,
        per_query=(),
        scored={"name:in-range": _assessment(48, 6), "name:off-category": _assessment(48, 0)},
        lead_ids={"name:in-range": 10, "name:off-category": 11},
        discarded={},
        warnings=(),
    )
    report_result(result, run_config=load_run_config(), qualified_score=60)

    printed = capsys.readouterr().out
    assert "review band (40-60) 1" in printed
    assert "name:off-category" in printed
    marked = [line for line in printed.splitlines() if "REVW" in line and "lead=" in line]
    assert len(marked) == 1
    assert "name:in-range" in marked[0]


def test_main_finds_contacts_before_pushing_and_does_not_let_it_block_the_push():
    import ast
    import pathlib

    source = pathlib.Path(__file__).resolve().parent.parent / "triggers" / "scheduled_discovery" / "main.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")

    def calls(name):
        return [
            n
            for n in ast.walk(main)
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == name
        ]

    find, push = calls("find_contacts_for_run"), calls("push_digest")
    assert len(find) == 1 and len(push) == 1
    assert find[0].lineno < push[0].lineno

    guarded = [
        t
        for t in ast.walk(main)
        if isinstance(t, ast.Try) and t.handlers and any(n is find[0] for s in t.body for n in ast.walk(s))
    ]
    assert guarded, "find_contacts_for_run is not wrapped in a try"
