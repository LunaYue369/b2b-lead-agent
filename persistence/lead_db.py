"""leads and lead_evidence: the company side. Every analysed company is kept, qualified or not."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

import psycopg

from models import (
    Assessment,
    Candidate,
    CardEvidence,
    CardSource,
    CompanyCluster,
    CompanyRef,
    DraftEvidence,
    DraftSource,
    LeadHit,
    LeadState,
    LeadStatus,
    LeadType,
    SavedLead,
    TriageVerdict,
    linkedin_company_slug,
    normalize_company_name,
    normalize_domain,
)

_IDENTITY_LOOKUP = ("linkedin_company_id", "linkedin_slug", "domain", "normalized_name")

_IDENTITY_RANK = {"li_id": 0, "li_slug": 1, "domain": 2, "name": 3}

_IDENTITY_SELECT = (
    "select id, identity_kind, identity_value, linkedin_company_id, "
    "linkedin_slug, domain, normalized_name from leads where {column} = %s"
)


@dataclass(frozen=True)
class LeadRow:
    """The identity columns of the leads table."""

    id: int
    identity_kind: str
    identity_value: str
    linkedin_company_id: str | None
    linkedin_slug: str | None
    domain: str | None
    normalized_name: str


def _identity_columns(ref: CompanyRef) -> dict[str, str | None]:
    return {
        "linkedin_company_id": ref.linkedin_company_id,
        "linkedin_slug": linkedin_company_slug(ref.linkedin_url) if ref.linkedin_url else None,
        "domain": normalize_domain(ref.domain) if ref.domain else None,
        "normalized_name": normalize_company_name(ref.name),
    }


def _conflicts_with(row: LeadRow, columns: dict[str, str | None], matched_level: int) -> bool:
    for column in _IDENTITY_LOOKUP[:matched_level]:
        mine = columns[column]
        theirs = getattr(row, column)
        if mine and theirs and mine != theirs:
            return True
    return False


def find_lead(cur: psycopg.Cursor, ref: CompanyRef) -> LeadRow | None:
    """Look a company up by the identity keys, strongest first."""
    columns = _identity_columns(ref)

    for level, column in enumerate(_IDENTITY_LOOKUP):
        value = columns[column]
        if not value:
            continue

        cur.execute(_IDENTITY_SELECT.format(column=column), (value,))

        rows = [LeadRow(*record) for record in cur.fetchall()]

        same = [row for row in rows if not _conflicts_with(row, columns, level)]

        if len(same) == 1:
            return same[0]

        if len(same) > 1:
            own_kind, own_value = ref.identity_key
            mine = [row for row in same if row.identity_kind == own_kind and row.identity_value == own_value]
            return mine[0] if len(mine) == 1 else None

    return None


def upsert_lead(cur: psycopg.Cursor, ref: CompanyRef, *, run_id: int) -> tuple[int, bool]:
    """Make sure the company has exactly one row, and add any identity newly learned."""
    columns = _identity_columns(ref)

    kind, value = ref.identity_key

    row = find_lead(cur, ref)

    if row is None:
        cur.execute(
            """
            insert into leads (identity_kind, identity_value, linkedin_company_id,
                               linkedin_slug, domain, normalized_name, display_name,
                               first_seen_run_id)
            values (%s, %s, %s, %s, %s, %s, %s, %s)
            returning id
            """,
            (
                kind,
                value,
                columns["linkedin_company_id"],
                columns["linkedin_slug"],
                columns["domain"],
                columns["normalized_name"],
                ref.name,
                run_id,
            ),
        )
        return cur.fetchone()[0], True

    upgrading = _IDENTITY_RANK[kind] < _IDENTITY_RANK[row.identity_kind]
    next_kind = kind if upgrading else row.identity_kind
    next_value = value if upgrading else row.identity_value

    cur.execute(
        """
        update leads
           set linkedin_company_id = coalesce(linkedin_company_id, %s),
               linkedin_slug       = coalesce(linkedin_slug, %s),
               domain              = coalesce(domain, %s),
               identity_kind       = %s,
               identity_value      = %s,
               updated_at          = now()
         where id = %s
        """,
        (
            columns["linkedin_company_id"],
            columns["linkedin_slug"],
            columns["domain"],
            next_kind,
            next_value,
            row.id,
        ),
    )
    return row.id, False


def insert_evidence(
    cur: psycopg.Cursor,
    lead_id: int,
    candidates: Iterable[Candidate],
    *,
    signal_ids: dict[str, int],
) -> int:
    """Insert the evidence behind a lead; returns how many rows were new."""
    added = 0
    for candidate in candidates:
        signal_id = signal_ids[candidate.signal.external_id]
        cur.execute(
            """
            insert into lead_evidence (lead_id, signal_id, content_hash, lead_type)
            values (%s, %s, %s, %s)
            on conflict (lead_id, content_hash) do nothing
            """,
            (lead_id, signal_id, candidate.signal.content_hash, candidate.lead_type),
        )
        added += cur.rowcount
    return added


def save_clusters(
    cur: psycopg.Cursor,
    clusters: Sequence[CompanyCluster],
    *,
    run_id: int,
    signal_ids: dict[str, int],
) -> tuple[SavedLead, ...]:
    """Persist merged companies together with their evidence."""
    saved: list[SavedLead] = []
    for cluster in clusters:
        lead_id, created = upsert_lead(cur, cluster.ref, run_id=run_id)
        evidence_rows = insert_evidence(cur, lead_id, cluster.candidates, signal_ids=signal_ids)
        saved.append(SavedLead(lead_id=lead_id, novel=created, evidence_rows=evidence_rows))
    return tuple(saved)


def lead_states(cur: psycopg.Cursor, lead_ids: Sequence[int]) -> dict[int, LeadState]:
    """The current state of these companies: analyse now or not, and the previous verdict."""
    if not lead_ids:
        return {}

    cur.execute(
        """
        select id,
               status = 'excluded'                                   as is_excluded,
               cooldown_until is not null and cooldown_until > now() as still_cooling,
               score,
               cooldown_strikes
          from leads
         where id = any(%s)
        """,
        (list(lead_ids),),
    )

    states: dict[int, LeadState] = {}
    for lead_id, is_excluded, still_cooling, score, strikes in cur.fetchall():
        if is_excluded:
            verdict = TriageVerdict.EXCLUDED
        elif still_cooling:
            verdict = TriageVerdict.COOLING
        else:
            verdict = TriageVerdict.RESEARCHABLE
        states[lead_id] = LeadState(verdict=verdict, previous_score=score, cooldown_strikes=strikes)

    missing = sorted(set(lead_ids) - states.keys())
    if missing:
        raise ValueError(
            f"{len(missing)} of these leads are not in the database: {missing[:5]} "
            f"({len(set(lead_ids))} distinct ids passed in, {len(states)} found)"
        )

    return states


def save_assessment(
    cur: psycopg.Cursor,
    lead_id: int,
    *,
    assessment: Assessment,
    status: LeadStatus,
    cooldown_until: datetime | None,
    strikes: int,
    analyzed_at: datetime,
    run_id: int,
) -> None:
    """Write the scores, the quotes and the cooldown decision back to the lead."""
    cur.execute(
        """
        update leads
           set score               = %s,
               llm_icp_fit         = %s,
               llm_signal_strength = %s,
               llm_seniority       = %s,
               llm_moq_fit         = %s,
               llm_analysis        = %s,
               llm_evidence_quotes = %s,
               llm_evidence_means  = %s,
               det_recency         = %s,
               det_reachability    = %s,
               det_corroboration   = %s,
               status              = case
                                         when status = 'in_draft' then status
                                         else %s
                                     end,
               cooldown_until      = %s,
               cooldown_strikes    = %s,
               last_analyzed_at    = %s,
               last_analyzed_run_id = %s,
               updated_at          = now()
         where id = %s
        """,
        (
            assessment.score,
            assessment.llm.icp_fit,
            assessment.llm.signal_strength,
            assessment.llm.seniority,
            assessment.llm.moq_fit,
            assessment.llm.analysis,
            list(assessment.llm.evidence_quotes),
            assessment.llm.evidence_means,
            assessment.det.recency,
            assessment.det.reachability,
            assessment.det.corroboration,
            status,
            cooldown_until,
            strikes,
            analyzed_at,
            run_id,
            lead_id,
        ),
    )
    if cur.rowcount != 1:
        raise ValueError(f"lead {lead_id} not found when saving its assessment, {cur.rowcount} rows updated")


def card_sources(cur: psycopg.Cursor, run_id: int, *, max_evidence: int = 3) -> dict[int, CardSource]:
    """Fetch all card material for the companies scored in this run."""
    cur.execute(
        """
        select id,
               display_name,
               identity_value,
               status,
               score,
               llm_icp_fit,
               llm_signal_strength,
               llm_seniority,
               llm_moq_fit,
               det_recency,
               det_reachability,
               det_corroboration,
               llm_analysis,
               llm_evidence_means,
               llm_evidence_quotes
          from leads
         where last_analyzed_run_id = %s
        """,
        (run_id,),
    )
    leads = cur.fetchall()
    if not leads:
        return {}

    cur.execute(
        """
        select e.lead_id,
               s.actor_name,
               s.actor_headline,
               s.event_at,
               s.url,
               s.text,
               s.reposted_text,
               s.reposted_actor_headline
          from lead_evidence e
          join signals s on s.id = e.signal_id
         where e.lead_id = any(%s)
         order by e.lead_id, s.event_at desc nulls last, s.id desc
        """,
        ([row[0] for row in leads],),
    )

    evidence: dict[int, list[CardEvidence]] = {row[0]: [] for row in leads}
    texts: dict[int, list[tuple[str, ...]]] = {row[0]: [] for row in leads}
    for lead_id, actor, headline, event_at, url, text, reposted_text, reposted_headline in cur.fetchall():
        if not url:
            continue
        if len(evidence[lead_id]) >= max_evidence:
            continue
        evidence[lead_id].append(
            CardEvidence(
                author=actor or "",
                role=headline or "",
                when=event_at.strftime("%Y-%m-%d") if event_at else "",
                url=url,
                quotes=(),
            )
        )
        texts[lead_id].append(tuple(t for t in (text, reposted_text, headline, reposted_headline) if t))

    return {
        lead_id: CardSource(
            display_name=display_name or identity_value,
            status=status,
            score=score,
            icp_fit=icp_fit,
            signal_strength=signal_strength,
            seniority=seniority,
            moq_fit=moq_fit,
            recency=recency,
            reachability=reachability,
            corroboration=corroboration,
            analysis=analysis,
            quotes_mean=quotes_mean,
            quotes=tuple(quotes),
            evidence=tuple(evidence[lead_id]),
            evidence_texts=tuple(texts[lead_id]),
        )
        for (
            lead_id,
            display_name,
            identity_value,
            status,
            score,
            icp_fit,
            signal_strength,
            seniority,
            moq_fit,
            recency,
            reachability,
            corroboration,
            analysis,
            quotes_mean,
            quotes,
        ) in leads
    }


def draft_source(cur: psycopg.Cursor, lead_id: int, *, max_evidence: int = 3) -> DraftSource | None:
    """Fetch a company's latest assessment and newest evidence in full, for drafting. Read-only."""
    cur.execute(
        """
        select score, llm_analysis, llm_evidence_means, llm_evidence_quotes
          from leads
         where id = %s
        """,
        (lead_id,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    score, analysis, quotes_mean, quotes = row

    cur.execute(
        """
        select s.id,
               e.lead_type,
               s.actor_name,
               s.actor_headline,
               s.event_at,
               s.url,
               s.text,
               s.reposted_actor_name,
               s.reposted_text
          from lead_evidence e
          join signals s on s.id = e.signal_id
         where e.lead_id = %s
           and s.url is not null
           and s.url <> ''
         order by s.event_at desc nulls last, s.id desc
         limit %s
        """,
        (lead_id, max_evidence),
    )
    evidence = tuple(
        DraftEvidence(
            signal_id=signal_id,
            lead_type=LeadType(lead_type),
            author=actor or "",
            role=headline or "",
            when=event_at.strftime("%Y-%m-%d") if event_at else "",
            url=url,
            text=text or "",
            reposted_author=reposted_author,
            reposted_text=reposted_text,
        )
        for signal_id, lead_type, actor, headline, event_at, url, text, reposted_author, reposted_text in (
            cur.fetchall()
        )
    )

    return DraftSource(
        score=score,
        analysis=analysis,
        quotes_mean=quotes_mean,
        quotes=tuple(quotes or ()),
        evidence=evidence,
    )


def mark_pushed(cur: psycopg.Cursor, lead_ids: Sequence[int], *, run_id: int, now: datetime) -> None:
    """Record which leads were pushed, and by which run."""
    if not lead_ids:
        return

    unique = sorted(set(lead_ids))
    cur.execute(
        """
        update leads
           set pushed_at = %s,
               pushed_run_id = %s,
               updated_at = now()
         where id = any(%s)
        """,
        (now, run_id, unique),
    )
    if cur.rowcount != len(unique):
        raise ValueError(
            f"expected to mark {len(unique)} rows as pushed, updated {cur.rowcount} "
            f"(lead_ids={unique}); the cards and the database disagree"
        )


def pushed_in_run(cur: psycopg.Cursor, run_id: int) -> list[int]:
    """Which leads this run already pushed."""
    cur.execute("select id from leads where pushed_run_id = %s order by id", (run_id,))
    return [row[0] for row in cur.fetchall()]


def hits_by_query(cur: psycopg.Cursor, query_ids: Sequence[int]) -> list[LeadHit]:
    """The companies these queries have ever hit, with their current state."""
    if not query_ids:
        return []

    cur.execute(
        """
        select h.query_id,
               l.id,
               l.display_name,
               l.status,
               l.score,
               l.cooldown_until is not null and l.cooldown_until > now() as in_cooldown
          from lead_discovery_hits h
          join leads l on l.id = h.lead_id
         where h.query_id = any(%s)
         order by h.query_id, l.id
        """,
        (list(query_ids),),
    )
    return [
        LeadHit(
            query_id=row[0],
            lead_id=row[1],
            display_name=row[2],
            status=LeadStatus(row[3]),
            score=row[4],
            in_cooldown=row[5],
        )
        for row in cur.fetchall()
    ]
