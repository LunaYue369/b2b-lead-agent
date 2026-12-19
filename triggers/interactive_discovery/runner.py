"""Dispatcher for Slack conversations: a message comes in, a graph runs one turn, the answer goes back to the
thread.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from langgraph.types import Command

from delivery import conversation
from delivery.conversation import Inbound

logger = logging.getLogger(__name__)

_MAX_WORKERS = 4

_SEEN_LIMIT = 1000


@dataclass(frozen=True)
class ConversationGraph:
    """A graph that can hold a conversation in a Slack thread, as handed to the runner."""

    name: str
    thread_prefix: str
    starts_in: str
    build: Callable[[Any], Any]
    first_input: Callable[[str, int | None], dict]
    before_interrupt: Mapping[str, str]
    render: Callable[[dict], dict]
    finished_text: str
    restart: Callable[[dict], int | None] | None
    on_crash: Callable[[Any, Exception], tuple[str, str] | None]
    unfinished_retry: Callable[[Any], tuple[str, str] | None]


def conversation_status(snapshot: Any) -> str:
    """Read a thread's checkpoint and name which of four states it is in."""
    if not snapshot.values:
        return conversation.NO_CONVERSATION
    if _node_crashed_after_reply(snapshot):
        return conversation.FAILED
    if snapshot.interrupts:
        return conversation.WAITING
    if snapshot.next:
        return conversation.FAILED
    return conversation.ENDED


def _node_crashed_after_reply(snapshot: Any) -> str:
    for task in snapshot.tasks:
        if task.error and task.interrupts:
            return task.name
    return ""


def setup_checkpointer() -> None:
    """Make sure the checkpointer tables exist. Called once at process start."""
    from langgraph.checkpoint.postgres import PostgresSaver

    from persistence import db

    with PostgresSaver.from_conn_string(db.connection_url(direct=True)) as saver:
        saver.setup()


@contextlib.contextmanager
def open_saver() -> Iterator[Any]:
    """Open a checkpointer connection to Postgres and close it after use."""
    from langgraph.checkpoint.postgres import PostgresSaver

    from persistence import db

    with PostgresSaver.from_conn_string(db.connection_url(direct=True)) as saver:
        yield saver


@dataclass(frozen=True)
class _Route:
    graph: ConversationGraph
    config: dict
    action: str
    lead_id: int | None


class ConversationRunner:
    """Tracks every conversation in this process: running, queued, already handled."""

    def __init__(
        self,
        graphs: Sequence[ConversationGraph],
        *,
        root_card: Callable[[str, str], int | None],
        saver_opener: Callable[[], contextlib.AbstractContextManager] = open_saver,
    ):
        for field in ("starts_in", "thread_prefix"):
            values = [getattr(g, field) for g in graphs]
            if len(values) != len(set(values)):
                raise ValueError(f"graphs share the same {field}: {values}")
        self._graphs = tuple(graphs)
        self._root_card = root_card
        self._saver_opener = saver_opener
        self._pool = ThreadPoolExecutor(max_workers=_MAX_WORKERS, thread_name_prefix="conversation")
        self._lock = threading.Lock()
        self._busy: set[str] = set()
        self._seen: collections.deque[tuple[str, str, str]] = collections.deque(maxlen=_SEEN_LIMIT)

    def submit(self, inbound: Inbound, say: Callable[[dict], Any]) -> None:
        key = inbound.dedup_key
        with self._lock:
            if key in self._seen:
                logger.info(f"redelivered message, dropped: {key}")
                return
            self._seen.append(key)
        self._pool.submit(self._run, inbound, say)

    def _run(self, inbound: Inbound, say: Callable[[dict], Any]) -> None:
        try:
            reply = self.handle(inbound)
            if reply:
                say(reply)
        except Exception as err:  # noqa: BLE001
            logger.exception(f"{inbound.thread_id}: this turn failed")
            say(conversation.text_reply(f"Something went wrong: {type(err).__name__}: {err}"))

    def _occupy(self, thread_id: str) -> bool:
        with self._lock:
            if thread_id in self._busy:
                return False
            self._busy.add(thread_id)
            return True

    def _release(self, thread_id: str) -> None:
        with self._lock:
            self._busy.discard(thread_id)

    def _config(self, graph: ConversationGraph, channel: str, root_ts: str) -> dict:
        thread_id = conversation.thread_id_of(channel, root_ts, prefix=graph.thread_prefix)
        return {"configurable": {"thread_id": thread_id}}

    def _starter(self, starts_in: str) -> ConversationGraph:
        return next(g for g in self._graphs if g.starts_in == starts_in)

    def _route(
        self,
        apps: Mapping[str, Any],
        inbound: Inbound,
        lookup: bool,
        *,
        known_card: int | None = None,
        recheck: bool = False,
    ) -> _Route:
        owner: ConversationGraph | None = None
        status = conversation.NO_CONVERSATION
        snapshot = None
        if lookup:
            for graph in self._graphs:
                config = self._config(graph, inbound.channel, inbound.root_ts)
                snapshot = apps[graph.name].get_state(config)
                status = conversation_status(snapshot)
                if status != conversation.NO_CONVERSATION:
                    owner = graph
                    break

        if not conversation.needs_card_check(inbound, status):
            lead_id = None
        elif known_card is not None:
            lead_id = known_card
        else:
            lead_id = self._root_card(inbound.channel, inbound.root_ts)

        action = conversation.decide(inbound, status, root_is_card=lead_id is not None)

        if (
            owner is not None
            and owner.restart is not None
            and action == conversation.FINISHED
            and inbound.mentioned
            and snapshot is not None
        ):
            action = conversation.START
            lead_id = owner.restart(snapshot.values)

        graph = owner or self._starter("lead_card" if inbound.thread_ts else "channel")
        if recheck or action not in _GRAPH_ACTIONS:
            logger.info(
                f"{inbound.thread_id} {graph.name} user={inbound.user} status={status} "
                f"edited={bool(inbound.edited_ts)} action={action}"
            )
        return _Route(
            graph=graph,
            config=self._config(graph, inbound.channel, inbound.root_ts),
            action=action,
            lead_id=lead_id,
        )

    def handle(self, inbound: Inbound) -> dict | None:
        lookup = conversation.needs_lookup(inbound)

        if (
            not lookup
            and conversation.decide(inbound, conversation.NO_CONVERSATION, root_is_card=False)
            == conversation.IGNORE
        ):
            return None

        with self._saver_opener() as saver:
            apps = {graph.name: graph.build(saver) for graph in self._graphs}

            route = self._route(apps, inbound, lookup)

            if route.action not in _GRAPH_ACTIONS:
                return _fixed_reply(route.graph, route.action)

            if not self._occupy(inbound.thread_id):
                return conversation.text_reply(conversation.BUSY_TEXT)

            try:
                route = self._route(apps, inbound, lookup, known_card=route.lead_id, recheck=True)
                if route.action not in _GRAPH_ACTIONS:
                    return _fixed_reply(route.graph, route.action)
                return self._invoke(
                    route.graph,
                    apps[route.graph.name],
                    route.config,
                    route.action,
                    text=inbound.text,
                    lead_id=route.lead_id,
                )
            finally:
                self._release(inbound.thread_id)

    def start_from_card(self, channel: str, card_ts: str, lead_id: int, say: Callable[[dict], Any]) -> None:
        self._pool.submit(self._run_card_start, channel, card_ts, lead_id, say)

    def _run_card_start(self, channel: str, card_ts: str, lead_id: int, say: Callable[[dict], Any]) -> None:
        try:
            reply = self.handle_card_start(channel, card_ts, lead_id)
            if reply:
                say(reply)
        except Exception as err:  # noqa: BLE001
            logger.exception(f"lead={lead_id} card {card_ts}: could not start the drafting conversation")
            say(conversation.text_reply(f"Something went wrong: {type(err).__name__}: {err}"))

    def handle_card_start(self, channel: str, card_ts: str, lead_id: int) -> dict | None:
        graph = self._starter("lead_card")
        slack_thread = conversation.thread_id_of(channel, card_ts, prefix="slack")
        if not self._occupy(slack_thread):
            return conversation.text_reply(conversation.BUSY_TEXT)
        try:
            with self._saver_opener() as saver:
                app = graph.build(saver)
                config = self._config(graph, channel, card_ts)
                status = conversation_status(app.get_state(config))
                logger.info(f"{slack_thread} {graph.name} Contact clicked lead={lead_id} status={status}")
                if status != conversation.NO_CONVERSATION:
                    return conversation.text_reply(conversation.ALREADY_STARTED_TEXT)
                return self._invoke(graph, app, config, conversation.START, text="", lead_id=lead_id)
        finally:
            self._release(slack_thread)

    def _invoke(
        self,
        graph: ConversationGraph,
        app: Any,
        config: dict,
        action: str,
        *,
        text: str,
        lead_id: int | None,
    ) -> dict:
        where = config["configurable"]["thread_id"]
        if action == conversation.START:
            graph_input = graph.first_input(text, lead_id)
        elif action == conversation.RESUME:
            graph_input = Command(resume=text)
        else:
            snapshot = app.get_state(config)

            back = graph.unfinished_retry(snapshot)
            if back:
                node, note = back
                logger.warning(
                    f"{where} {graph.name} checkpoint stops at {snapshot.next}; must not rerun directly, "
                    f"going back to {node}"
                )
                return self._back_to(graph, app, config, node, note)

            crashed = _node_crashed_after_reply(snapshot)
            if crashed:
                logger.warning(
                    f"{where} {crashed} crashed after receiving a reply, going back to its interrupt"
                )
                return self._back_to(
                    graph,
                    app,
                    config,
                    crashed,
                    "Your last reply hit an error before it was processed, so it does not count. Please "
                    "answer the message below again.",
                )
            graph_input = None

        try:
            result = app.invoke(graph_input, config)
        except Exception as err:
            logger.exception(f"{where} invoke failed")
            return self._recover(graph, app, config, err)

        return graph.render(result)

    def _back_to(self, graph: ConversationGraph, app: Any, config: dict, node: str, note: str) -> dict:
        app.update_state(config, None, as_node=graph.before_interrupt[node])
        result = app.invoke(None, config)
        card = graph.render(result)
        text = f"{note}\n\n{card['text']}" if card.get("text") else note
        return {**card, "text": text}

    def _recover(self, graph: ConversationGraph, app: Any, config: dict, err: Exception) -> dict:
        snapshot = app.get_state(config)
        reason = f"{type(err).__name__}: {err}"

        back = graph.on_crash(snapshot, err)
        if back:
            node, note = back
            return self._back_to(graph, app, config, node, note)

        crashed = _node_crashed_after_reply(snapshot)
        if crashed:
            return self._back_to(
                graph,
                app,
                config,
                crashed,
                f"Your last message could not be processed ({reason}) and does not count. Please answer the "
                "message below again.",
            )

        return conversation.text_reply(
            f"Something went wrong ({reason}). Reply with anything and I will retry from the step that "
            "failed; that reply is not treated as new input."
        )


_GRAPH_ACTIONS = frozenset({conversation.START, conversation.RESUME, conversation.RETRY})

_FIXED_TEXTS = {
    conversation.EDITED: conversation.EDITED_TEXT,
    conversation.OTHER_THREAD: conversation.OTHER_THREAD_TEXT,
}


def _fixed_reply(graph: ConversationGraph, action: str) -> dict | None:
    if action == conversation.IGNORE:
        return None
    if action == conversation.FINISHED:
        return conversation.text_reply(graph.finished_text)
    return conversation.text_reply(_FIXED_TEXTS[action])
