"""Long-running process: handles Slack button clicks and routes channel messages to the conversation
graphs.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from delivery import buttons, conversation
from models import FeedbackType
from persistence import db, feedback_db
from triggers.interactive_discovery.drafting.slack_conversation import drafting_graph
from triggers.interactive_discovery.query.slack_conversation import query_graph
from triggers.interactive_discovery.runner import ConversationRunner, setup_checkpointer


def handle_click(click: buttons.ButtonClick, *, note: str = "") -> None:
    """Write one feedback row and, on approve, move the lead to in_draft. One transaction."""
    with db.connect() as conn, conn.cursor() as cur:
        feedback_db.record_feedback(
            cur,
            click.lead_id,
            feedback_type=click.feedback,
            author=click.user_id,
            run_id=click.run_id,
            note=note or None,
        )

        if click.feedback is FeedbackType.APPROVE:
            feedback_db.advance_to_draft(cur, click.lead_id)

        conn.commit()


def update_card(client: Any, click: buttons.ButtonClick, message: dict, *, note: str = "") -> None:
    """Rewrite the card as acknowledged: buttons removed, one receipt line added."""
    attachments = message.get("attachments") or []
    if not attachments and not message.get("blocks"):
        print(f"[buttons] lead={click.lead_id}: the message is gone, the card cannot be updated")
        return

    if attachments:
        original = attachments[0].get("blocks") or []
        updated = buttons.acknowledged_blocks(original, click, note=note)
        new_attachment = {**attachments[0], "blocks": updated}
        client.chat_update(
            channel=click.channel,
            ts=click.message_ts,
            attachments=[new_attachment, *attachments[1:]],
        )
        return

    updated = buttons.acknowledged_blocks(message.get("blocks") or [], click, note=note)
    client.chat_update(channel=click.channel, ts=click.message_ts, blocks=updated)


def _parsed_or_told(body: dict, client: Any, logger: Any) -> buttons.ButtonClick | None:
    try:
        return buttons.parse_click(body)
    except buttons.MalformedClick as err:
        logger.error(f"cannot read this click: {err}")

        channel = (body.get("container") or {}).get("channel_id") or (body.get("channel") or {}).get("id")
        user = (body.get("user") or {}).get("id")
        if not channel or not user:
            return None

        try:
            client.chat_postEphemeral(
                channel=channel,
                user=user,
                text=(
                    "This card is no longer recognised; it was probably sent by an older version. "
                    "Your feedback was not saved. Use the next report, or tell us which company this was."
                ),
            )
        except Exception as reply_err:  # noqa: BLE001
            logger.error(f"could not even send the notice: {reply_err}")
        return None


def build_app() -> Any:
    """Create the Bolt app with its button, modal and message handlers."""
    from slack_bolt import App

    from delivery.send import build_client

    app = App(token=build_client().token)

    bot_user_id = app.client.auth_test()["user_id"]

    def root_card(channel: str, root_ts: str) -> int | None:
        replies = app.client.conversations_replies(channel=channel, ts=root_ts, limit=1)
        root = (replies.get("messages") or [{}])[0]
        return conversation.lead_card_id(root, bot_user_id)

    runner = ConversationRunner([query_graph(), drafting_graph()], root_card=root_card)

    def thread_sayer(client: Any, channel: str, root_ts: str) -> Callable[[dict], None]:

        def say(message: dict) -> None:
            client.chat_postMessage(
                channel=channel,
                thread_ts=root_ts,
                unfurl_links=False,
                unfurl_media=False,
                **message,
            )

        return say

    def _immediate(ack, body, client, logger):
        ack()
        click = _parsed_or_told(body, client, logger)
        if click is None:
            return

        handle_click(click)
        update_card(client, click, body.get("message") or {})
        logger.info(f"lead={click.lead_id} {click.feedback} by {click.user_id}")

        if click.feedback is FeedbackType.APPROVE:
            runner.start_from_card(
                click.channel,
                click.message_ts,
                click.lead_id,
                thread_sayer(client, click.channel, click.message_ts),
            )

    app.action(buttons.ACTION_APPROVE)(_immediate)
    app.action(buttons.ACTION_SKIP)(_immediate)

    @app.action(buttons.ACTION_REJECT)
    def _open_reject_modal(ack, body, client, logger):
        ack()
        click = _parsed_or_told(body, client, logger)
        if click is None:
            return

        client.views_open(trigger_id=click.trigger_id, view=buttons.reject_modal(click))

    @app.view(buttons.REJECT_MODAL_CALLBACK)
    def _submit_reject(ack, body, client, logger):
        ack()
        try:
            click, note = buttons.parse_reject_submission(body)
        except buttons.MalformedClick as err:
            logger.error(f"cannot read this modal submission: {err}")
            return

        handle_click(click, note=note)
        history = client.conversations_history(
            channel=click.channel, latest=click.message_ts, inclusive=True, limit=1
        )
        found = (history.get("messages") or [{}])[0]
        update_card(client, click, found, note=note)
        logger.info(f"lead={click.lead_id} reject by {click.user_id} note={note!r}")

    @app.event("message")
    def _on_message(event, client, logger):
        inbound = conversation.parse_message(event, bot_user_id)
        if inbound is None:
            return

        runner.submit(inbound, thread_sayer(client, inbound.channel, inbound.root_ts))

    return app


def main() -> int:
    """Open the socket connection and stay up."""
    import logging
    import os

    from slack_bolt.adapter.socket_mode import SocketModeHandler

    from persistence.db import _load_env_file

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    for noisy in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    app_token = os.environ.get("SLACK_APP_TOKEN") or _load_env_file().get("SLACK_APP_TOKEN")
    if not app_token:
        raise RuntimeError(
            "SLACK_APP_TOKEN not found (starts with xapp-, the Socket Mode one): "
            "set the environment variable or put it in .env at the repo root"
        )

    setup_checkpointer()

    print("[buttons] Socket Mode connected, waiting for buttons and messages. Ctrl+C to quit")
    SocketModeHandler(build_app(), app_token).start()
    return 0


if __name__ == "__main__":
    sys.exit(main())
