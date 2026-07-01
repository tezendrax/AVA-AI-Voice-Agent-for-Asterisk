"""
WhatsApp Notification Tool

Sends WhatsApp messages to callers via the Twilio API.
Supports:
  - In-call use: AI agent can confirm bookings, send links, or share info via WhatsApp
    during the conversation.
  - Post-call use: Automatically send a call summary or follow-up to the caller.

Environment variables required:
  TWILIO_ACCOUNT_SID   — Twilio Account SID
  TWILIO_AUTH_TOKEN    — Twilio Auth Token
  TWILIO_WHATSAPP_FROM — Sender WhatsApp number in E.164 format, e.g. +14155238886
                         (must be a Twilio sandbox or approved business number)

Optional:
  WHATSAPP_DEFAULT_TEMPLATE — Default message template (Jinja2-style) for post-call
                              notifications. Supports {{ caller_id }}, {{ duration }},
                              {{ summary }} placeholders.
"""

from __future__ import annotations

import asyncio
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import structlog

from src.tools.base import Tool, ToolCategory, ToolDefinition, ToolParameter, ToolPhase
from src.tools.context import ToolExecutionContext

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Twilio SDK — optional import so the rest of the engine still starts when
# the package is not installed.
# ---------------------------------------------------------------------------
try:
    from twilio.rest import Client as TwilioClient  # type: ignore
    from twilio.base.exceptions import TwilioRestException  # type: ignore
    _TWILIO_AVAILABLE = True
except ImportError:  # pragma: no cover
    TwilioClient = None  # type: ignore
    TwilioRestException = Exception  # type: ignore
    _TWILIO_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_E164_RE = re.compile(r"^\+[1-9]\d{6,14}$")


def _validate_e164(number: str) -> bool:
    """Return True when *number* is a plausible E.164 phone number."""
    return bool(_E164_RE.match(number.strip()))


def _whatsapp_uri(number: str) -> str:
    """Prefix a plain E.164 number with the ``whatsapp:`` scheme if needed."""
    number = number.strip()
    if number.startswith("whatsapp:"):
        return number
    return f"whatsapp:{number}"


def _render_template(template: str, variables: Dict[str, str]) -> str:
    """
    Minimal Jinja2-style template renderer.

    Replaces ``{{ key }}`` tokens with values from *variables*. Unknown keys are
    left untouched so callers are not surprised by partial renders.
    """
    result = template
    for key, value in variables.items():
        result = result.replace("{{{{ {key} }}}}".format(key=key), str(value))
        result = result.replace(f"{{{{ {key} }}}}", str(value))
    return result


# ---------------------------------------------------------------------------
# Tool implementation
# ---------------------------------------------------------------------------


class SendWhatsAppTool(Tool):
    """
    Send a WhatsApp message to the caller (or any phone number) via Twilio.

    **In-call usage** — the AI agent can invoke this tool when the caller asks
    for a confirmation link, booking reference, or any information that is more
    convenient to receive as a text rather than spoken aloud.

    **Post-call usage** — the engine can auto-trigger this tool after a call
    ends (when ``phase=POST_CALL`` and the tool is enabled) to deliver a call
    summary or follow-up message.

    Example YAML snippet for ``ai-agent.yaml``::

        tools:
          send_whatsapp:
            enabled: true
            post_call_auto_send: false          # set true for automatic post-call send
            post_call_template: |
              Hi! Thanks for calling. Here's a quick recap of your call on
              {{ date }}: {{ summary }}
              Need anything else? Call us back any time.

    Environment variables::

        TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        TWILIO_AUTH_TOKEN=your_auth_token
        TWILIO_WHATSAPP_FROM=+14155238886
    """

    def __init__(self) -> None:
        super().__init__()

    # ------------------------------------------------------------------
    # ToolDefinition
    # ------------------------------------------------------------------

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="send_whatsapp",
            description=(
                "Send a WhatsApp message to a phone number via Twilio. "
                "Use this to deliver booking confirmations, links, or short "
                "summaries to the caller's WhatsApp. "
                "NOTE: This does NOT end the call. "
                "If the caller also wants to hang up, use 'hangup_call' as well."
            ),
            category=ToolCategory.BUSINESS,
            phase=ToolPhase.IN_CALL,
            parameters=[
                ToolParameter(
                    name="to_number",
                    type="string",
                    description=(
                        "Recipient phone number in E.164 format, e.g. +919876543210. "
                        "Defaults to the caller's number if not provided."
                    ),
                    required=False,
                ),
                ToolParameter(
                    name="message",
                    type="string",
                    description="The WhatsApp message body to send (max 1600 characters).",
                    required=True,
                ),
            ],
            max_execution_time=15,
        )

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    async def execute(
        self,
        parameters: Dict[str, Any],
        context: ToolExecutionContext,
    ) -> Dict[str, Any]:
        """
        Send a WhatsApp message.

        Returns a result dict with keys:
          - ``status``: ``"sent"`` | ``"error"`` | ``"skipped"`` | ``"misconfigured"``
          - ``message_sid``: Twilio message SID (only on success)
          - ``error``: Human-readable error string (only on failure)
        """
        call_id = context.call_id

        # ------------------------------------------------------------------ #
        # 1. Validate Twilio SDK availability
        # ------------------------------------------------------------------ #
        if not _TWILIO_AVAILABLE:
            logger.warning(
                "Twilio SDK not installed; WhatsApp tool unavailable",
                call_id=call_id,
            )
            return {
                "status": "misconfigured",
                "error": (
                    "The 'twilio' Python package is not installed. "
                    "Run: pip install twilio"
                ),
            }

        # ------------------------------------------------------------------ #
        # 2. Load config + env
        # ------------------------------------------------------------------ #
        config: Dict[str, Any] = context.get_config_value("tools.send_whatsapp", {})
        account_sid: str = os.environ.get("TWILIO_ACCOUNT_SID", "")
        auth_token: str = os.environ.get("TWILIO_AUTH_TOKEN", "")
        from_number: str = os.environ.get(
            "TWILIO_WHATSAPP_FROM",
            config.get("from_number", ""),
        )

        if not account_sid or not auth_token or not from_number:
            logger.error(
                "Twilio credentials or from-number missing",
                call_id=call_id,
                has_sid=bool(account_sid),
                has_token=bool(auth_token),
                has_from=bool(from_number),
            )
            return {
                "status": "misconfigured",
                "error": (
                    "Missing Twilio credentials. "
                    "Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and "
                    "TWILIO_WHATSAPP_FROM environment variables."
                ),
            }

        # ------------------------------------------------------------------ #
        # 3. Resolve recipient
        # ------------------------------------------------------------------ #
        to_number: str = parameters.get("to_number", "").strip()
        if not to_number:
            # Fall back to the caller's own number stored in the session.
            session = await context.get_session()
            caller_id: str = getattr(session, "caller_id", "") or ""
            to_number = caller_id.strip()

        if not to_number:
            return {
                "status": "error",
                "error": (
                    "No recipient number provided and caller_id is unavailable "
                    "in the current session."
                ),
            }

        if not _validate_e164(to_number):
            return {
                "status": "error",
                "error": (
                    f"Invalid phone number '{to_number}'. "
                    "Must be in E.164 format, e.g. +919876543210."
                ),
            }

        # ------------------------------------------------------------------ #
        # 4. Message body
        # ------------------------------------------------------------------ #
        body: str = parameters.get("message", "").strip()
        if not body:
            return {
                "status": "error",
                "error": "Message body is empty.",
            }

        # Twilio's WhatsApp channel limits messages to 1600 characters.
        MAX_LEN = 1600
        if len(body) > MAX_LEN:
            logger.warning(
                "WhatsApp message truncated to %d characters",
                MAX_LEN,
                call_id=call_id,
                original_length=len(body),
            )
            body = body[:MAX_LEN]

        # ------------------------------------------------------------------ #
        # 5. Send via Twilio (blocking I/O in executor to avoid blocking loop)
        # ------------------------------------------------------------------ #
        from_uri = _whatsapp_uri(from_number)
        to_uri = _whatsapp_uri(to_number)

        logger.info(
            "Sending WhatsApp message",
            call_id=call_id,
            to=to_uri,
            body_length=len(body),
        )

        try:
            loop = asyncio.get_event_loop()
            msg_sid = await loop.run_in_executor(
                None,
                lambda: _send_twilio_message(
                    account_sid, auth_token, from_uri, to_uri, body
                ),
            )
        except TwilioRestException as exc:
            logger.error(
                "Twilio API error",
                call_id=call_id,
                code=exc.code,
                msg=exc.msg,
            )
            return {
                "status": "error",
                "error": f"Twilio error {exc.code}: {exc.msg}",
            }
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Unexpected error sending WhatsApp message", call_id=call_id)
            return {
                "status": "error",
                "error": str(exc),
            }

        logger.info(
            "WhatsApp message sent successfully",
            call_id=call_id,
            message_sid=msg_sid,
            to=to_uri,
        )
        return {
            "status": "sent",
            "message_sid": msg_sid,
            "to": to_number,
        }


# ---------------------------------------------------------------------------
# Post-call auto-send tool
# ---------------------------------------------------------------------------


class SendWhatsAppSummaryTool(Tool):
    """
    Post-call WhatsApp summary sender.

    Mirrors the behaviour of :class:`SendEmailSummaryTool` but delivers a
    concise summary message to the caller via WhatsApp after the call ends.
    Enabled per-agent via ``tools.send_whatsapp_summary.enabled: true``.

    Template variables available in ``post_call_template``:
      - ``{{ caller_id }}``  — Caller's phone number
      - ``{{ duration }}``   — Call duration in seconds
      - ``{{ summary }}``    — Short AI-generated or transcript excerpt
      - ``{{ date }}``       — UTC date/time of the call (ISO-8601)
    """

    _DEFAULT_TEMPLATE = (
        "Hi! Thank you for calling us on {{ date }}.\n"
        "Call duration: {{ duration }} seconds.\n"
        "{% if summary %}Summary: {{ summary }}{% endif %}\n"
        "We hope we could help. Feel free to call back any time!"
    )

    def __init__(self) -> None:
        super().__init__()

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="send_whatsapp_summary",
            description=(
                "Send a post-call WhatsApp summary to the caller. "
                "Automatically triggered after a call ends when enabled."
            ),
            category=ToolCategory.BUSINESS,
            phase=ToolPhase.POST_CALL,
            parameters=[],  # auto-triggered, no parameters from LLM
            max_execution_time=20,
        )

    async def execute(
        self,
        parameters: Dict[str, Any],
        context: ToolExecutionContext,
    ) -> Dict[str, Any]:
        call_id = context.call_id
        config: Dict[str, Any] = context.get_config_value(
            "tools.send_whatsapp_summary", {}
        )

        if not config.get("enabled", False):
            return {"status": "skipped", "message": "WhatsApp summary is disabled."}

        session = await context.get_session()
        if session is None:
            return {"status": "error", "error": "Session not found."}

        caller_id: str = getattr(session, "caller_id", "") or ""
        if not caller_id:
            return {"status": "error", "error": "No caller_id in session; cannot send."}

        duration: int = getattr(session, "duration_seconds", 0) or 0
        summary: str = getattr(session, "ai_summary", "") or ""
        now_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        template: str = config.get("post_call_template", self._DEFAULT_TEMPLATE)
        body = _render_template(
            template,
            {
                "caller_id": caller_id,
                "duration": str(duration),
                "summary": summary,
                "date": now_str,
            },
        )

        # Re-use the in-call tool to do the actual send
        inner_tool = SendWhatsAppTool()
        return await inner_tool.execute(
            {"to_number": caller_id, "message": body},
            context,
        )


# ---------------------------------------------------------------------------
# Private sync helper (runs in executor)
# ---------------------------------------------------------------------------


def _send_twilio_message(
    account_sid: str,
    auth_token: str,
    from_uri: str,
    to_uri: str,
    body: str,
) -> str:
    """Synchronous Twilio send; returns the message SID."""
    client = TwilioClient(account_sid, auth_token)
    msg = client.messages.create(body=body, from_=from_uri, to=to_uri)
    return msg.sid
