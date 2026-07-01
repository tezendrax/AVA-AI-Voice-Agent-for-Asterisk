"""
Tests for src/tools/business/whatsapp_tool.py

Covers:
  - SendWhatsAppTool.execute() happy path
  - Missing Twilio credentials → misconfigured
  - Invalid E.164 number → error
  - Empty message body → error
  - Twilio REST exception handling
  - Message truncation at 1600 chars
  - Fallback to session caller_id when to_number is omitted
  - SendWhatsAppSummaryTool post-call flow (enabled / disabled / missing session)
  - _validate_e164 helper
  - _render_template helper
  - _whatsapp_uri helper
"""

from __future__ import annotations

import asyncio
import os
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Provide a stub ``structlog`` if not installed in test environment
# ---------------------------------------------------------------------------
if "structlog" not in sys.modules:
    _stub_structlog = types.ModuleType("structlog")
    _stub_structlog.get_logger = lambda *a, **kw: MagicMock()  # type: ignore
    sys.modules["structlog"] = _stub_structlog

# ---------------------------------------------------------------------------
# Provide a minimal stub for twilio so tests run without the real SDK
# ---------------------------------------------------------------------------
if "twilio" not in sys.modules:
    _twilio_stub = types.ModuleType("twilio")
    _twilio_rest = types.ModuleType("twilio.rest")
    _twilio_exc = types.ModuleType("twilio.base.exceptions")

    class _FakeTwilioRestException(Exception):
        def __init__(self, msg="twilio error", code=0):
            self.msg = msg
            self.code = code
            super().__init__(msg)

    _twilio_exc.TwilioRestException = _FakeTwilioRestException  # type: ignore
    _twilio_stub.rest = _twilio_rest  # type: ignore
    _twilio_stub.base = types.ModuleType("twilio.base")  # type: ignore
    _twilio_stub.base.exceptions = _twilio_exc  # type: ignore
    sys.modules["twilio"] = _twilio_stub
    sys.modules["twilio.rest"] = _twilio_rest
    sys.modules["twilio.base"] = _twilio_stub.base
    sys.modules["twilio.base.exceptions"] = _twilio_exc

# ---------------------------------------------------------------------------
# Stubs for project-internal imports required by whatsapp_tool
# ---------------------------------------------------------------------------

# src.tools.base
if "src.tools.base" not in sys.modules:
    _base = types.ModuleType("src.tools.base")

    class _ToolPhase:
        IN_CALL = "in_call"
        POST_CALL = "post_call"

    class _ToolCategory:
        BUSINESS = "business"

    class _ToolParameter:
        def __init__(self, name, type, description, required=False, **_):
            self.name = name
            self.type = type
            self.description = description
            self.required = required

    class _ToolDefinition:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _Tool:
        def __init__(self):
            pass

    _base.ToolPhase = _ToolPhase  # type: ignore
    _base.ToolCategory = _ToolCategory  # type: ignore
    _base.ToolParameter = _ToolParameter  # type: ignore
    _base.ToolDefinition = _ToolDefinition  # type: ignore
    _base.Tool = _Tool  # type: ignore
    sys.modules["src"] = types.ModuleType("src")
    sys.modules["src.tools"] = types.ModuleType("src.tools")
    sys.modules["src.tools.base"] = _base

# src.tools.context
if "src.tools.context" not in sys.modules:
    _ctx = types.ModuleType("src.tools.context")

    class _ToolExecutionContext:
        def __init__(self, call_id="test-call", config=None):
            self.call_id = call_id
            self._config = config or {}
            self._session = None

        def get_config_value(self, key, default=None):
            parts = key.split(".")
            node = self._config
            for part in parts:
                if isinstance(node, dict):
                    node = node.get(part, default)
                else:
                    return default
            return node if node is not None else default

        async def get_session(self):
            return self._session

    _ctx.ToolExecutionContext = _ToolExecutionContext  # type: ignore
    sys.modules["src.tools.context"] = _ctx

# Now import the module under test
from src.tools.business.whatsapp_tool import (  # noqa: E402
    SendWhatsAppSummaryTool,
    SendWhatsAppTool,
    _render_template,
    _validate_e164,
    _whatsapp_uri,
)

# Re-export the stub exception for use in tests
_TwilioRestException = sys.modules["twilio.base.exceptions"].TwilioRestException


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_context(
    call_id: str = "call-123",
    config: dict | None = None,
    session_attrs: dict | None = None,
):
    """Build a ToolExecutionContext stub."""
    ctx_cls = sys.modules["src.tools.context"].ToolExecutionContext
    ctx = ctx_cls(call_id=call_id, config=config or {})
    if session_attrs is not None:
        session = MagicMock()
        for k, v in session_attrs.items():
            setattr(session, k, v)
        ctx._session = session
    return ctx


def _env(account_sid="ACtest", auth_token="token123", from_num="+14155238886"):
    """Return env-var dict for patching."""
    return {
        "TWILIO_ACCOUNT_SID": account_sid,
        "TWILIO_AUTH_TOKEN": auth_token,
        "TWILIO_WHATSAPP_FROM": from_num,
    }


# ===========================================================================
# Unit tests — helpers
# ===========================================================================


class TestValidateE164:
    def test_valid_numbers(self):
        assert _validate_e164("+14155238886")
        assert _validate_e164("+919876543210")
        assert _validate_e164("+447911123456")

    def test_invalid_numbers(self):
        assert not _validate_e164("0800123456")       # no leading +
        assert not _validate_e164("+1")               # too short
        assert not _validate_e164("+1-415-523-8886")  # contains dashes
        assert not _validate_e164("  ")
        assert not _validate_e164("")


class TestWhatsappUri:
    def test_plain_number(self):
        assert _whatsapp_uri("+14155238886") == "whatsapp:+14155238886"

    def test_already_prefixed(self):
        assert _whatsapp_uri("whatsapp:+14155238886") == "whatsapp:+14155238886"

    def test_strips_whitespace(self):
        assert _whatsapp_uri("  +14155238886  ") == "whatsapp:+14155238886"


class TestRenderTemplate:
    def test_basic_substitution(self):
        tmpl = "Hello {{ name }}! Your call was {{ duration }}s."
        result = _render_template(tmpl, {"name": "Alice", "duration": "42"})
        assert result == "Hello Alice! Your call was 42s."

    def test_unknown_key_left_intact(self):
        tmpl = "Hi {{ name }}, {{ unknown_key }}."
        result = _render_template(tmpl, {"name": "Bob"})
        assert "Bob" in result
        assert "{{ unknown_key }}" in result

    def test_empty_variables(self):
        tmpl = "No substitution here."
        assert _render_template(tmpl, {}) == "No substitution here."


# ===========================================================================
# Unit tests — SendWhatsAppTool
# ===========================================================================


class TestSendWhatsAppTool:
    """Tests for the in-call WhatsApp send tool."""

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    # ------------------------------------------------------------------
    # Happy path
    # ------------------------------------------------------------------

    def test_send_success(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(
            config={"tools": {"send_whatsapp": {}}},
            session_attrs={"caller_id": "+919876543210"},
        )
        params = {"to_number": "+919876543210", "message": "Your booking is confirmed!"}

        with patch.dict(os.environ, _env()), \
             patch(
                 "src.tools.business.whatsapp_tool._send_twilio_message",
                 return_value="SM1234567890",
             ):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "sent"
        assert result["message_sid"] == "SM1234567890"
        assert result["to"] == "+919876543210"

    # ------------------------------------------------------------------
    # Credential errors
    # ------------------------------------------------------------------

    def test_missing_account_sid(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(session_attrs={"caller_id": "+14155238886"})
        params = {"to_number": "+14155238886", "message": "Hi"}

        with patch.dict(os.environ, {"TWILIO_ACCOUNT_SID": "", "TWILIO_AUTH_TOKEN": "t",
                                      "TWILIO_WHATSAPP_FROM": "+14155238886"}):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "misconfigured"
        assert "TWILIO_ACCOUNT_SID" in result["error"]

    def test_missing_from_number(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(session_attrs={"caller_id": "+14155238886"})
        params = {"to_number": "+14155238886", "message": "Hi"}

        with patch.dict(os.environ, {"TWILIO_ACCOUNT_SID": "AC123",
                                      "TWILIO_AUTH_TOKEN": "token",
                                      "TWILIO_WHATSAPP_FROM": ""}):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "misconfigured"

    # ------------------------------------------------------------------
    # Validation errors
    # ------------------------------------------------------------------

    def test_invalid_to_number(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(session_attrs={"caller_id": ""})
        params = {"to_number": "not-a-number", "message": "Hi"}

        with patch.dict(os.environ, _env()):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "error"
        assert "E.164" in result["error"]

    def test_empty_message(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(session_attrs={"caller_id": "+14155238886"})
        params = {"to_number": "+14155238886", "message": ""}

        with patch.dict(os.environ, _env()):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "error"
        assert "empty" in result["error"].lower()

    def test_no_recipient_and_no_caller_id(self):
        tool = SendWhatsAppTool()
        # Session exists but caller_id is blank
        ctx = _make_context(session_attrs={"caller_id": ""})
        params = {"message": "Hi there"}  # no to_number

        with patch.dict(os.environ, _env()):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "error"
        assert "caller_id" in result["error"].lower() or "no recipient" in result["error"].lower()

    # ------------------------------------------------------------------
    # Fallback to session caller_id
    # ------------------------------------------------------------------

    def test_falls_back_to_caller_id(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(
            config={"tools": {"send_whatsapp": {}}},
            session_attrs={"caller_id": "+441234567890"},
        )
        params = {"message": "Booking confirmed!"}  # no to_number

        with patch.dict(os.environ, _env()), \
             patch(
                 "src.tools.business.whatsapp_tool._send_twilio_message",
                 return_value="SMabc",
             ):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "sent"
        assert result["to"] == "+441234567890"

    # ------------------------------------------------------------------
    # Message truncation
    # ------------------------------------------------------------------

    def test_long_message_truncated(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(session_attrs={"caller_id": "+14155238886"})
        long_msg = "A" * 2000  # exceeds 1600 char limit
        params = {"to_number": "+14155238886", "message": long_msg}

        captured: list[str] = []

        def fake_send(sid, token, from_, to, body):
            captured.append(body)
            return "SMtrunc"

        with patch.dict(os.environ, _env()), \
             patch("src.tools.business.whatsapp_tool._send_twilio_message", side_effect=fake_send):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "sent"
        assert len(captured[0]) == 1600

    # ------------------------------------------------------------------
    # Twilio API exception
    # ------------------------------------------------------------------

    def test_twilio_rest_exception(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(session_attrs={"caller_id": "+14155238886"})
        params = {"to_number": "+14155238886", "message": "Hello"}

        def raise_twilio(*_):
            raise _TwilioRestException(msg="Invalid 'To' Phone Number", code=21211)

        with patch.dict(os.environ, _env()), \
             patch("src.tools.business.whatsapp_tool._send_twilio_message",
                   side_effect=raise_twilio):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "error"
        assert "21211" in result["error"]

    def test_unexpected_exception(self):
        tool = SendWhatsAppTool()
        ctx = _make_context(session_attrs={"caller_id": "+14155238886"})
        params = {"to_number": "+14155238886", "message": "Hello"}

        with patch.dict(os.environ, _env()), \
             patch("src.tools.business.whatsapp_tool._send_twilio_message",
                   side_effect=RuntimeError("network timeout")):
            result = self._run(tool.execute(params, ctx))

        assert result["status"] == "error"
        assert "network timeout" in result["error"]


# ===========================================================================
# Unit tests — SendWhatsAppSummaryTool
# ===========================================================================


class TestSendWhatsAppSummaryTool:
    """Tests for the post-call summary WhatsApp sender."""

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_disabled_returns_skipped(self):
        tool = SendWhatsAppSummaryTool()
        ctx = _make_context(
            config={"tools": {"send_whatsapp_summary": {"enabled": False}}},
            session_attrs={"caller_id": "+14155238886"},
        )
        result = self._run(tool.execute({}, ctx))
        assert result["status"] == "skipped"

    def test_not_configured_returns_skipped(self):
        tool = SendWhatsAppSummaryTool()
        ctx = _make_context(config={}, session_attrs={"caller_id": "+14155238886"})
        result = self._run(tool.execute({}, ctx))
        assert result["status"] == "skipped"

    def test_no_session_returns_error(self):
        tool = SendWhatsAppSummaryTool()
        ctx = _make_context(
            config={"tools": {"send_whatsapp_summary": {"enabled": True}}}
        )
        # No session_attrs → ctx._session is None
        result = self._run(tool.execute({}, ctx))
        assert result["status"] == "error"
        assert "session" in result["error"].lower()

    def test_missing_caller_id_returns_error(self):
        tool = SendWhatsAppSummaryTool()
        ctx = _make_context(
            config={"tools": {"send_whatsapp_summary": {"enabled": True}}},
            session_attrs={"caller_id": ""},
        )
        result = self._run(tool.execute({}, ctx))
        assert result["status"] == "error"
        assert "caller_id" in result["error"].lower()

    def test_sends_summary_successfully(self):
        tool = SendWhatsAppSummaryTool()
        ctx = _make_context(
            config={"tools": {"send_whatsapp_summary": {"enabled": True}}},
            session_attrs={
                "caller_id": "+919876543210",
                "duration_seconds": 180,
                "ai_summary": "Customer asked about pricing.",
            },
        )

        with patch.dict(os.environ, _env()), \
             patch(
                 "src.tools.business.whatsapp_tool._send_twilio_message",
                 return_value="SMsummary",
             ):
            result = self._run(tool.execute({}, ctx))

        assert result["status"] == "sent"
        assert result["to"] == "+919876543210"

    def test_custom_template_rendered(self):
        custom_tmpl = "Thanks for your call on {{ date }}, lasting {{ duration }}s."
        tool = SendWhatsAppSummaryTool()
        ctx = _make_context(
            config={
                "tools": {
                    "send_whatsapp_summary": {
                        "enabled": True,
                        "post_call_template": custom_tmpl,
                    }
                }
            },
            session_attrs={
                "caller_id": "+919876543210",
                "duration_seconds": 60,
                "ai_summary": "",
            },
        )

        captured: list[str] = []

        def fake_send(sid, token, from_, to, body):
            captured.append(body)
            return "SMcustom"

        with patch.dict(os.environ, _env()), \
             patch("src.tools.business.whatsapp_tool._send_twilio_message",
                   side_effect=fake_send):
            result = self._run(tool.execute({}, ctx))

        assert result["status"] == "sent"
        assert "60s" in captured[0]
        assert "Thanks for your call" in captured[0]

    # ------------------------------------------------------------------
    # ToolDefinition sanity checks
    # ------------------------------------------------------------------

    def test_definition_phase_is_post_call(self):
        tool = SendWhatsAppSummaryTool()
        assert tool.definition.phase == "post_call"

    def test_in_call_tool_definition(self):
        tool = SendWhatsAppTool()
        defn = tool.definition
        assert defn.name == "send_whatsapp"
        assert defn.phase == "in_call"
        param_names = [p.name for p in defn.parameters]
        assert "message" in param_names
        assert "to_number" in param_names
