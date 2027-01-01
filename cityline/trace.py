"""Langfuse tracing. Does nothing unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (env or .env)."""

import contextlib
import functools
import os
import re
from pathlib import Path

ENV_FILE = Path(__file__).parent.parent / ".env"


def _load_env():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip().startswith("LANGFUSE_"):
                os.environ.setdefault(name.strip(), value.strip().strip("'\""))


_load_env()
ON = bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


# 7 or more digits, however they are spaced: callback numbers. House numbers are shorter and stay readable.
PHONE = re.compile(r"(?<![\w-])\+?\(?\d(?:[\s().-]{0,2}\d){6,}(?![\w-])")
MASKED_KEYS = (".input", ".output", ".metadata")


def mask_phones(*, params):
    """Langfuse calls this before anything is sent."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, data in params.spans.items():
        changed = {
            key: PHONE.sub("[phone]", value)
            for key, value in data.attributes.items()
            if isinstance(value, str) and any(part in key for part in MASKED_KEYS) and PHONE.search(value)
        }
        if changed:
            patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches)


@functools.cache
def _client():
    """Created on first use, so the mask is in place before anything else asks Langfuse for a client."""
    from langfuse import Langfuse

    # Only spans we make ourselves are sent. Libraries such as LiveKit record transcripts that the mask doesn't know.
    return Langfuse(mask_otel_spans=mask_phones, should_export_span=lambda span: span.instrumentation_scope.name == "langfuse-sdk")


class _Off:
    def update(self, **_):
        pass


@contextlib.contextmanager
def span(name, as_type="span", **fields):
    """A timed step in the trace. Use `.update(output=...)` on what it yields."""
    if not ON:
        yield _Off()
        return
    with _client().start_as_current_observation(name=name, as_type=as_type, **fields) as step:
        yield step


@contextlib.contextmanager
def turn(call_id, number, caller_text=None):
    """One caller turn, grouped under the call's session so a whole call reads as one conversation."""
    if not ON:
        yield _Off()
        return
    from langfuse import propagate_attributes

    _client()
    with propagate_attributes(session_id=call_id, trace_name="handle-turn"):
        with span("handle-turn", input=caller_text, metadata={"turn": number}) as step:
            yield step


def usage(tokens, cost=None):
    """Add token counts and cost to the model call being traced."""
    if ON:
        _client().update_current_generation(usage_details=tokens, cost_details=None if cost is None else {"total": cost})


def callbacks():
    """LangGraph callback that records every graph step, so the trace shows which step ran."""
    if not ON:
        return []
    from langfuse.langchain import CallbackHandler

    _client()
    return [CallbackHandler()]


def flush():
    if ON:
        _client().flush()
