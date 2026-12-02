"""Conversation-scoped S2 selection and revision-aware async result delivery."""
import asyncio
from bisect import bisect_right
from dataclasses import dataclass
import json
from uuid import uuid4

from serving.delegation.backends import BrainBackend as BackgroundModelProvider


MAX_BACKGROUND_CHARS = 4000


def background_task_question(goal, summary, history, latest):
    """Send the specific goal and newest dialogue within the worker's wire limit."""
    def encode(value):
        return json.dumps(value, ensure_ascii=False)

    def width(text):
        return len(encode(text)) - 2

    def clip(text, limit, tail=False):
        if width(text) <= limit:
            return text
        if limit < 1:
            return ''

        def section(size):
            if tail:
                return '…' + text[len(text) - size:]
            return text[:size] + '…'

        length = bisect_right(range(len(text) + 1), limit, key=lambda size: width(section(size))) - 1
        return section(length)

    current = dict(role='user', content='')
    request = dict(goal=goal, context_summary='', recent_turns=[current])
    budget = MAX_BACKGROUND_CHARS - len(encode(request))
    if budget < 2:
        raise ValueError('Delegated goal exceeds the worker wire limit')
    if width(summary) + width(latest) > budget:
        summary = clip(summary, budget // 2 if width(latest) > budget // 2 else budget - width(latest))
        latest = clip(latest, budget - width(summary), tail=True)
    request['context_summary'] = summary
    current['content'] = latest
    for turn in reversed(history[-3:]):
        request['recent_turns'].insert(0, turn)
        if len(encode(request)) > MAX_BACKGROUND_CHARS:
            request['recent_turns'].pop(0)
            break
    return encode(request)


@dataclass(frozen=True)
class Result:
    revision: int
    provider: str
    text: str
    error: str | None = None
    receipt: dict | None = None


class DelegationCoordinator:
    """Single event-loop owner. Provider changes apply to subsequent dispatches."""

    def __init__(self, providers: dict[str, BackgroundModelProvider], selected: str, records=None, *, lookup_delay=0):
        self.providers = dict(providers)
        self.select(selected)
        self.revision = 0
        self.pending = None
        self.records = records
        self.record_task = None
        self.lookup_delay = lookup_delay

    def select(self, name):
        if not isinstance(name, str) or name not in self.providers:
            raise ValueError(f'Unknown S2 provider {name!r}')
        self.selected = name

    def control(self, message):
        """Handle browser controls on the same owner loop as result delivery."""
        if message.get("kind") == "select_background_model" and set(message) == {"kind", "provider"}:
            self.select(message["provider"])
            return {"kind": "background_model_selected", "provider": self.selected}
        if message == {"kind": "cancel_background_task"}:
            self.cancel()
            return {"kind": "background_task_retired", "revision": self.revision}
        raise ValueError("Unknown background task control")

    def cancel(self):
        self.revision += 1
        if self.record_task is not None:
            self.records.cancel(self.record_task)
            self.record_task = None
        if self.pending is not None:
            if self.pending.done() and not self.pending.cancelled():
                self.pending.exception()
            self.pending.cancel()
            self.pending = None

    def dispatch(self, question):
        if not isinstance(question, str) or not question.strip() or len(question) > MAX_BACKGROUND_CHARS:
            raise ValueError("A bounded question is required")
        self.cancel()
        provider = self.selected
        backend = self.providers[provider]
        revision = self.revision

        async def request():
            try:
                if getattr(backend, 'ask_async', None) is not None:
                    text = await backend.ask_async(question)
                else:
                    text = await asyncio.to_thread(lambda: ''.join(backend.ask_stream(question)))
                if not text.strip():
                    raise ValueError("Background provider returned an empty answer")
            except Exception as error:
                return Result(revision, provider, "", type(error).__name__)
            return Result(revision, provider, text)

        self.pending = asyncio.create_task(request())
        return revision

    def dispatch_lookup(self, project, field):
        if self.records is None:
            raise ValueError('No record service is configured')
        self.cancel()
        revision = self.revision
        identity = self.record_task = uuid4().hex
        record_revision = self.records.reserve(identity)

        async def request():
            provider = 'Record lookup'
            try:
                if self.lookup_delay:
                    await asyncio.sleep(self.lookup_delay)
                receipt = await asyncio.to_thread(self.records.read, identity, project, field,
                                                  record_revision)
                self.records.mark_ready(receipt)
            except Exception as error:
                return Result(revision, provider, '', type(error).__name__)
            text = f"The {receipt['field']} for {receipt['project']} is {receipt['value']}."
            return Result(revision, provider, text, receipt=receipt)

        self.pending = asyncio.create_task(request())
        return revision

    def is_current(self, result):
        """Recheck before TTS enqueue and again immediately before playback."""
        return (result.revision == self.revision and
                (result.receipt is None or self.records.deliverable(result.receipt)))

    def peek(self):
        task = self.pending
        if task is None or not task.done():
            return None
        result = task.result()
        return result if self.is_current(result) else None

    def poll(self):
        result = self.peek()
        if self.pending is not None and self.pending.done():
            self.pending = None
        return result
