"""Conversation-scoped S2 selection and revision-aware async result delivery."""
import asyncio
from dataclasses import dataclass
from uuid import uuid4

from serving.delegation.backends import BrainBackend as BackgroundModelProvider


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
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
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

    def poll(self):
        task = self.pending
        if task is None or not task.done():
            return None
        self.pending = None
        result = task.result()
        return result if self.is_current(result) else None
