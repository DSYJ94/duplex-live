"""A multi-turn policy boundary for colocated vLLM rollout workers."""

import asyncio
from contextlib import asynccontextmanager
import re


class RolloutPolicy:
    """Keep all turns in an episode on the same committed weight version.

    Route the agent loop through episode(). The worker engine should be private
    to this loop and its weight-transfer client.
    """

    def __init__(self, engine, run_id):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', run_id):
            raise ValueError('Expected a stable rollout training run ID')
        self._engine = engine
        self._run_id = run_id
        self._publish_lock = asyncio.Lock()
        self._episodes = asyncio.Condition()
        self._active = 0
        self._version = None
        self._step = -1

    @asynccontextmanager
    async def episode(self):
        async with self._episodes:
            version = self._version
            if version is None:
                raise RuntimeError('Rollout inference has no available committed weights')
            self._active += 1
        try:
            yield version
        finally:
            async with self._episodes:
                self._active -= 1
                self._episodes.notify_all()

    async def publish(self, step, transfer_full, verify_weights):
        """Publish only after a complete transfer and readback.

        transfer_full performs the whole native weight-transfer transaction.
        verify_weights can read the inference workers while requests are paused.
        A failed attempt leaves admission closed. A retry must resend the full
        transaction, including any weights sent before the failure.
        """
        if type(step) is not int:
            raise ValueError('Expected an integer trainer step')
        async with self._publish_lock:
            if step <= self._step:
                raise ValueError('Rollout trainer steps must increase')
            version = f'{self._run_id}-step-{step}'
            async with self._episodes:
                self._version = None
                await self._episodes.wait_for(lambda: self._active == 0)
            engine = self._engine
            await engine.pause_generation(mode='wait', clear_cache=True)
            await transfer_full()
            if await verify_weights() is not True:
                raise RuntimeError('Rollout weight verification failed while generation was paused')
            if await engine.reset_prefix_cache(reset_connector=True) is not True:
                raise RuntimeError('Rollout prefix cache did not reset')
            await engine.update_weight_version(version)
            if await engine.get_weight_version() != version:
                raise RuntimeError('vLLM did not acknowledge the expected rollout version')
            await engine.resume_generation()
            async with self._episodes:
                self._step = step
                self._version = version
            return version


def tokens_for_version(completion, version):
    """Admit a final, non-streamed vLLM completion for the episode's policy."""
    tokens = completion.token_ids
    spans = completion.weight_versions
    if not tokens or not spans or len(spans) != 1:
        raise ValueError('Rollout tokens lack a single verified policy version')
    span = spans[0]
    if (span.start, span.end, span.version) != (0, len(tokens), version):
        raise ValueError('Rollout tokens do not match the episode policy version')
    return tokens
