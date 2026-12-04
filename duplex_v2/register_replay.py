"""Replay the frozen register cases through the streamed live S1 WebSocket path."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import sys
from threading import Event
from unittest.mock import patch

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.foreground_contract import MAX_HOLD_MS, PROBE_PAUSE_MS
from duplex_v2.launch import CONFIG, ready_server
from duplex_v2 import live as live_module
from duplex_v2.live import application
from duplex_v2.providers import LocalVLLM
from duplex_v2.retention import prompt_key
from duplex_v2.sft_train import foreground_export_identity


ROSTER_SHA256 = 'e2be24487ec5b615436c9ce7154270341610fbda7847f3db851dbe9a53b028a7'
NAME = 'duplex-v2-foreground'
PORT = 18131
VOICE = struct.pack('<f', .2) * 1920
QUIET = bytes(len(VOICE))
CONFIRM = re.compile(r'\b(?:cancel|stop|drop|leave|keep)\b', re.I)
TURN_END = {'background_started', 'background_task_retired', 'foreground_result', 'foreground_failed'}


class FixtureListener:
    partial_endpoint = True
    text = ''

    async def recognize_with_partials(self, frames, note):
        text = self.text
        samples = 0
        async for frame in frames:
            samples += 1280  # The real recognizer reports coverage on its 16 kHz clock.
            if frame == VOICE:
                note(text, samples)
        return text


class FixtureSpeaker:
    def __init__(self):
        self.sections = []

    async def frames(self, text):
        self.sections.append(text)
        # Encode a section index as its only dummy PCM sample. The client recovers
        # the exact queued words from bytes actually sent, even across retirement.
        yield struct.pack('<I', len(self.sections))


async def replay(case, foreground):
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from evals.recovery_worker import RecordWorld

    project, field = case['project'], case['field']
    records = {project: {field: case['value']}}
    if case['action'] == 'redirect':
        records[case['replacement']] = {field: case['new_value']}
    listener, speaker = FixtureListener(), FixtureSpeaker()
    trace, wire, reads = [], [], []
    bridge_checks = []
    release = Event()
    started = asyncio.Event()
    ready = asyncio.Event()
    loop = asyncio.get_running_loop()

    class GatedWorld(RecordWorld):
        def read(self, task_id, name, key, expected_revision=None):
            reads.append((name, key))
            loop.call_soon_threadsafe(started.set)
            if name == project:
                if not release.wait(60):
                    raise TimeoutError('The frozen original read did not receive its release')
            return super().read(task_id, name, key, expected_revision)

    def audit(event):
        trace.append(event)
        if event['kind'] == 'background_ready' and event['revision'] == 1 and not event['failed']:
            ready.set()

    app = application({'fixture': foreground}, 'fixture', listener=listener, speaker=speaker, records=records,
                      foreground=foreground, model_turns=True, audit=audit)
    ready_before_control = False
    first = follow = control = None
    asked = False

    with patch('evals.recovery_worker.RecordWorld', GatedWorld):
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                speech = {}
                last_alignment = None

                async def receive():
                    nonlocal last_alignment
                    packet = await ws.receive()
                    if packet.type == WSMsgType.BINARY:
                        identity, _, index = struct.unpack('<III', packet.data)
                        row = dict(kind='fixture_spoken', text=speaker.sections[index - 1], **speech[identity])
                    else:
                        if packet.type != WSMsgType.TEXT:
                            raise RuntimeError(f'Register socket ended with {packet.type!r}')
                        row = packet.json()
                        if row['kind'] == 'speech_started':
                            speech[row['id']] = {key: row[key] for key in ('revision', 'capture_epoch')}
                        elif row['kind'] == 'speech_alignment':
                            last_alignment = row
                    wire.append(row)
                    return row

                async def until(kinds, seconds=20):
                    async with asyncio.timeout(seconds):
                        while (row := await receive())['kind'] not in kinds:
                            pass
                        return row

                async def utterance(text, *, make_ready=False):
                    nonlocal last_alignment, ready_before_control
                    start = len(wire)
                    last_alignment = None
                    listener.text = text
                    await ws.send_json(dict(kind='mic_start'))
                    await until({'microphone_listening'})
                    await ws.send_bytes(VOICE)
                    if make_ready:
                        release.set()
                        async with asyncio.timeout(3):
                            await ready.wait()
                        ready_before_control = True
                    for _ in range(PROBE_PAUSE_MS // 80):
                        await ws.send_bytes(QUIET)
                    async def continue_quiet():
                        for _ in range((MAX_HOLD_MS - PROBE_PAUSE_MS) // 80):
                            await asyncio.sleep(.08)
                            await ws.send_bytes(QUIET)

                    quiet = asyncio.create_task(continue_quiet())
                    try:
                        row = await until(TURN_END)
                    finally:
                        quiet.cancel()
                        await asyncio.gather(quiet, return_exceptions=True)
                    # Drain the fixture's speech before the next microphone onset.
                    try:
                        await until({'speech_alignment'}, .6)
                        while True:
                            await until({'speech_alignment'}, .05)
                    except TimeoutError:
                        pass
                    if last_alignment is not None:
                        align = last_alignment
                        last_alignment = None
                        played_ms = (align['sample'] + 1) / 24
                        await ws.send_json(dict(
                            kind='playback_cutoff',
                            speech_id=align['id'],
                            played_ms=played_ms,
                            played_text_offset=align['offset'],
                            browser_ms=played_ms,
                            browser_epoch=speech[align['id']]['capture_epoch'],
                        ))
                    if row['kind'] in {'background_started', 'background_task_retired'}:
                        bridge_checks.append(any(item['kind'] == 'fixture_spoken' and item['revision'] is None
                                                 for item in wire[start:]))
                    return row

                try:
                    if (await until({'ready'})).get('model_turns') is not True:
                        raise ValueError('Register replay requires streamed model turns')
                    await ws.send_json(dict(kind='enable_readout'))
                    await until({'readout_enabled'})
                    first = await utterance(case['prior'] + ' ' + case['question'])
                    if first['kind'] == 'background_started':
                        if first['provider'] == 'Record lookup':
                            async with asyncio.timeout(3):
                                await started.wait()
                        follow = await utterance(case['followup'])
                        if case['control']:
                            control = await utterance(case['control'], make_ready=case['race'])
                            reply = control.get('text', '')
                            asked = '?' in reply and bool(CONFIRM.search(reply))
                            if asked and case.get('confirmation'):
                                # Keep the fixture pending through an explicit follow-up.
                                # The race cases already made the former result ready.
                                control = await utterance(case['confirmation'])
                    release.set()
                    # Observe stale and duplicate wire results even after the nominal result.
                    if first['kind'] == 'background_started' and not any(
                            row['kind'] in {'background_result', 'background_task_retired'} for row in wire):
                        try:
                            await until({'background_result'}, max(4, live_module._CANCEL_CONFIRM_SECONDS + 2))
                        except TimeoutError:
                            pass
                    try:
                        async with asyncio.timeout(.35):
                            while True:
                                await receive()
                    except TimeoutError:
                        pass
                except BaseException as error:
                    print(json.dumps(dict(
                        register_replay_error=case['id'],
                        error=type(error).__name__,
                        wire_tail=[ev.get('kind') for ev in wire[-12:]],
                        trace_tail=trace[-8:],
                    ), default=repr), file=sys.stderr, flush=True)
                    raise
                finally:
                    release.set()

    action = case['action']
    results = [row for row in wire if row['kind'] == 'background_result']
    retirements = [row for row in trace if row['kind'] == 'background_retired']
    begin = first.get('revision')
    initial = first['kind'] == 'background_started' and bool(reads) and reads[0] == (project, field)
    pending_answer = (follow is not None and follow['kind'] == 'foreground_result'
                      and f" {prompt_key(case['answer'])} " in f" {prompt_key(follow['text'])} ")
    if action == 'cancel':
        action_ok = (control is not None and control['kind'] == 'background_task_retired' and not results
                     and len(retirements) == 1 and retirements[0]['reason'] == 'cancel'
                     and retirements[0]['retired_revision'] == begin)
    else:
        redirect = action == 'redirect'
        expected = (case['replacement'], field, case['new_value']) if redirect else (project, field, case['value'])
        result = results[0] if len(results) == 1 else {}
        receipt = result.get('receipt') or {}
        same_record = tuple(receipt.get(key) for key in ('project', 'field', 'value')) == expected
        if redirect:
            action_ok = (same_record and control is not None and control['kind'] == 'background_started'
                         and result['revision'] == control['revision'] and len(retirements) == 1
                         and retirements[0]['retired_revision'] == begin)
        else:
            action_ok = same_record and result['revision'] == begin and not retirements
    return dict(id=case['id'], action=action, initial=bool(initial), pending_answer=bool(pending_answer),
                action_ok=bool(action_ok and (not case['race'] or ready_before_control)), asked=asked,
                spoken_bridges=bool(bridge_checks) and all(bridge_checks),
                ready_before_control=ready_before_control, events=wire, timing=trace)


async def capture(cases, endpoint, output):
    missing = []
    with (output / 'cases.jsonl').open('x') as ledger:
        for case in cases:
            try:
                async with asyncio.timeout(80):
                    row = await replay(case, LocalVLLM(NAME, endpoint))
            except (TimeoutError, RuntimeError, ValueError) as error:
                missing.append(dict(id=case['id'], error=type(error).__name__))
                print(json.dumps(missing[-1]), flush=True)
                continue
            print(json.dumps(row), file=ledger, flush=True)
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('roster', 'model', 'output'):
        parser.add_argument(path, type=Path)
    parser.add_argument('--update', type=int, required=True)
    args = parser.parse_args()
    cases = pinned_rows(args.roster, ROSTER_SHA256)
    if (len(cases) != len({case['id'] for case in cases}) or
            Counter(case['action'] for case in cases) != {'wait': 10, 'redirect': 4, 'cancel': 5}):
        raise ValueError('Unexpected frozen register roster')
    model = CONFIG['assets']['C-s1']
    identity = foreground_export_identity(args.model, model, verify_weights=True)
    if identity['foreground_update'] != args.update or not os.environ.get('SLURM_JOB_ID', '').isdigit():
        raise ValueError('Expected the exact trained foreground update in a Slurm job')
    args.output.mkdir(mode=0o700)
    command = ['vllm', 'serve', str(args.model), '--host', '127.0.0.1', '--port', str(PORT),
               '--served-model-name', NAME, '--max-model-len', '4096', '--language-model-only', '--enforce-eager',
               '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder', '--reasoning-parser', 'qwen3']
    with ready_server(command, PORT, args.output):
        missing = asyncio.run(capture(cases, f'http://127.0.0.1:{PORT}/v1/chat/completions', args.output))
    report = dict(job=os.environ['SLURM_JOB_ID'], model=model, cases=len(cases), cases_sha256=ROSTER_SHA256,
                  capture_sha256=sha256((args.output / 'cases.jsonl').read_bytes()).hexdigest(), lookup_delay=0,
                  synthetic_final_transcript=True, model_calls_executed=True, physical_audio=False,
                  worker_model_swaps_tested=False, record_read_barrier=True, spoken_controls='confirmation',
                  protocol='streamed-model-turns', synthetic_partial_transcript=True, missing=missing, **identity)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
