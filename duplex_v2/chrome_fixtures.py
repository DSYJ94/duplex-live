"""Generate and bind the synthetic caller-audio plan for the muted Chrome gate."""
import argparse
from array import array
import json
from math import prod
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave
from urllib.parse import urlsplit

from duplex_v2.retention import file_hash


RATE = 24_000
FRAME = 240
DIVISORS = (7, 11, 13, 17, 19, 23)
PENDING_ANSWER = 2_766_977
CLOUD_PROVIDERS = ('Gemini', 'GPT-6 Astra')


def reasoning_prompt(numbers):
    divisors = ('seven', 'eleven', 'thirteen', 'seventeen', 'nineteen', 'twenty-three')
    pairs = ', '.join(f'{number} mod {divisor}' for number, divisor in zip(numbers, divisors[:len(numbers)], strict=True))
    return f'Ask the worker for the least positive integer: {pairs}.'


SCRIPTS = {
    'ordinary': 'What is seven times six?',
    'hold-left': 'What is seven times',
    'hold-right': 'six?',
    'long-answer': 'Explain step by step why autumn leaves change colour. Give three clear reasons.',
    'barge': 'Actually, what is six times six?',
    'pending-work': reasoning_prompt(('three', 'four', 'five', 'six', 'seven', 'eight')),
    'pending-chatter': 'What is three times four?',
    'register': 'Check the inspection code for Cedar Beacon. Cedar, like the tree.',
    'redirect': 'Actually, check Birch Harbour instead.',
    'cancel': 'Stop that lookup, please.',
    'after-cancel': 'What is six plus two?',
}


def render(text, voice, work, rate=180):
    aiff, pcm = work / 'clip.aiff', work / 'clip.s16'
    subprocess.run(['/usr/bin/say', '-v', voice, '-r', str(rate), '-o', str(aiff), text], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(aiff), '-f', 's16le', '-ar', str(RATE),
                    '-ac', '1', str(pcm)], check=True)
    samples = array('h')
    samples.frombytes(pcm.read_bytes())
    if sys.byteorder != 'little':
        samples.byteswap()
    active = []
    for start in range(0, len(samples) - FRAME + 1, FRAME):
        section = samples[start:start + FRAME]
        if sum(sample * sample for sample in section) >= FRAME * (.004 * 32768) ** 2:
            active.append(start)
    if not active:
        raise ValueError('Synthetic fixture rendered no usable voice')
    start, end = max(0, active[0] - 2 * FRAME), min(len(samples), active[-1] + 3 * FRAME)
    return pcm.read_bytes()[2 * start:2 * end]


def save_audio(root, name, audio):
    path = root / f'{name}.wav'
    if path.exists():
        raise FileExistsError(path)
    duration_ms = len(audio) * 500 / RATE
    if not 0 < duration_ms <= 11_200:
        raise ValueError(f'{name} is {duration_ms:.0f} ms and leaves insufficient time for endpointing')
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        stream.writeframes(audio)
    if path.stat().st_size >= 2_000_000:
        raise ValueError('Synthetic fixture exceeds the browser limit')
    return dict(wav=path.name, wavSha256=file_hash(path), speechEndMs=duration_ms)


def integer_pattern(value, words=None):
    # Accept a plain integer or thousands separators, without matching a substring.
    numeral = r'[,\s]?'.join(f'{value:,}'.split(','))
    alternatives = [numeral]
    if words:
        alternatives.append(words)
    return r'\b(?:' + '|'.join(alternatives) + r')\b'


def plan(assets):
    def speak(label, asset, **extra):
        return dict(action='speak', label=label, **assets[asset], **extra)

    def expect(label, kind, *, since=None, same_capture=False, text=None, timeout=20_000, continuing=None, **limits):
        match = dict(kind=kind)
        if text:
            match['textRegex'] = text
        if continuing is not None:
            match['continuing'] = continuing
        step = dict(action='expect', label=label, match=match, timeoutMs=timeout, **limits)
        if since:
            step['fromLabel'] = since
        if same_capture:
            step['sameCapture'] = True
        return step

    def playout(label, source, **limits):
        return expect(label, 'playout_scheduled', since=source, same_capture=True, **limits)

    def reply(label, source, text):
        return expect(label, 'foreground_result', since=source, same_capture=True, text=text)

    ordinary = integer_pattern(42, 'forty[ -]two')
    pending = integer_pattern(PENDING_ANSWER)
    steps = [
        dict(action='mic', label='open-mic', enabled=True),
        speak('ordinary', 'ordinary'),
        playout('ordinary-playout', 'ordinary', maxLatencyMs=550),
        reply('ordinary-answer', 'ordinary', ordinary),
        speak('hesitation', 'hesitation'),
        reply('hesitation-answer', 'hesitation', ordinary),
        playout('hesitation-playout', 'hesitation', continuing=False),
        speak('barge-initial', 'long-answer'),
        playout('barge-initial-playout', 'barge-initial'),
        speak('barge', 'barge', expectCutoff=True),
        reply('barge-answer', 'barge', integer_pattern(36, 'thirty[ -]six')),
        playout('barge-playout', 'barge'),
        speak('pending-input', 'pending-work'),
        expect('pending-dispatch', 'background_started'),
        dict(action='select', label='select-gemini', provider='Gemini'),
        speak('side-input', 'pending-chatter'),
        reply('side-answer', 'side-input', integer_pattern(12, 'twelve')),
        expect('pending-result', 'background_result', text=pending, timeout=30_000),
        speak('switch-repeated-input', 'pending-work'),
        expect('switch-repeated', 'background_started'),
        expect('switch-repeated-result', 'background_result', text=pending, timeout=30_000),
        speak('redirect-original-input', 'register'),
        expect('redirect-original', 'background_started'),
        speak('redirect-input', 'redirect'),
        expect('redirect-replacement', 'background_started'),
        expect('redirect-result', 'background_result', text=r'\bamber[ -]+(?:nine|9)\b', timeout=30_000),
        speak('cancel-original-input', 'register'),
        expect('cancel-original', 'background_started'),
        speak('cancel-input', 'cancel'),
        expect('cancel-retired', 'background_task_retired'),
        speak('post-cancel-input', 'after-cancel'),
        reply('post-cancel-answer', 'post-cancel-input', integer_pattern(8, 'eight')),
        dict(action='forbid', label='no-cancel-delivery', since='cancel-retired',
             match=dict(kind='background_result'), timeoutMs=10_200),
        dict(action='mic', label='close-mic', enabled=False),
        dict(action='mic', label='reopen-mic', enabled=True),
        speak('after-restart-input', 'ordinary'),
        reply('after-restart-answer', 'after-restart-input', ordinary),
    ]
    return dict(steps=steps, requireTurnReceipts=True, gateC=dict(
        foregroundExportSha256=None,
        ordinary=['ordinary-playout'], hesitation='hesitation',
        barge=dict(input='barge', reply='barge-answer', playout='barge-playout'),
        pending=dict(dispatch='pending-dispatch', input='side-input', reply='side-answer', delivered='pending-result'),
        redirect=dict(original='redirect-original', replacement='redirect-replacement', delivered='redirect-result'),
        cancel=dict(original='cancel-original', retired='cancel-retired'),
        switch=dict(original='pending-dispatch', originalInput='pending-input', selection='select-gemini',
                    originalResult='pending-result', repeated='switch-repeated',
                    repeatedInput='switch-repeated-input', repeatedResult='switch-repeated-result')))


def generate(output, voice):
    if (not 0 < PENDING_ANSWER < prod(DIVISORS)
            or tuple(PENDING_ANSWER % divisor for divisor in DIVISORS) != (3, 4, 5, 6, 7, 8)):
        raise ValueError('Generated reasoning fixture has the wrong expected answer')
    output.mkdir(mode=0o700)
    with TemporaryDirectory(dir=output) as work:
        rates = {'pending-work': 225}
        rendered = {name: render(text, voice, Path(work), rates.get(name, 180))
                    for name, text in SCRIPTS.items()}
    left, right = rendered.pop('hold-left'), rendered.pop('hold-right')
    start = len(left) * 500 / RATE
    rendered['hesitation'] = left + bytes(2 * 2 * RATE) + right
    assets = {name: save_audio(output, name, audio) for name, audio in rendered.items()}
    assets['hesitation']['pause'] = [start, start + 2000]
    template = output / 'plan-template.json'
    with template.open('x') as stream:
        json.dump(plan(assets), stream, indent=2)
    receipt = dict(voice=voice, renderer='macOS say', sample_rate=RATE, assets=assets, scripts=SCRIPTS,
                   plan_template_sha256=file_hash(template), room_run=False)
    with (output / 'fixtures.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)


def bind(root, readiness, out, cloud_provider='Gemini', origin=None):
    if cloud_provider not in CLOUD_PROVIDERS:
        raise ValueError('Select a supported cloud worker for the muted gate')
    if out.parent.resolve() != root.resolve():
        raise ValueError('Keep the bound plan next to its sealed audio')
    receipt = json.loads((root / 'fixtures.json').read_bytes())
    template = root / 'plan-template.json'
    if file_hash(template) != receipt['plan_template_sha256']:
        raise ValueError('The muted plan template changed')
    for item in receipt['assets'].values():
        path = root / item['wav']
        if path.parent != root or file_hash(path) != item['wavSha256']:
            raise ValueError('Synthetic audio differs from the fixture receipt')
    runtime = json.loads(readiness.read_bytes())
    if origin is not None:
        parsed = urlsplit(origin)
        if (parsed.scheme != 'https' or not parsed.hostname or parsed.username is not None
                or parsed.path or parsed.query or parsed.fragment
                or runtime.get('schema') != 'duplex-v2-local-room-v1'):
            raise ValueError('HTTPS replay requires an exact TLS origin and local room readiness')
    foreground, = (row for row in runtime['services'] if row['role'] == 'foreground')
    digest = foreground.get('foreground_export_sha256', '')
    if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('Bind the plan to a trained foreground export')
    chosen = json.loads(template.read_bytes())
    gate = chosen['gateC']
    gate.update(foregroundExportSha256=digest, roomReadinessSha256=file_hash(readiness), cloudProvider=cloud_provider)
    if origin is not None:
        restore = foreground.get('foreground_restore_sha256', '')
        room_id = runtime.get('local_room_id', '')
        if not re.fullmatch('[a-f0-9]{64}', restore) or not re.fullmatch('[a-f0-9]{32}', room_id):
            raise ValueError('HTTPS replay needs a readiness receipt bound to the restored export')
        gate.update(roomOrigin=origin, foregroundRestoreSha256=restore, localRoomId=room_id)
    selection, = (step for step in chosen['steps'] if step['label'] == gate['switch']['selection'])
    if selection['action'] != 'select':
        raise ValueError('The muted gate switch must name a provider selection step')
    selection['provider'] = cloud_provider
    with out.open('x') as stream:
        json.dump(chosen, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    renderer = commands.add_parser('render')
    renderer.add_argument('output', type=Path)
    renderer.add_argument('--voice', default='Daniel')
    binder = commands.add_parser('bind')
    for name in ('fixtures', 'ready', 'output'):
        binder.add_argument(name, type=Path)
    binder.add_argument('--cloud-provider', choices=CLOUD_PROVIDERS, default='Gemini')
    binder.add_argument('--origin', help='Exact HTTPS origin of the local-services endpoint')
    args = parser.parse_args()
    if args.mode == 'render':
        generate(args.output, args.voice)
    else:
        bind(args.fixtures, args.ready, args.output, args.cloud_provider, args.origin)


if __name__ == '__main__':
    main()
