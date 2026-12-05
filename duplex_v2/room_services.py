"""Launch the existing Gate C services on separate GPU steps in one allocation."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen


DEFAULT_ROOM_MINUTES = 15
MAX_ROOM_MINUTES = 60


def room_seconds(minutes, expiry=None, *, now=None):
    if type(minutes) is not int or not 1 <= minutes <= MAX_ROOM_MINUTES:
        raise ValueError("Room lifetime must be one to sixty minutes")
    seconds = minutes * 60
    if expiry is not None:
        if type(expiry) is not int:
            raise ValueError("Room expiry must be a Unix timestamp")
        seconds = min(seconds, expiry - (time.time() if now is None else now))
        if seconds <= 0:
            raise ValueError("The room has expired")
    return seconds


@dataclass(frozen=True)
class Lane:
    role: str
    gate: str
    image: Path
    model: Path
    ports: tuple[int, ...]
    extra: tuple[str, ...] = ()
    export: dict | None = None


def step_gpu():
    if os.environ.get('DUPLEX_ROOM_LANE') is None:
        return None
    devices = os.environ.get('SLURM_STEP_GPUS', '').split(',')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(devices) != 1 or not devices[0] or len(visible) != 1 or not visible[0]:
        raise ValueError('A room service step must own exactly one Slurm GPU')
    return devices[0]


def record_lane(output, gpu, ports, model, *, export=None):
    if gpu is None:
        return
    receipt = dict(role=os.environ['DUPLEX_ROOM_LANE'], gpu=gpu,
                   job=os.environ['SLURM_JOB_ID'], ports=list(ports), model=str(model), **(export or {}))
    pending = output / '.room-service.pending'
    pending.write_text(json.dumps(receipt) + '\n')
    pending.rename(output / 'room-service.json')


def serve_until_stopped(seconds):
    stop = os.environ.get('DUPLEX_ROOM_STOP')
    if not stop:
        time.sleep(seconds)
        return
    marker = Path(stop)
    while not marker.exists():
        time.sleep(.5)


def match_lanes(job, lanes, receipts):
    if ({row['role'] for row in receipts} != {lane.role for lane in lanes}
            or len(receipts) != len(lanes) or len({row['gpu'] for row in receipts}) != len(lanes)):
        raise ValueError('The room services did not bind distinct Slurm GPUs')
    for lane, row in zip(lanes, receipts, strict=True):
        if (row['role'], row['job'], row['ports'], row['model']) != (
                lane.role, job, list(lane.ports), str(lane.model)):
            raise ValueError('Room service identity or loopback port changed')
        if lane.export is not None and any(row.get(key) != value for key, value in lane.export.items()):
            raise ValueError('Room foreground export identity changed')


def is_trained_trial_identity(identity):
    digests = {'room_readiness_sha256', 'foreground_export_sha256', 'voice_reference_sha256', 'voice_permission_sha256'}
    if not isinstance(identity, dict) or type(identity.get('foreground_update')) is not int or identity['foreground_update'] < 1:
        return False
    if 'local_room_id' in identity:
        digests.add('foreground_restore_sha256')
        room_key, room_pattern = 'local_room_id', r'[a-f0-9]{32}'
    else:
        room_key, room_pattern = 'room_job', r'[0-9]+'
    return (identity.keys() == digests | {room_key, 'foreground_update'}
            and isinstance(identity[room_key], str) and re.fullmatch(room_pattern, identity[room_key]) is not None
            and all(isinstance(identity[key], str) and re.fullmatch(r'[a-f0-9]{64}', identity[key]) for key in digests))


def restored_foreground_identity(model, export):
    model = Path(model)
    path = model.parent / 'restore.json'
    raw = path.read_bytes()
    receipt = json.loads(raw)
    if (model.name != 'export' or receipt.get('bit_exact') is not True
            or not export or any(receipt.get(key) != value for key, value in export.items())):
        raise ValueError('Local foreground must match its bit-exact restore receipt')
    return dict(**export, foreground_restore_sha256=sha256(raw).hexdigest())


def local_room_identity(service, voice, room_id, ports):
    required = ('foreground_export_sha256', 'foreground_update', 'foreground_restore_sha256')
    if (service.get('schema') != 'duplex-v2-local-foreground-v1' or service.get('port') != 18131
            or not isinstance(service.get('served_model'), str)
            or not re.fullmatch(r'duplex-v2-foreground-[a-f0-9]{32}', service['served_model'])):
        raise ValueError('Expected a local foreground readiness receipt')
    ready = dict(schema='duplex-v2-local-room-v1', local_room_id=room_id, loopback_ports=ports,
                 services=[dict(service, role='foreground')])
    raw = (json.dumps(ready, sort_keys=True) + '\n').encode()
    identity = dict(local_room_id=room_id, room_readiness_sha256=sha256(raw).hexdigest(),
                    **{key: service.get(key) for key in required},
                    voice_reference_sha256=voice.get('sha256'), voice_permission_sha256=voice.get('permission_sha256'))
    if not is_trained_trial_identity(identity):
        raise ValueError('Expected the verified restored export and approved voice')
    return raw, identity


def trial_identity(ready, job, foreground_job, speaker_job, voice):
    """Bind the Mac trial to a trained foreground and the consented voice."""
    raw = ready.read_bytes()
    result = json.loads(raw)
    services = result['services']
    lanes = {row['role']: row for row in services}
    ports = {'worker': [18126], 'foreground': [18131], 'audio': [18127, 18128]}
    if (job != foreground_job or job != speaker_job or result['job'] != job
            or len(services) != 3 or lanes.keys() != ports.keys()
            or len({row['gpu'] for row in services}) != 3
            or any(row['job'] != job or row['ports'] != ports[row['role']] for row in services)):
        raise ValueError('Room readiness does not match the three requested service lanes')
    foreground = lanes['foreground']
    identity = dict(room_job=job, room_readiness_sha256=sha256(raw).hexdigest(),
                    foreground_export_sha256=foreground.get('foreground_export_sha256'),
                    foreground_update=foreground.get('foreground_update'),
                    voice_reference_sha256=voice['assistant_voice_reference_sha256'],
                    voice_permission_sha256=voice['assistant_voice_permission_sha256'])
    if not is_trained_trial_identity(identity):
        raise ValueError('A trained foreground export and the voice permission must be identified')
    return identity


def run(text_image, text_model, audio_image, speaker_model, listener_model, listener_deps, reference, output,
        *, tts_chunk_ramp=False, shared_text=False, foreground_candidate=None, model_register=False,
        room_minutes=DEFAULT_ROOM_MINUTES):
    room_seconds(room_minutes)
    audio_options = ('--listener-model', str(listener_model), '--listener-deps', str(listener_deps),
                     '--input-audio', str(reference))
    if tts_chunk_ramp:
        audio_options += ('--tts-chunk-ramp',)
    worker = Lane('worker', 'C-worker', text_image, text_model, (18126,))
    foreground = Lane('foreground', 'C-foreground', text_image, text_model, (18131,))
    if shared_text and (foreground_candidate or model_register):
        raise ValueError('A foreground candidate or register trial requires a separate foreground lane')
    foreground_options = ('--model-register',) if model_register else ()
    if foreground_candidate:
        from duplex_v2.sft_train import foreground_export_identity

        model, base, pin = foreground_candidate
        if (model / 'export-receipt.json').is_file():
            export = foreground_export_identity(model, pin)
        else:
            if model.resolve().parts[-3:] != ('models--' + pin[0].replace('/', '--'), 'snapshots', pin[1]):
                raise ValueError('Room foreground needs the pinned snapshot or a sealed foreground export')
            export = None
        foreground = Lane('foreground', 'C-foreground', text_image, model, (18131,),
                          foreground_options + ('--foreground-base', base), export)
    elif foreground_options:
        foreground = Lane('foreground', 'C-foreground', text_image, text_model, (18131,), foreground_options)
    audio = Lane('audio', 'C-speaker', audio_image, speaker_model, (18127, 18128), audio_options)
    lanes = (worker, audio) if shared_text else (worker, foreground, audio)
    job = os.environ.get('SLURM_JOB_ID')
    allocated = os.environ.get('SLURM_JOB_GPUS')
    if (not job or os.environ.get('SLURM_JOB_NUM_NODES') != '1'
            or (allocated and len(set(allocated.split(','))) < len(lanes))):
        raise ValueError(f'Room services require one Slurm node with {len(lanes)} allocated GPUs')
    if not all(path.exists() for path in (
            text_image, text_model, audio_image, speaker_model, listener_model, listener_deps, reference,
            foreground.model)):
        raise ValueError('Room services require already cached model, runtime and reference paths')
    output = output.absolute()
    output.mkdir(exist_ok=False)
    stop = output / '.stop'
    processes = []
    receipts = []
    try:
        for lane in lanes:
            parent = output / lane.role
            parent.mkdir()
            service = parent / 'service'
            receipts.append(service / 'room-service.json')
            command = ['srun', '--exclusive', '--exact', '--export=ALL', '-N1', '-n1', '-c8',
                       '--mem=110G', '--gpus=1', '--gpu-bind=single:1',
                       sys.executable, '-B', '-m', 'duplex_v2.launch', lane.gate,
                       '--image', str(lane.image), '--model', str(lane.model), '--out', str(service), *lane.extra]
            with (parent / 'step.log').open('x') as log:
                processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                  env=dict(os.environ, DUPLEX_ROOM_LANE=lane.role,
                                                           DUPLEX_ROOM_STOP=str(stop))))
        start_deadline = time.monotonic() + 1220
        while time.monotonic() < start_deadline:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError('A room service exited during startup. Inspect the lane logs.')
            if all(path.is_file() for path in receipts):
                break
            time.sleep(1)
        else:
            raise TimeoutError('Room services exceeded the startup window')
        published = [json.loads(path.read_text()) for path in receipts]
        match_lanes(job, lanes, published)
        for lane in lanes:
            for port in lane.ports:
                with urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as response:
                    if response.status != 200:
                        raise RuntimeError(f'The {lane.role} service did not pass the loopback health check')
        wall_cap = os.environ.get('SLURM_JOB_END_TIME')
        now = time.time()
        lifetime = room_seconds(room_minutes, int(wall_cap) if wall_cap else None, now=now)
        end = time.monotonic() + lifetime
        result = dict(job=job, services=published, hardware_audio_verified=False,
                      expires_at_unix=int(now + lifetime))
        pending = output / '.ready.pending'
        with pending.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
        pending.rename(output / 'ready.json')
        print(json.dumps(result), flush=True)
        while time.monotonic() < end:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError('A room service exited unexpectedly. Inspect the lane logs.')
            time.sleep(1)
    finally:
        stop.touch()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
