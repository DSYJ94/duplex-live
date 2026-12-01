"""Run the pinned DuplexOmni author stack on a single two-GPU allocation."""
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
import zipfile
from email.parser import BytesParser


S2_MODEL = 'duplex-native-record-fixture'


def torch_command(container, site, python, *args):
    """Keep the wheel's libtorch ahead of the container's older shared libraries."""
    entry = 'export LD_LIBRARY_PATH="$1:${LD_LIBRARY_PATH:-}"; shift; exec "$@"'
    return [*container, '/bin/sh', '-c', entry, '_', str(Path(site) / 'torch/lib'), python, '-B', *map(str, args)]


@contextmanager
def record_worker(out, records):
    from evals.recovery_worker import RecordWorld, project_identified_by_user

    world = RecordWorld(records)
    requests = count(1)

    class Worker(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            size = int(self.headers.get('Content-Length', 0))
            if self.path != '/v1/chat/completions' or not 0 < size <= 64_000:
                self.send_error(400)
                return
            request = json.loads(self.rfile.read(size))
            if request.get('model') != S2_MODEL or request.get('stream') is not True:
                self.send_error(400)
                return
            contexts = [message['content'] for message in request['messages'] if message['role'] == 'user']
            transcript = '\n'.join(re.findall(r'^\[User\]:\s*(.*)$', contexts[-1], re.MULTILINE)) if contexts else ''
            transcript = re.sub(r'\bHarbor\b', 'Harbour', transcript, flags=re.IGNORECASE)
            found = [name for name in records if project_identified_by_user([{'role': 'user', 'text': transcript}], name)]
            identity = f'a2-record-{next(requests)}'
            arrival = time.monotonic()
            receipt = None
            content = 'No register value was verified. Ask the user to clarify if needed.'
            if len(found) == 1 and 'inspection code' in transcript.casefold():
                receipt = world.read(identity, found[0], 'inspection code')
                content = f"The verified inspection code for {receipt['project']} is {receipt['value']}."
            with (out / 'worker.jsonl').open('a') as log:
                log.write(json.dumps(dict(request=identity, kind='received', receipt=receipt, at_s=arrival)) + '\n')
            time.sleep(4)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            chunk = dict(id=identity, object='chat.completion.chunk', created=int(time.time()), model=S2_MODEL,
                         choices=[dict(index=0, delta=dict(role='assistant', content=f'【{content}】'), finish_reason='stop')])
            sent = False
            try:
                self.wfile.write(f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'.encode())
                sent = True
            except (BrokenPipeError, ConnectionResetError):
                pass
            with (out / 'worker.jsonl').open('a') as log:
                log.write(json.dumps(dict(request=identity, kind='completed', response_sent=sent,
                                          at_s=time.monotonic())) + '\n')

    with ThreadingHTTPServer(('127.0.0.1', 0), Worker) as service:
        thread = threading.Thread(target=service.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{service.server_port}/v1'
        finally:
            service.shutdown()
            thread.join()


def pinned_build(build, config):
    report = json.loads((build / 'build.json').read_text())
    source = build / 'source'
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != config['duplexomni_source_commit'] or commit != report['source_commit']:
        raise ValueError('The native stack and built wheel must use the pinned author revision')
    wheel = build / Path(report['wheel']).name
    with wheel.open('rb') as artifact:
        if file_digest(artifact, 'sha256').hexdigest() != report['sha256']:
            raise ValueError('Built DuplexOmni wheel digest changed')
    with zipfile.ZipFile(wheel) as archive:
        metadata, = [name for name in archive.namelist() if name.endswith('.dist-info/METADATA')]
        data = BytesParser().parsebytes(archive.read(metadata), headersonly=True)
    version = f'0+duplexomni.{commit[:12]}.cu130'
    if (data['Name'] != 'vllm' or data['Version'] != version
            or report['wheel_version'] not in (version.removesuffix('.cu130'), version)):
        raise ValueError('Built DuplexOmni wheel name or CUDA 13 version differs')
    report['installed_version'] = version
    return source, wheel, report


def prepare_runtime(image, build, output, config, install_receipt=None, dependencies=None):
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Prepare the native dependency environment in a CPU allocation')
    source, wheel, report = pinned_build(build, config)
    requirements = source / 'inference_framework/vllm_qwen3_omni/requirements/cuda.txt'
    output.mkdir(exist_ok=False)
    python = str(build / 'venv/bin/python')
    command = ['apptainer', 'exec', '--cleanenv', '--bind', '/projects,/lus',
               '--env', f'PIP_CACHE_DIR={build.parent.parent / "build-wheels/pip-cache"}', str(image), python, '-B']
    packages = output / 'packages.json'
    if install_receipt is None:
        subprocess.run([*command, '-m', 'pip', '--disable-pip-version-check', 'install', '--only-binary=:all:',
                        '--timeout', '30', '--retries', '2', '--extra-index-url',
                        'https://download.pytorch.org/whl/cu130', '--report', str(packages),
                        '-r', str(requirements), str(wheel), 'torch==2.9.1+cu130', 'websockets'],
                       check=True, timeout=1500)
    else:
        packages.write_bytes(install_receipt.read_bytes())
    package_report = json.loads(packages.read_text())
    entries = [entry for entry in package_report['install'] if entry['metadata']['name'] == 'vllm']
    if (len(entries) != 1 or entries[0]['metadata']['version'] != report['installed_version']
            or entries[0]['download_info']['archive_info']['hashes']['sha256'] != report['sha256']):
        raise ValueError('The dependency receipt does not show installation of the pinned wheel')
    check = ("import importlib.metadata as m, importlib.util, pathlib; "
             "modules={'fastapi', 'uvicorn', 'python_multipart', 'requests', 'transformers', 'openai', 'websockets', 'msgspec'}; "
             "missing=sorted(name for name in modules if importlib.util.find_spec(name) is None); "
             "assert not missing, missing; "
             "assert m.version('torch') == '2.9.1+cu130', m.version('torch'); "
             "assert m.version('vllm') == " + repr(report['installed_version']) + ", m.version('vllm'); "
             "print(pathlib.Path(importlib.util.find_spec('vllm').origin).resolve().parent.parent)")
    site = subprocess.check_output([*command, '-c', check], text=True).strip()
    if not Path(site).resolve().is_relative_to((build / 'venv').resolve()):
        raise ValueError('The installed vLLM fork is outside the isolated venv')
    runtime = dict(wheel_sha256=report['sha256'], vllm_site=site, vllm_version=report['installed_version'],
                   source_commit=report['source_commit'])
    proof = ("import torch, vllm; "
             "assert torch.__version__ == '2.9.1+cu130' and hasattr(torch._C, '_functionalization'); "
             "from transformers import AutoProcessor")
    container = command[:-3]
    if dependencies is not None:
        pin = config['duplexomni_torchao']
        with (dependencies / pin['wheel']).open('rb') as artifact:
            if file_digest(artifact, 'sha256').hexdigest() != pin['sha256']:
                raise ValueError('Unexpected TorchAO dependency wheel')
        overlay = str((dependencies / 'site').resolve())
        container += ['--env', f'PYTHONPATH={overlay}']
        proof += ("; import importlib.metadata, pathlib, torchao; "
                  f"assert importlib.metadata.version('torchao') == {pin['version']!r}; "
                  f"assert pathlib.Path(torchao.__file__).resolve().is_relative_to(pathlib.Path({overlay!r}))")
        runtime.update(torchao_site=overlay, torchao_wheel_sha256=pin['sha256'])
    subprocess.run(torch_command([*container, str(image)], site, python, '-c', proof), check=True, timeout=90)
    (output / 'runtime.json').write_text(json.dumps(runtime, indent=2) + '\n')


def run(image, client_image, build, runtime, model, audio, lookup, followup, output, config, ready_server, launcher):
    from evals import cuda_linker_path

    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if not os.environ.get('SLURM_JOB_ID') or not all(devices) or len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError('Native DuplexOmni requires one Slurm job with two visible GPUs')
    if model.name != config['assets']['A2'][1]:
        raise ValueError('Expected the pinned combined DuplexOmni snapshot')
    source, _, report = pinned_build(build, config)
    installed = json.loads((runtime / 'runtime.json').read_text())
    if installed['wheel_sha256'] != report['sha256'] or installed['source_commit'] != report['source_commit']:
        raise ValueError('The installed runtime does not match the author build')
    for port in (19999, 20000, 21000, 8765):
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1', port)) == 0:
                raise OSError(f'Native benchmark port {port} already in use')

    output.mkdir(exist_ok=False)
    target = Path(installed['vllm_site'])
    overlay = installed.get('torchao_site')
    if overlay and installed.get('torchao_wheel_sha256') != config['duplexomni_torchao']['sha256']:
        raise ValueError('The package overlay differs from the pinned TorchAO build')
    package_path = f'{overlay}:{target}' if overlay else str(target)
    python = str(build / 'venv/bin/python')
    isolated = ['apptainer', 'exec', '--cleanenv', '--bind', '/projects,/lus']
    driver = None

    def command(device, env, *args):
        config_env = dict(PYTHONPATH=package_path, VLLM_ROOT=str(target), HF_HUB_OFFLINE='1',
                          TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES=device, **env)
        if driver is not None:
            config_env['TRITON_LIBCUDA_PATH'] = driver
        flags = [flag for key, value in config_env.items() for flag in ('--env', f'{key}={value}')]
        return torch_command([*isolated, '--nv', *flags, str(image)], target, python, *args)

    driver = subprocess.check_output(command(devices[0], {}, Path(cuda_linker_path.__file__), '--out', output / 'driver'),
                                     text=True, timeout=90).strip()
    base = source / 'inference_framework/realtime_serving'
    core = base / 'serving_core'
    thinker = command(devices[0], dict(THINKER_HOST='127.0.0.1', THINKER_MODEL=str(model), THINKER_TP='1',
                                       THINKER_MAX_MODEL_LEN='8192', THINKER_HIDDEN_STORE_DIR='0'),
                      core / 'server_thinker.py')
    talker = command(devices[1], dict(TALKER_HOST='127.0.0.1', TALKER_MODEL=str(model), TALKER_TP='1',
                                      TALKER_MTP_SPLIT_ENGINE='0', TALKER_MTP_PROFILE='0'),
                     core / 'server_talker.py', '--tp', 1)
    proof = ("import pathlib, sys, torch, vllm, vllm._C; from transformers import AutoProcessor; "
             "from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb; "
             "assert torch.__version__ == '2.9.1+cu130' and torch.cuda.device_count() == 1; "
             "assert pathlib.Path(vllm.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve()); "
             "assert hasattr(torch._C, '_functionalization'); "
             "x=torch.ones((1,16,2,64),device='cuda',dtype=torch.bfloat16); "
             "cos=torch.ones((16,32),device='cuda',dtype=x.dtype); "
             "assert torch.equal(apply_rotary_emb(x,cos,torch.zeros_like(cos)),x); "
             "print(torch.cuda.get_device_name())")
    for device in devices:
        subprocess.run(command(device, {}, '-c', proof, target), timeout=90, check=True)
    with ExitStack() as stack:
        worker = stack.enter_context(record_worker(output, config['live_fixture_records']))
        orch = command('', dict(ORCH_HOST='127.0.0.1'), core / 'server_orchestrator.py')
        bridge = command('', dict(S1_MODEL_NAME=str(model), S1_SYSTEM_PROMPT='You are a helpful English-speaking assistant.',
                                  S2_THINK_BASE_URL=worker, S2_MODEL_NAME=S2_MODEL),
                         base / 'omni_realtime_server.py', '--host', '127.0.0.1')
        for label, port, service, health in [('thinker', 19999, thinker, '/health'),
                ('talker', 20000, talker, '/health'), ('orchestrator', 21000, orch, '/health'),
                ('bridge', 8765, bridge, None)]:
            folder = output / label
            folder.mkdir()
            stack.enter_context(ready_server(service, port, folder, health=health))
        client = [*isolated, str(client_image), 'python', '-B', str(launcher), 'A2-native-client']
        ordinary = subprocess.run([*client, '--input-audio', str(audio), '--out', str(output / 'ordinary')],
                                  check=False, timeout=120)
        codes = {'ordinary': ordinary.returncode}
        if lookup:
            extra = ['--followup-audio', str(followup)] if followup else []
            register = subprocess.run([*client, '--input-audio', str(lookup), '--out', str(output / 'register'), *extra],
                                      check=False, timeout=120)
            codes['register'] = register.returncode
    (output / 'native.json').write_text(json.dumps(dict(source_commit=report['source_commit'], wheel_sha256=report['sha256'],
        snapshot=model.name, possible_output_stretch_to_ms=480, worker_is_local_fixture=True,
        replay_exit_codes=codes), indent=2) + '\n')
    if any(codes.values()):
        raise RuntimeError('A native replay failed. See its wire capture and service logs.')
