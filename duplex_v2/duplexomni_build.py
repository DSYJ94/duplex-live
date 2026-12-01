"""Build the pinned DuplexOmni vLLM fork for GH200 in an isolated environment."""
import hashlib
import json
import os
import subprocess


def build(image, source, torch_wheel, output, config):
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Build the fork inside a bounded Isambard allocation')
    commit = config['duplexomni_source_commit']
    actual = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != commit:
        raise ValueError('DuplexOmni source revision changed')
    with torch_wheel.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != config['duplexomni_torch']['sha256']:
            raise ValueError('PyTorch build dependency changed')

    output.mkdir(exist_ok=True)
    if (output / 'build.json').exists():
        raise FileExistsError('This isolated fork build already has a receipt')
    staging = output / 'source'
    if not staging.exists():
        subprocess.run(['git', 'clone', '--shared', '--no-checkout', str(source), str(staging)], check=True)
        subprocess.run(['git', '-C', str(staging), 'checkout', '--detach', commit], check=True)
    if subprocess.check_output(['git', '-C', str(staging), 'rev-parse', 'HEAD'], text=True).strip() != commit:
        raise ValueError('The isolated fork checkout is not the pinned commit')
    fork = staging / 'inference_framework/vllm_qwen3_omni'
    env = output / 'venv'
    temp = output / 'tmp'
    temp.mkdir(exist_ok=True)
    wheel_version = f'0+duplexomni.{commit[:12]}'
    workers = min(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')), 16)
    container = ['apptainer', 'exec', '--cleanenv', '--bind', '/projects,/lus',
                 '--env', f'TMPDIR={temp}', '--env', f'MAX_JOBS={workers}',
                 '--env', 'NVCC_THREADS=1', '--env', 'TORCH_CUDA_ARCH_LIST=9.0',
                 '--env', f'SETUPTOOLS_SCM_PRETEND_VERSION={wheel_version}',
                 '--env', 'VLLM_TARGET_DEVICE=cuda', '--env', f'PIP_CACHE_DIR={torch_wheel.parent}/pip-cache',
                 str(image)]
    if not env.exists():
        subprocess.run([*container, 'python', '-m', 'venv', '--system-site-packages', str(env)], check=True)
    python = [*container, str(env / 'bin/python')]
    pip = [*python, '-m', 'pip', '--disable-pip-version-check']
    subprocess.run([*pip, 'install', str(torch_wheel), '-r', str(fork / 'requirements/build.txt'),
                    '--extra-index-url', 'https://download.pytorch.org/whl/cu130'], check=True)
    subprocess.run([*python, '-c', 'import torch; assert torch.__version__ == "2.9.1+cu130"; '
                    'assert torch.version.cuda == "13.0"; import os, setuptools_scm; '
                    'assert setuptools_scm.get_version() == os.environ["SETUPTOOLS_SCM_PRETEND_VERSION"]'],
                   check=True, cwd=fork)
    subprocess.run([*pip, 'wheel', '--no-build-isolation', '--no-deps', '--wheel-dir', str(output), str(fork)],
                   check=True)
    wheel, = output.glob('vllm-*.whl')
    with wheel.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    report = dict(source_commit=commit, wheel=wheel.name, wheel_version=wheel_version, sha256=digest,
                  torch=config['duplexomni_torch'], cuda_arch='9.0', serving_qualified=False)
    (output / 'build.json').write_text(json.dumps(report, indent=2) + '\n')
