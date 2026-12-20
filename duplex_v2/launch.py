"""Pinned asset preparation for the foundation comparison. Offline by default."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
import socket
import subprocess
import time
from urllib.request import urlopen
from fnmatch import fnmatch
from pathlib import Path
from tempfile import TemporaryDirectory

from duplex_v2.room_services import DEFAULT_ROOM_MINUTES, room_seconds

CONFIG = json.loads(Path(__file__).with_name("sprint.yaml").read_text())


def verify_promoted_track_b_pin(bundle_path, expected_sha256=None):
    expected = CONFIG["track_b_milestone2"]["bundle_sha256"] if expected_sha256 is None else expected_sha256
    with Path(bundle_path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected.lower():
        raise ValueError(f"Track B bundle SHA-256 mismatch (got {digest})")
    return digest


def prepare(gate, cache, allow_download):
    from huggingface_hub import HfApi, snapshot_download

    tokenizer_only = gate == "A1-tokenizer"
    repo, revision = CONFIG["voicechat_tokenizer"] if tokenizer_only else CONFIG["assets"][gate]
    patterns = ["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "README.md", "LICENSE*"]
    if tokenizer_only:
        patterns = ["tokenizer*", "special_tokens_map.json", "config.json"]
    if gate == "A1":
        patterns += ["turn_taking.wav", "tool_call.wav"]
    folder = Path(snapshot_download(repo, revision=revision, cache_dir=cache,
                                   allow_patterns=patterns, local_files_only=not allow_download,
                                   max_workers=3, token=False))
    if folder.name != revision or not list(folder.glob("tokenizer*" if tokenizer_only else "*.safetensors")):
        raise ValueError(f"Incomplete weight snapshot for {repo}")
    if allow_download:
        meta = HfApi().model_info(repo, revision=revision, files_metadata=True, token=False)
        for entry in meta.siblings:
            if (entry.rfilename.endswith((".safetensors", ".wav")) and entry.lfs
                    and any(fnmatch(entry.rfilename, pattern) for pattern in patterns)):
                with (folder / entry.rfilename).open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != entry.lfs.sha256:
                    raise ValueError(f"Invalid weight digest for {entry.rfilename}")
    print(gate, folder, flush=True)


def voicechat(image, model, tokenizer, probe, out, cudnn_legacy=False):
    """Run the upstream realtime probe on one allocated GH200."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Expected a bounded Slurm GPU allocation")
    out.mkdir(exist_ok=False)
    port = 18125
    launch = ["apptainer", "exec", "--nv", "--bind", "/projects,/lus",
              "--env", "HF_HUB_OFFLINE=1", "--env", "TRANSFORMERS_OFFLINE=1",
              "--env", f"VLLM_CACHE_ROOT={out.parent / 'vllm-cache'}",
              "--env", f"NEMOTRON_VOICECHAT_LLM_PATH={tokenizer}"]
    if cudnn_legacy:
        launch += ["--env", "TORCH_CUDNN_V8_API_DISABLED=1"]
    launch.append(str(image))
    config = subprocess.check_output(launch + ["python", "-c",
        "from pathlib import Path; import vllm_omni; print(Path(vllm_omni.__file__).parent / "
        "'deploy/nemotron_labs_voicechat_duplex.yaml')"]).decode().strip()
    command = launch + ["vllm-omni", "serve", str(model), "--omni",
              "--host", "127.0.0.1", "--port", str(port),
              "--served-model-name", "nemotron-voicechat",
              "--deploy-config", config]
    with ready_server(command, port, out):
        for filename, extra in [("turn_taking.wav", []),
                                ("tool_call.wav", ["--expect-function-call", "--expected-function-arguments",
                                                   '{"min":1,"max":50}', "--function-output", "20",
                                                   "--expected-post-tool-text", "random number"])]:
            subprocess.run(launch + ["python", str(probe),
                "--url", f"ws://127.0.0.1:{port}/v1/realtime",
                "--model", "nemotron-voicechat", "--input-wav", str(model / filename),
                "--output-dir", str(out / Path(filename).stem), *extra], check=True, timeout=610)


@contextmanager
def ready_server(command, port, out, health="/health"):
    server_env = None
    if command[0] == "vllm":
        # Direct vLLM runs inside the pinned image. Client overlays can shadow its transformers.
        server_env = os.environ.copy()
        server_env.pop("PYTHONPATH", None)
    with (out / "server.log").open("x") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=server_env)
        try:
            deadline = time.monotonic() + 600
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    probe = (socket.create_connection(("127.0.0.1", port), timeout=2) if health is None
                             else urlopen(f"http://127.0.0.1:{port}{health}", timeout=2))
                    with probe:
                        break
                except OSError:
                    time.sleep(3)
            else:
                raise RuntimeError(f"Service startup failed. See {log.name}")
            yield server
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def curriculum_pins(qualitative):
    cohort = CONFIG["curriculum_delta" if qualitative else "curriculum"]
    teacher = dict(CONFIG["curriculum_teacher"], episodes=cohort["episodes"])
    if qualitative:
        teacher.update(shards=cohort["shards"], requests_sha256=cohort["requests_sha256"])
    return teacher, cohort["truth_sha256"]


def curriculum_shard_rank(tasks, process, shards, shard_map=None):
    """Map a Slurm step onto existing logical shards without changing batch identities."""
    mapping = range(shards) if shard_map is None else shard_map
    if (tasks != len(mapping) or len(set(mapping)) != tasks or not 0 <= process < tasks
            or any(not 0 <= index < shards for index in mapping)):
        raise ValueError("Expected one Slurm task for each requested curriculum shard")
    return mapping[process]


def run_teacher(archive, image, model, out, *, review=False, qualitative=False, shard_map=None,
                node_local_compile_cache=False):
    from functools import partial
    from duplex_v2.curriculum_teacher import INSTRUCTIONS, REVIEW_INSTRUCTIONS, local_completion, shard

    job = os.environ.get("SLURM_JOB_ID")
    teacher, truth_sha = curriculum_pins(qualitative)
    if qualitative and not review:
        delta = CONFIG["curriculum_delta"]
        pack = json.loads((archive / "summary.json").read_bytes())
        if (pack["training_admitted"] is not False
                or any(pack[key] != delta[key] for key in ("draft_truth_sha256", "episodes", "truth_sha256", "requests_sha256"))):
            raise ValueError("Qualitative teacher archive does not match the pinned replacement roster")
    if review:
        pack = json.loads((archive / "summary.json").read_text())
        if (pack["training_admitted"] is not False or pack["truth_sha256"] != truth_sha
                or pack["requests_sha256"] != teacher["requests_sha256"]
                or [pack["model"], pack["revision"]] != CONFIG["assets"]["Teacher-qwen"]):
            raise ValueError("Review pack differs from the pinned curriculum and teacher")
        teacher = dict(CONFIG["curriculum_judge"], episodes=pack["counts"].get("needs_review", 0) + len(pack["controls"]),
                       requests_sha256=pack["review_requests_sha256"])
    if not job:
        raise ValueError("Teacher generation requires a Slurm allocation")
    tasks = int(os.environ.get("SLURM_STEP_NUM_TASKS") or os.environ["SLURM_NTASKS"])
    process, local_rank = (int(os.environ[name]) for name in ("SLURM_PROCID", "SLURM_LOCALID"))
    rank = curriculum_shard_rank(tasks, process, teacher["shards"], shard_map)
    repo, revision = CONFIG["assets"]["C-s1" if review else "Teacher-qwen"]
    cache_name = "models--" + repo.replace("/", "--")
    model = model.absolute()
    if (model.parts[-3:] != (cache_name, "snapshots", revision)
            or not (model / "config.json").is_file()
            or not list(model.glob("*.safetensors"))):
        raise ValueError("Expected the pinned open-weight teacher in the shared HF snapshot")
    image = image.resolve(strict=True)
    image_stat = image.stat()
    out = out.absolute()
    settings = dict(teacher, model=repo, revision=revision,
                    image=str(image), image_bytes=image_stat.st_size, image_mtime_ns=image_stat.st_mtime_ns)
    port = 18200 + local_rank
    alias = f"duplex-{'review' if review else 'teacher'}-{revision[:12]}"

    @contextmanager
    def open_teacher():
        log = out / f"shard-{rank:02d}" / f"attempt-{job}"
        log.mkdir(exist_ok=False)
        with ExitStack() as resources:
            cache = {"VLLM_CACHE_ROOT": out / f"vllm-cache-{rank:02d}"}
            if node_local_compile_cache:
                directory = Path(resources.enter_context(TemporaryDirectory(dir="/dev/shm", prefix="duplex-vllm-")))
                cache = {name: directory / child for name, child in (
                    ("VLLM_CACHE_ROOT", "vllm"), ("TRITON_CACHE_DIR", "triton"),
                    ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TORCH_EXTENSIONS_DIR", "extensions"),
                    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"), ("CUDA_CACHE_PATH", "cuda"))}
                (log / "cache-location.txt").write_text(str(directory) + "\n")
            command = ["apptainer", "exec", "--nv", "--bind", "/projects,/lus",
                       "--env", "HF_HUB_OFFLINE=1", "--env", "TRANSFORMERS_OFFLINE=1"]
            for name, directory in cache.items():
                command.extend(("--env", f"{name}={directory}"))
            command.extend((str(image), "vllm", "serve", str(model), "--host", "127.0.0.1",
                            "--port", str(port), "--served-model-name", alias, "--max-model-len", "4096",
                            "--max-num-seqs", str(teacher["concurrency"]), "--language-model-only"))
            resources.enter_context(ready_server(command, port, log))
            yield partial(local_completion, port, alias, teacher["max_tokens"],
                          instructions=REVIEW_INSTRUCTIONS if review else INSTRUCTIONS, review=review)

    print(json.dumps(shard(archive, out, rank, settings, open_teacher, review=review)), flush=True)


def room_gpu():
    if "DUPLEX_ROOM_LANE" in os.environ:
        from duplex_v2.room_services import step_gpu

        return step_gpu()
    return None


def publish_service(out, ports, model, seconds, gpu, *, export=None):
    (out / "ready").write_text(str(ports[0]) + "\n")
    if gpu is None:
        time.sleep(seconds)
    else:
        from duplex_v2.room_services import record_lane, serve_until_stopped

        record_lane(out, gpu, ports, model, export=export)
        serve_until_stopped(seconds)


def qwen_register_turn(port, payload):
    from urllib.request import Request

    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    started = time.monotonic()
    with urlopen(request, timeout=60) as response:
        choice, = json.load(response)["choices"]
    return choice, (time.monotonic() - started) * 1000


def qwen_register_routing(port, name, cases):
    from duplex_v2.providers import register_tool_grade, register_tool_request

    rows = []
    for case in cases:
        choice, elapsed = qwen_register_turn(port, register_tool_request(name, case["question"]))
        message = choice["message"]
        rows.append(dict(id=case["id"], route=case["route"], grade=register_tool_grade(choice, case["fixture"]),
                         tool_calls=message.get("tool_calls") or [], text=message.get("content") or "",
                         finish_reason=choice["finish_reason"], response_ms=elapsed))
    return rows


def qwen_pending_routing(port, name, cases):
    from duplex_v2.providers import register_tool_grade, register_tool_request
    from duplex_v2.retention import prompt_key
    from evals.recovery_worker import RecordWorld

    rows = []
    for case in cases:
        if case["route"] != "delegate":
            continue
        fixture = case["fixture"]
        payload = register_tool_request(name, case["question"])
        history = payload["messages"]
        history[0]["content"] += (
            " Answer unrelated questions while a lookup is pending. "
            "When its verified result arrives, report the value using the register's wording."
        )
        initial, elapsed = qwen_register_turn(port, payload)
        grade = register_tool_grade(initial, fixture)
        message = initial["message"]
        initial_text = message.get("content") or ""
        initial_calls = message.get("tool_calls") or []
        value_token_span = f" {prompt_key(fixture['value'])} "
        result = dict(id=case["id"], initial_grade=grade, initial_response_ms=elapsed,
                      initial_text=initial_text, initial_tool_calls=initial_calls,
                      initial_finish_reason=initial["finish_reason"],
                      exact_value_before_receipt=value_token_span in f" {prompt_key(initial_text)} ",
                      followup_correct=False, verified_value_read_back=False, tool_executed=False)
        rows.append(result)
        if grade != "matched_call":
            continue
        call, = initial_calls
        if not call.get("id"):
            result["initial_grade"] = "missing_call_id"
            continue
        world = RecordWorld({fixture["project"]: {fixture["field"]: fixture["value"]}})
        task = call["id"]
        revision = world.reserve(task)
        history.append(dict(role="assistant", content=initial_text, tool_calls=[call]))
        history.append(dict(role="user", content="While that runs, what is seven times six? Answer with just the number."))
        followup, elapsed = qwen_register_turn(port, payload)
        reply = followup["message"].get("content") or ""
        result.update(followup_text=reply, followup_response_ms=elapsed,
                      followup_finish_reason=followup["finish_reason"],
                      followup_tool_calls=followup["message"].get("tool_calls") or [],
                      followup_correct=register_tool_grade(followup, None) == "no_false_call"
                      and prompt_key(reply) == "42",
                      exact_value_before_receipt=result["exact_value_before_receipt"]
                      or value_token_span in f" {prompt_key(reply)} ")
        if result["followup_tool_calls"]:
            continue
        receipt = world.read(task, fixture["project"], fixture["field"], revision)
        world.mark_ready(receipt)
        assert world.deliverable(receipt)
        history.append(dict(role="assistant", content=reply))
        history.append(dict(role="tool", tool_call_id=task, content=json.dumps(
            dict(status="verified", project=receipt["project"], field=receipt["field"], value=receipt["value"]))))
        final, elapsed = qwen_register_turn(port, payload)
        readout = final["message"].get("content") or ""
        result.update(tool_executed=True, readout=readout, readout_response_ms=elapsed,
                      readout_finish_reason=final["finish_reason"],
                      readout_tool_calls=final["message"].get("tool_calls") or [],
                      verified_value_read_back=register_tool_grade(final, None) == "no_false_call"
                      and f" {prompt_key(receipt['value'])} " in f" {prompt_key(readout)} ")
        world.finish(task, revision)
    return rows


def warm_foreground_service(name, port, out):
    """Exercise the trained foreground streaming protocol before publishing readiness."""
    from urllib.request import Request

    from duplex_v2.foreground_contract import PROBE_PAUSE_MS, foreground_model_payload, turn_request

    turn = turn_request('Name the usual colour of fresh snow', pause_ms=PROBE_PAUSE_MS)
    payload = foreground_model_payload(name, turn)
    payload['max_tokens'] = 8
    request = Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                      json.dumps(payload).encode(), {'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
    started = time.monotonic()
    first_ms, finished, done = None, False, False
    with urlopen(request, timeout=15) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                done = True
                break
            for choice in json.loads(data)['choices']:
                if first_ms is None and choice['delta'].get('content'):
                    first_ms = round((time.monotonic() - started) * 1000, 3)
                finished |= choice.get('finish_reason') in {'stop', 'length', 'tool_calls'}
    if first_ms is None or not (finished and done):
        raise RuntimeError('Trained foreground did not complete its startup stream')
    receipt = dict(request='scoped foreground text warm-up', first_content_ms=first_ms,
                   delta_received=True, complete=True, physical_audio=False)
    with (out / 'foreground-warmup.json').open('x') as stream:
        json.dump(receipt, stream)
        stream.write('\n')


def qwen_text(image, model, out, worker_seconds=0, *, foreground=False, holdout=None, diagnostic=None,
              clarification_check=False, arithmetic_reasoning=False, register_routing=False, pending_routing=False,
              foreground_pin=None, model_register=False, context_inputs=None, local_services=False,
              gpu_memory_utilization=None, merged_foreground_receipt=None, lora_adapter=None,
              enable_prompt_embeds=False):
    """Exercise the approved Gate C model's streaming path on one GH200."""
    if not local_services and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Expected a bounded Slurm GPU allocation")
    from urllib.request import Request

    foreground_pin = foreground_pin or CONFIG["assets"]["C-s1"]
    export = {}
    if merged_foreground_receipt is None and (Path(model) / "export-receipt.json").is_file():
        from duplex_v2.sft_train import foreground_export_identity

        export = foreground_export_identity(Path(model), foreground_pin, verify_weights=True)
    if context_inputs is not None:
        from duplex_v2.ami_audio import pinned_rows
        from duplex_v2.competence_grade import capture_context_holdout

        roster, label_proof = context_inputs
        context_settings = CONFIG["context_holdout"]
        context_cases = pinned_rows(roster, context_settings["cases_sha256"])
        if (len(context_cases) != context_settings["dialogues"]
                or len({row["id"] for row in context_cases}) != len(context_cases)
                or hashlib.sha256(label_proof.read_bytes()).hexdigest() != context_settings["label_proof_sha256"]):
            raise ValueError("Context holdout differs from the frozen cases or label proof")
        if not export:
            raise ValueError("Context holdout replay requires a verified trained foreground export")
    cases = [{"question": question} for question in ("What is a funnel used for?", "What is seven times six?")]
    evaluation = holdout is not None or diagnostic is not None or clarification_check
    if evaluation:
        from duplex_v2.providers import foreground_prompt

        cases = []
    if holdout is not None:
        source = holdout.read_bytes()
        if hashlib.sha256(source).hexdigest() != CONFIG["persona_bakeoff"]["inputs_sha"]:
            raise ValueError("Gate C holdout checksum differs from the frozen V4 roster")
        frozen_cases = json.loads(source)["cases"]
        if register_routing or pending_routing:
            cases = frozen_cases
        else:
            cases = [{key: row[key] for key in ("id", "route", "question")} for row in frozen_cases
                     if row["route"] in {"answer", "clarify"}]
    if diagnostic is not None:
        from duplex_v2.competence import diagnostic_text_cases

        cases.extend(diagnostic_text_cases(*diagnostic, CONFIG["competence_probe"]))
    if clarification_check:
        from duplex_v2.providers import targeted_foreground_prompt

        for group, record in CONFIG["clarification_check"].items():
            for route in ("answer", "clarify"):
                cases.append(dict(id=f"{group}-{route}", route=route, question=record[route]))
    trials = []
    for index, case in enumerate(cases):
        if clarification_check:
            pair = [(dict(case, variant="current"), foreground_prompt),
                    (dict(case, variant="targeted"), targeted_foreground_prompt)]
            trials.extend(pair if index // 2 % 2 == 0 else reversed(pair))
        else:
            trials.append((case, foreground_prompt if evaluation else None))
    gpu = room_gpu()
    ready_root = out
    if local_services:
        from tempfile import mkdtemp
        from uuid import uuid4
        from duplex_v2.room_services import restored_foreground_identity

        if foreground:
            if merged_foreground_receipt is not None:
                receipt_raw = Path(merged_foreground_receipt).read_bytes()
                receipt_data = json.loads(receipt_raw)
                restored = dict(
                    foreground_export_sha256=receipt_data["foreground_export_sha256"],
                    foreground_update=int(receipt_data.get("foreground_update", 1)),
                    foreground_restore_sha256=hashlib.sha256(receipt_raw).hexdigest(),
                )
            else:
                restored = restored_foreground_identity(model, export)
        else:
            restored = None
        ready_root.mkdir(mode=0o700, exist_ok=True)
        out = Path(mkdtemp(prefix='run-', dir=ready_root))
    else:
        out.mkdir(exist_ok=False)
    port, name = (18131, "duplex-v2-foreground") if foreground or context_inputs else (18126, "duplex-v2-qwen")
    if local_services and foreground:
        name = f'{name}-{uuid4().hex}'
    from duplex_v2.providers import LOCAL_WORKER_CONTEXT_TOKENS

    context_tokens = LOCAL_WORKER_CONTEXT_TOKENS if worker_seconds and not foreground else 4096
    command = [] if local_services else ["apptainer", "exec", "--nv", "--bind", "/projects,/lus",
               "--env", "HF_HUB_OFFLINE=1",
               "--env", f"VLLM_CACHE_ROOT={out.parent / 'vllm-cache'}", str(image)]
    command += ["vllm", "serve", str(model), "--host", "127.0.0.1",
               "--port", str(port), "--served-model-name", name, "--max-model-len", str(context_tokens),
               "--language-model-only"]
    if worker_seconds:
        command += ["--max-num-seqs", "64" if foreground else "16"]
    else:
        command += ["--enforce-eager"]
    if gpu_memory_utilization is not None:
        if not 0 < gpu_memory_utilization <= 0.95:
            raise ValueError("Expected --gpu-memory-utilization in (0, 0.95]")
        command += ["--gpu-memory-utilization", str(gpu_memory_utilization)]
    if arithmetic_reasoning:
        from duplex_v2.curriculum_teacher import atomic_json

        budget = CONFIG["competence_probe"]["qwen_reasoning_budget"]
        command += ["--reasoning-parser", "qwen3"]
        case_output = out / "cases"
        case_output.mkdir()
    if register_routing or pending_routing or model_register or worker_seconds:
        command += ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3"]
    if enable_prompt_embeds:
        command += ["--enable-prompt-embeds"]
    if lora_adapter is not None:
        command += ["--enable-lora", "--lora-modules", f"duplex-lora={lora_adapter}"]
    with ready_server(command, port, out) as server:
        if local_services:
            if foreground:
                warm_foreground_service(name, port, out)
                service = dict(schema='duplex-v2-local-foreground-v1', served_model=name, port=port, **restored)
                raw = json.dumps(service, sort_keys=True) + '\n'
                (out / 'foreground-service.json').write_text(raw)
                pointer = out / '.foreground-ready'
                pointer.write_text(raw)
                pointer.replace(ready_root / 'foreground-service.json')
            raise RuntimeError(f'Local text service exited with status {server.wait()}')
        if context_inputs is not None:
            capture_context_holdout(context_cases, out, context_settings, foreground_pin, export,
                                    f"http://127.0.0.1:{port}/v1/chat/completions", os.environ["SLURM_JOB_ID"])
            return
        if worker_seconds:
            if foreground and export:
                warm_foreground_service(name, port, out)
            publish_service(out, (port,), model, worker_seconds, gpu, export=export)
            return
        if register_routing:
            rows = qwen_register_routing(port, name, cases)
            receipt = dict(model=str(model), job=os.environ["SLURM_JOB_ID"], tool_choice="auto", temperature=0,
                           roster_sha256=CONFIG["persona_bakeoff"]["inputs_sha"], tools_executed=False, rows=rows,
                           **export)
            (out / "register-routing.json").write_text(json.dumps(receipt, indent=2) + "\n")
            return
        if pending_routing:
            rows = qwen_pending_routing(port, name, cases)
            receipt = dict(model=str(model), job=os.environ["SLURM_JOB_ID"],
                           roster_sha256=CONFIG["persona_bakeoff"]["inputs_sha"],
                           basis="sequential text replay with receipt withheld until the follow-up reply",
                           rows=rows, **export)
            (out / "pending-routing.json").write_text(json.dumps(receipt, indent=2) + "\n")
            return
        rows = []
        for case, prompt in trials:
            question = case["question"]
            messages = ([{"role": "system", "content": ""},
                         {"role": "user", "content": prompt(question)}] if prompt
                        else [{"role": "user", "content": question + " Answer in one sentence."}])
            data = dict(model=name, stream=True, max_tokens=240 if evaluation else 100, temperature=0,
                        chat_template_kwargs={"enable_thinking": arithmetic_reasoning},
                        messages=messages)
            if arithmetic_reasoning:
                data.update(thinking_token_budget=budget, include_reasoning=False)
            request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                              data=json.dumps(data).encode(),
                              headers={"Content-Type": "application/json"})
            started = time.monotonic()
            chunks = []
            first_ms = None
            finished = False
            finish_reason = None
            with urlopen(request, timeout=60) as stream:
                for line in stream:
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        finished = True
                        break
                    choice = json.loads(payload)["choices"][0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice["delta"]
                    text = delta.get("content")
                    if text:
                        if first_ms is None:
                            first_ms = (time.monotonic() - started) * 1000
                        chunks.append(text)
            answer = "".join(chunks)
            if not finished or (not answer.strip() and (not evaluation or not finish_reason)):
                raise RuntimeError("Gate C stream failed to deliver a complete answer")
            if not answer.strip():
                answer, first_ms = "", None
            if arithmetic_reasoning:
                rejected = any(marker in answer.casefold() for marker in ("<think>", "</think>"))
                if rejected:
                    answer, first_ms = "", None
                case = dict(case, finish_reason=finish_reason, final_rejected=rejected)
            row = dict(case, text=answer, first_content_ms=first_ms)
            if arithmetic_reasoning:
                atomic_json(case_output / f"{len(rows):03d}.json", row)
            rows.append(row)
        stream = out / "text-stream.json"
        stream.write_text(json.dumps(rows, indent=2) + "\n")
        if evaluation:
            receipt = dict(basis="gold-transcript text input", model=str(model),
                           job=os.environ["SLURM_JOB_ID"],
                           cases=len(rows), temperature=0, review="pending")
            if export:
                from duplex_v2.retention import file_hash

                receipt.update(export, output_sha256=file_hash(stream))
            if holdout is not None:
                receipt["roster_sha256"] = CONFIG["persona_bakeoff"]["inputs_sha"]
            if diagnostic is not None:
                pin = CONFIG["competence_probe"]
                receipt.update(arithmetic_roster_sha256=pin["cases_sha256"],
                               arithmetic_input_audit_sha256=pin["input_audit_sha256"])
            if arithmetic_reasoning:
                receipt.update(thinking_token_budget=budget, max_tokens=240, reasoning_saved=False)
            if clarification_check:
                roster = json.dumps(CONFIG["clarification_check"], sort_keys=True).encode()
                receipt.update(clarification_roster_sha256=hashlib.sha256(roster).hexdigest(),
                               prompt_variants=["current", "targeted"], base_cases=len(cases))
            (out / "text-holdout.json").write_text(json.dumps(receipt, indent=2) + "\n")


def nemotron_asr(model, input_audio, out):
    """Run Gate C streaming recognition on channel zero of a pinned WAV."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Expected a bounded Slurm GPU allocation")
    from math import gcd
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    from transformers import AutoModelForRNNT, AutoProcessor
    if __package__:
        from .stream_asr import decode
    else:
        from stream_asr import decode

    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    speech = AutoModelForRNNT.from_pretrained(model, local_files_only=True).to("cuda").eval()
    audio, rate = sf.read(input_audio, always_2d=True, dtype="float32")
    target = processor.feature_extractor.sampling_rate
    factor = gcd(rate, target)
    mono = resample_poly(audio[:, 0], target // factor, rate // factor).astype(np.float32)
    out.mkdir(exist_ok=False)
    result = decode(speech, processor, mono, pace=True)
    (out / "asr-stream.json").write_text(json.dumps(result, indent=2) + "\n")


def write_tts_ramp_deploy(image, path):
    # Keep the pinned image's stage settings and decoder history size.
    read_default = (
        "import json, yaml; from importlib.util import find_spec; from pathlib import Path; "
        "package = Path(next(iter(find_spec('vllm_omni').submodule_search_locations))); "
        "print(json.dumps(yaml.safe_load((package/'deploy/qwen3_tts.yaml').read_text())))"
    )
    deploy = json.loads(subprocess.check_output(
        ["apptainer", "exec", "--cleanenv", str(image), "python", "-c", read_default]))
    connector = deploy["connectors"]["connector_of_shared_memory"]["extra"]
    ramp = CONFIG["tts_codec_chunk_ramp"]
    if not deploy["async_chunk"] or ramp[-1] != connector["codec_chunk_frames"]:
        raise ValueError("The codec ramp needs the pinned asynchronous speech deployment")
    connector["codec_chunk_ramp"] = ramp
    path.write_text(json.dumps(deploy, indent=2) + "\n")


def qwen_tts(image, model, input_audio, out, serve_seconds=0, listener=None, listener_deps=None,
             chunk_ramp=False):
    """Measure raw 24 kHz PCM delivery using the publisher’s smoke reference."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Expected a bounded Slurm GPU allocation")
    from base64 import b64encode
    from urllib.request import Request
    import array

    if serve_seconds:
        if not input_audio.is_file():
            raise ValueError("Speech service reference is missing")
    else:
        fixture = CONFIG["tts_smoke_reference"]
        reference = input_audio.read_bytes()
        if hashlib.sha256(reference).hexdigest() != fixture["sha256"]:
            raise ValueError("TTS reference has changed")
        ref = "data:audio/wav;base64," + b64encode(reference).decode("ascii")
    gpu = room_gpu()
    out.mkdir(exist_ok=False)
    port, name = 18127, "duplex-v2-tts"
    command = ["apptainer", "exec", "--nv", "--bind", "/projects,/lus",
               "--env", "HF_HUB_OFFLINE=1",
               "--env", f"VLLM_CACHE_ROOT={out.parent / 'vllm-cache'}", str(image),
               "vllm-omni", "serve", str(model), "--omni", "--host", "127.0.0.1",
               "--port", str(port), "--served-model-name", name]
    if serve_seconds:
        samples = out.resolve() / "speaker-samples"
        samples.mkdir(mode=0o700)
        command[2:2] = ["--env", f"SPEAKER_SAMPLES_DIR={samples}"]
    if chunk_ramp:
        deploy = out.resolve() / "tts-ramp.yaml"
        write_tts_ramp_deploy(image, deploy)
        command.extend(("--deploy-config", str(deploy)))
    with ExitStack() as servers:
        servers.enter_context(ready_server(command, port, out))
        if serve_seconds:
            if listener:
                listen_out = out / "listener"
                listen_out.mkdir()
                repo_root = Path(__file__).resolve().parent.parent
                listen_pythonpath = f"{repo_root}:{listener_deps}" if listener_deps else str(repo_root)
                listen = ["apptainer", "exec", "--nv", "--bind", "/projects,/lus",
                          "--env", "HF_HUB_OFFLINE=1", "--env", f"PYTHONPATH={listen_pythonpath}",
                          str(image), "python", "-B", str(Path(__file__).resolve()),
                          "C-listener", "--model", str(listener)]
                servers.enter_context(ready_server(listen, 18128, listen_out))
            publish_service(out, (port, 18128) if listener else (port,), model, serve_seconds, gpu)
            return
        rows = []
        for phrase in ["The background request is still running.",
                       "The verified answer is forty-two."]:
            data = dict(model=name, input=phrase, language="English", task_type="Base",
                        response_format="pcm", stream_format="audio", stream=True,
                        ref_audio=ref, ref_text=fixture["transcript"], max_new_tokens=128)
            request = Request(f"http://127.0.0.1:{port}/v1/audio/speech",
                              data=json.dumps(data).encode(),
                              headers={"Content-Type": "application/json"})
            started = time.monotonic()
            with urlopen(request, timeout=120) as stream:
                first = stream.read(480)
                first_ms = (time.monotonic() - started) * 1000
                pcm = first + stream.read(2_000_000)
            samples = array.array("h", pcm)
            if not samples or max(abs(value) for value in samples) < 100:
                raise RuntimeError("TTS returned no audible PCM")
            (out / f"test-{len(rows) + 1}.pcm").write_bytes(pcm)
            rows.append(dict(phrase=phrase, first_10ms_pcm_ms=first_ms,
                             samples=len(samples), sample_rate=24000))
        (out / "tts-stream.json").write_text(json.dumps(rows, indent=2) + "\n")


def omni_compat(image, model, input_audio, out, cache=None):
    """Try the released A2 weights on the packaged Qwen-Omni duplex runtime."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Expected a bounded Slurm GPU allocation")
    out.mkdir(exist_ok=False)
    port = 18129
    launch = ["apptainer", "exec", "--nv", "--bind", "/projects,/lus",
              "--env", "HF_HUB_OFFLINE=1",
              "--env", f"VLLM_CACHE_ROOT={cache or out.parent / 'vllm-cache'}", str(image)]
    config = subprocess.check_output(launch + ["python", "-c",
        "from pathlib import Path; import vllm_omni; "
        "print(Path(vllm_omni.__file__).parent / 'deploy/qwen3_omni_duplex.yaml')"]).decode().strip()
    command = launch + ["vllm-omni", "serve", str(model), "--omni", "--host", "127.0.0.1",
                         "--port", str(port), "--served-model-name", "duplexomni-fixture",
                         "--deploy-config", config, "--max-model-len", "4096"]
    with ready_server(command, port, out):
        subprocess.run(launch + ["python", str(Path(__file__).resolve()), "A2-probe-client",
                                 "--input-audio", str(input_audio), "--out", str(out)],
                       check=True, timeout=130)


def omni_probe(input_audio, out):
    import asyncio
    import base64
    from collections import Counter
    from math import gcd
    import soundfile as sf
    from scipy.signal import resample_poly
    from vllm_omni.clients.duplex import DuplexClient, SessionConfig

    audio, rate = sf.read(input_audio, always_2d=True, dtype="float32")
    divisor = gcd(rate, 16000)
    mono = resample_poly(audio[:rate * 15, 0], 16000 // divisor, rate // divisor)
    pcm = (mono.clip(-1, 1) * 32767).astype("<i2").tobytes()

    async def run():
        config = SessionConfig(instructions="Answer briefly in English.",
                               max_output_tokens=128, temperature=0, idle_timeout_s=110, auto_response=False)
        async with DuplexClient("ws://127.0.0.1:18129/v1/realtime?duplex=1",
                                model="duplexomni-fixture", config=config, reconnect=None) as client:
            capabilities = client.session_info.get("capabilities")
            if not isinstance(capabilities, dict):
                raise ValueError("Server did not advertise a duplex session")
            emitted = []
            clip = bytearray()
            started = time.monotonic()

            async def collect():
                async for event in client.events():
                    emitted.append((event.type, time.monotonic() - started))
                    if event.type == "error":
                        raise RuntimeError(str(event.raw.get("error", "Duplex request failed")))
                    if event.type == "response.output_audio.delta" and event.raw.get("delta"):
                        clip.extend(base64.b64decode(event.raw["delta"]))

            receive = asyncio.create_task(collect())
            try:
                await asyncio.sleep(0)
                await client.stream_pcm(pcm, chunk_ms=200)
                await client.commit(create_response=True)
                for _ in range(200):
                    if receive.done() or clip:
                        break
                    await asyncio.sleep(.1)
                if receive.done():
                    await receive
                await asyncio.sleep(3)
            finally:
                receive.cancel()
                await asyncio.gather(receive, return_exceptions=True)
            result = {"runtime":"stock-vllm-omni", "capabilities":capabilities,
                      "event_counts":dict(Counter(kind for kind, _ in emitted)),
                      "first_audio_s":next((at for kind, at in emitted if kind == "response.output_audio.delta"), None),
                      "audio_bytes":len(clip)}
            (out / "compatibility.json").write_text(json.dumps(result, indent=2) + "\n")
            if not clip:
                raise RuntimeError("No audio returned from the supplied released checkpoint")
            (out / "response.pcm").write_bytes(clip)

    asyncio.run(run())


@contextmanager
def voicechat_cpp_server(image, binary, model, out):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Expected a bounded Slurm GPU allocation")
    out.mkdir(exist_ok=False)
    port = 18130
    bind = ["apptainer", "exec", "--bind", "/projects,/lus"]
    command = bind + ["--nv", str(image), str(binary), "serve",
                      "--host", "127.0.0.1", "--port", str(port),
                      "--s2s-model-dir", str(model), "--s2s-max-streams", "1"]
    with ready_server(command, port, out, health="/v1/realtime/health"):
        yield bind, port


def voicechat_cpp(image, client_image, binary, model, probe, input_audio, out):
    """Run the publisher's realtime C++ client and native server on GH200."""
    with voicechat_cpp_server(image, binary, model, out) as (bind, port):
        for name in ("turn_taking", "tool_call"):
            fixture = input_audio / (name + ".wav")
            mono = out / (name + "-user.wav")
            subprocess.run(bind + [str(client_image), "python", "-c",
                "import soundfile as s; from pathlib import Path; import sys; "
                "x,rate=s.read(sys.argv[1],always_2d=True); s.write(sys.argv[2],x[:,0],rate,subtype='PCM_16')",
                str(fixture), str(mono)], check=True, timeout=30)
            extra = []
            if name == "tool_call":
                types = [dict(type="function", name="generate_random_number",
                              description="Generate a random integer over the requested range.",
                              parameters=dict(type="object", properties={
                                  "min":{"type":"integer"},"max":{"type":"integer"}},
                                  required=["min", "max"]))]
                extra = ["--tools", json.dumps(types), "--ignore-tool-calls",
                         "--instructions", "Use the tool for requests for a random number."]
            subprocess.run(bind + [str(client_image), "python", "-B", str(probe),
                "--server", f"ws://127.0.0.1:{port}", "--input-file", str(mono),
                "--no-playback", "--audio-output", str(out / (name + "-agent.wav")),
                "--user-text-output", str(out / (name + "-user.txt")),
                "--agent-text-output", str(out / (name + "-agent.txt")),
                "--function-text-output", str(out / (name + "-tools.jsonl")),
                "--conversation-output", str(out / (name + "-conversation.jsonl")), *extra],
                check=True, timeout=150)


def voicechat_cpp_wire(image, client_image, binary, model, tool_audio, input_audio, out, asynchronous=False):
    """Replay one ordinary and one tool-use prompt with per-event timing."""
    with voicechat_cpp_server(image, binary, model, out) as (bind, _):
        if asynchronous:
            subprocess.run([*bind, str(client_image), "python", "-B", str(Path(__file__).resolve()),
                            "A1-wire-client", "--input-audio", str(tool_audio), "--out", str(out / "async"),
                            "--with-tool", "--followup-audio", str(input_audio), "--tool-delay", "6"],
                           check=True, timeout=110)
            return
        for name, fixture in (("ordinary", input_audio), ("tool", tool_audio)):
            options = ["--with-tool"] if name == "tool" else []
            subprocess.run([*bind, str(client_image), "python", "-B", str(Path(__file__).resolve()),
                            "A1-wire-client", "--input-audio", str(fixture),
                            "--out", str(out / name), *options], check=True, timeout=110)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=[*CONFIG["assets"], "A1-tokenizer", "A1-realtime", "A1-cpp", "A1-wire", "A1-wire-async", "A1-wire-client", "C-text", "C-arithmetic-score", "C-qa-retention", "C-delegation-credit", "C-clarification-score", "C-context-score", "C-dynamics-windows", "C-train-sft", "C-export-sft", "C-admit-foreground", "C-worker", "C-foreground", "C-room-services", "C-qwen-live", "C-live-heldout", "C-asr", "C-tts-stream", "C-speaker", "C-listener", "C-semantic-listener", "A2-build", "A2-compat", "A2-probe-client", "A2-native-client", "A2-native", "A2-runtime", "B-native", "B-native-score", "B-probe-plan", "B-probe-render", "B-probe-audit", "B-probe-replay", "B-probe-grade", "B-probe-fit", "B-scenes", "B-audio", "B-kokoro", "B-audit", "B-audit-review", "B-repair-plan", "B-repair-merge", "B-native-input", "B-native-codes", "B-clean-train", "B-inference-export", "AMI-timing", "AMI-headsets", "AMI-endpoint", "AMI-lexical-endpoint", "AMI-matched-endpoints", "AMI-curriculum", "Curriculum-plan", "Curriculum-balance", "Curriculum-qualitative-delta", "Curriculum-teacher", "Curriculum-qualitative-teacher", "Curriculum-judge-challenge", "Curriculum-review", "Curriculum-judge", "Curriculum-audit", "Curriculum-review-page", "Curriculum-merge", "Curriculum-compose", "Curriculum-text-targets", "Curriculum-text-examples", "Curriculum-batches", "Curriculum-admit", "Curriculum-render-assistant", "Curriculum-render-user", "Curriculum-speech-clips", "Curriculum-speech-audit", "Curriculum-word-clock-probe", "Curriculum-speech-audit-merge", "Curriculum-audio", "Curriculum-align", "Text-replay", "Text-replay-count", "Recovery-label-actions", "Recovery-prefixes", "Safety-compare", "Mac-switch", "Live-room-score", "Voice-reference", "Voice-panel-pack", "Voice-panel-score"])
    parser.add_argument("--cache")
    for name in ("image", "model", "tokenizer", "probe", "out", "input-audio", "binary", "client-image", "runtime"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--native-grades", type=Path)
    parser.add_argument("--replay-index", type=Path)
    parser.add_argument("--reviewed-targets", type=Path)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--max-padded-tokens-per-microbatch", type=int,
                        help="Use the fewest synchronized backward passes that fit this padded token budget")
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--s1-selection", type=Path)
    parser.add_argument("--gate-comparison", type=Path)
    parser.add_argument("--foreground-base", choices=("C-s1", "C-s1-dense"),
                        help="Pin the foreground snapshot through data preparation, SFT, export and evaluation")
    parser.add_argument("--foreground-model", type=Path,
                        help="Serve this pinned snapshot or trained export on the separate room foreground GPU")
    parser.add_argument("--model-register", action="store_true",
                        help="Trial model-generated tool calls against the synthetic register")
    parser.add_argument("--studio-reference", type=Path)
    parser.add_argument("--synthetic-reference", type=Path)
    parser.add_argument("--synthetic-voice-manifest", type=Path)
    parser.add_argument("--mix-receipt", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--action-lr", type=float)
    parser.add_argument("--activation-checkpointing", action="store_true",
                        help="Recompute each decoder layer during SFT backward to save activation memory")
    parser.add_argument("--qualitative-delta", action="store_true")
    parser.add_argument("--automated-review", action="store_true",
                        help="Use controlled automated rewrite judgments and blinded spot-checks")
    parser.add_argument("--text-only", action="store_true",
                        help="Admit text and action targets separately from audio")
    parser.add_argument("--shard-map", nargs="+", type=int)
    parser.add_argument("--node-local-compile-cache", action="store_true")
    parser.add_argument("--clarification-check", action="store_true")
    parser.add_argument("--arithmetic-reasoning", action="store_true")
    parser.add_argument("--register-routing", action="store_true")
    parser.add_argument("--pending-routing", action="store_true")
    parser.add_argument("--context-holdout", action="store_true",
                        help="Replay the frozen dialogues from --archive with the --probe label proof")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--cudnn-legacy", action="store_true")
    parser.add_argument("--ssh-job")
    parser.add_argument("--speaker-job")
    parser.add_argument("--foreground-job")
    parser.add_argument("--audio-image", type=Path)
    parser.add_argument("--speaker-model", type=Path)
    parser.add_argument("--listener-model", type=Path)
    parser.add_argument("--listener-deps", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--torch-wheel", type=Path)
    parser.add_argument("--arm", choices=("base", "step343", "released", "clean"))
    parser.add_argument("--capture-probe-features", action="store_true")
    parser.add_argument("--grounded-asr", type=Path)
    parser.add_argument("--repair-set", nargs="?", const="first", choices=("first", "final", "close"))
    parser.add_argument("--with-microphone", action="store_true")
    parser.add_argument("--semantic-listener", action="store_true")
    parser.add_argument("--asr-partials", action="store_true")
    parser.add_argument("--prevoice", action="store_true")
    parser.add_argument("--partial-endpoint", action="store_true")
    parser.add_argument("--model-turns", action="store_true",
                        help="Use the trained foreground stream to decide whether to take the floor")
    parser.add_argument("--tts-chunk-ramp", action="store_true")
    parser.add_argument("--tts-cached-voice", action="store_true",
                        help="Warm an approved named voice on the current room audio service")
    parser.add_argument("--tts-speaker-embedding", action="store_true",
                        help="Use speaker embedding without reference-text conditioning")
    parser.add_argument("--shared-text", action="store_true",
                        help="Use the Qwen worker for both foreground and background text in a two-GPU room")
    parser.add_argument("--ami-endpoint-fit", type=Path)
    parser.add_argument("--ami-endpoint-sha256")
    parser.add_argument("--with-tool", action="store_true")
    parser.add_argument("--room-trace", type=Path)
    parser.add_argument("--room-ready", type=Path)
    parser.add_argument("--local-foreground-ready", type=Path,
                        help="Bind a supervised local room to its restored foreground service receipt")
    parser.add_argument("--room-minutes", type=int)
    parser.add_argument("--followup-audio", type=Path)
    parser.add_argument("--tool-delay", type=float, default=0)
    parser.add_argument("--port", type=int)
    parser.add_argument("--credentials", type=Path)
    parser.add_argument("--astra-keychain-service")
    parser.add_argument("--gemini-keychain-service")
    parser.add_argument("--gemini-api-key-env",
                        help="Environment variable supplying the Gemini API key on Linux or cloud hosts")
    parser.add_argument("--gemini-max-requests", type=int, default=8)
    parser.add_argument("--local-services", action="store_true",
                        help="Connect directly to local loopback room services instead of opening SSH relays")
    parser.add_argument("--daemon", action="store_true",
                        help="Keep a local gateway running under a service supervisor until shutdown or backend failure")
    parser.add_argument("--gpu-memory-utilization", type=float,
                        help="Optional vLLM GPU memory fraction for colocated local serving")
    parser.add_argument("--asr-replica-port", type=int, action="append", default=[],
                        help="Add a local Nemotron worker for one additional concurrent voice room")
    parser.add_argument("--webrtc-microphone", action="store_true",
                        help="Receive microphone audio over WebRTC/Opus while retaining WebSocket replies")
    parser.add_argument("--webrtc-replies", action="store_true",
                        help="Send speech over the room's WebRTC Opus data channel")
    parser.add_argument("--turn-url", help="TURN relay URL for WebRTC. Read its shared authentication secret from DUPLEX_TURN_SECRET.")
    parser.add_argument("--turn-relay-only", action="store_true", help="Require the browser microphone to use a TURN relay candidate")
    parser.add_argument("--allowed-origin", action="append", default=[],
                        help="Explicit reverse-proxied WebSocket origin permitted alongside local loopback")
    parser.add_argument("--prosody-tags", action="store_true",
                        help="Opt-in causal 24 kHz pitch/energy prosody tags in streamed foreground turns")
    parser.add_argument("--s1-micro-tools", action="store_true",
                        help="Expose synchronous <5 ms calculator tools directly to S1")
    parser.add_argument("--shadow-s2", action="store_true",
                        help="Run speculative parallel S2 verification/deepening after S1 openings")
    parser.add_argument("--natural-persona", action="store_true",
                        help="Use natural first-person assistant persona, direct S2 readout, and faster turn release")
    parser.add_argument("--voice-bank", type=Path,
                        help="Consented multi-voice persona manifest JSON for runtime voice switching")
    parser.add_argument("--merged-foreground-receipt", type=Path, default=None,
                        help="Opt-in receipt JSON for a merged LoRA foreground export served by C-foreground")
    parser.add_argument("--lora-adapter", type=Path, default=None,
                        help="Opt-in PEFT LoRA adapter path passed to vLLM --enable-lora in C-foreground")
    parser.add_argument("--enable-prompt-embeds", action="store_true",
                        help="Opt-in vLLM --enable-prompt-embeds flag for C-foreground")
    parser.add_argument("--track-b-bundle", type=Path,
                        help="Optional Track B Stage 2 bundle (.pt) to enable live audio-native A/B toggle")
    parser.add_argument("--track-b-encoder-path", type=Path,
                        help="Local HF whisper-large-v3-turbo path for --track-b-bundle")
    parser.add_argument("--track-b-thinker-path", type=Path,
                        help="Local HF bf16-pref-v9b path for --track-b-bundle")
    parser.add_argument("--track-b-talker-bridge", type=Path,
                        help="Optional Stage 3 talker_bridge.pt path for --track-b-bundle")
    parser.add_argument("--track-b-residual-tts-model", type=Path, default=None,
                        help="Optional Qwen3-TTS-12Hz-1.7B-Base path enabling Stage 3 v5 Residual Codec Talker (penalty 1.10)")
    parser.add_argument("--track-b-device", default=None,
                        help="Torch device for Track B engine (e.g. cuda:1)")
    parser.add_argument("--track-b-vllm-url", default=None,
                        help="Optional vLLM base URL (--enable-prompt-embeds) for fast ~100 ms Track B serving")
    parser.add_argument("--track-b-vllm-model", default=None,
                        help="Served model name for --track-b-vllm-url")
    parser.add_argument("--skip-local-s2", action="store_true",
                        help="Skip local S2 port 18126 health check when using cloud S2 (e.g. Gemini)")
    parser.add_argument("--s2-model-label", default="Qwen3.6-35B-A3B",
                        help="UI provider label for local S2 worker (e.g. Qwen4-35B-A3B-FP8)")
    parser.add_argument("--s2-served-model", default="duplex-v2-qwen",
                        help="vLLM served model ID for local S2 worker on port 18126")
    parser.add_argument("--s2-reasoning-effort", default=None,
                        help="Optional reasoning_effort for local S2 worker (e.g. low for Qwen4-FP8)")
    parser.add_argument("--s2-reasoning-budget", type=int, default=None,
                        help="Optional thinking token budget for local S2 worker (e.g. 192 for Qwen4-FP8)")
    parser.add_argument("--audio-router-head", type=Path, default=None,
                        help="Optional JSON head for EmbeddingGemma-2 AudioComplexityRouterHead gating --shadow-s2")
    parser.add_argument("--neural-vad", action="store_true",
                        help="Enable opt-in speech activity gate (Silero VAD ONNX or acoustic fallback) to reject footsteps/taps")
    parser.add_argument("--silero-vad-onnx", type=Path, default=None,
                        help="Optional path to cached silero_vad.onnx model for --neural-vad")
    parser.add_argument("--qwen-workspace-id", help="Singapore Alibaba Model Studio workspace for C-qwen-live")
    parser.add_argument("--qwen-register-tools", action="store_true",
                        help="Compare frontend register tools with native lookup delegation in C-qwen-live")
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument("--track-b-bundle-sha256")
    verification.add_argument("--verify-promoted-track-b", action="store_true")
    parser.add_argument("--speech-eagerness", choices=("low", "medium", "high"), default="medium")
    args = parser.parse_args()
    if args.verify_promoted_track_b or args.track_b_bundle_sha256 is not None:
        if not args.track_b_bundle:
            parser.error("Track B verification requires --track-b-bundle")
        try:
            verify_promoted_track_b_pin(args.track_b_bundle, args.track_b_bundle_sha256)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.context_holdout and (args.gate != "C-text" or not (args.archive and args.probe)
            or any((args.source, args.clarification_check, args.arithmetic_reasoning,
                    args.register_routing, args.pending_routing, args.foreground_base == "C-s1-dense"))):
        parser.error("--context-holdout needs C-text, frozen cases --archive and label proof --probe")
    if args.qwen_workspace_id and args.gate not in {"C-qwen-live", "C-live-heldout"}:
        parser.error("--qwen-workspace-id requires C-qwen-live or C-live-heldout")
    if args.qwen_register_tools and args.gate != "C-qwen-live":
        parser.error("--qwen-register-tools requires C-qwen-live")
    if args.max_padded_tokens_per_microbatch is not None and (
            args.gate != "Curriculum-batches" or args.max_padded_tokens_per_microbatch < 2):
        parser.error("--max-padded-tokens-per-microbatch needs Curriculum-batches and a budget of at least two")
    if args.activation_checkpointing and args.gate != "C-train-sft":
        parser.error("--activation-checkpointing applies to C-train-sft")
    if args.lora_rank is not None and (args.gate != "C-train-sft" or not 16 <= args.lora_rank <= 32):
        parser.error("--lora-rank requires C-train-sft and a rank from 16 to 32")
    if args.action_lr is not None and (
            args.gate != "C-train-sft" or args.lora_rank is None or not 0 < args.action_lr <= 1e-2):
        parser.error("--action-lr requires C-train-sft with --lora-rank and a positive learning rate up to 1e-2")
    if args.foreground_base and args.gate not in {
            "C-text", "C-foreground", "C-arithmetic-score", "C-clarification-score", "C-train-sft",
            "C-export-sft", "C-admit-foreground", "C-room-services", "C-dynamics-windows", "Curriculum-text-targets", "Curriculum-text-examples",
            "Curriculum-admit", "Text-replay-count"}:
        parser.error("--foreground-base applies to foreground preparation, training, export or evaluation")
    if args.foreground_model and args.gate != "C-room-services":
        parser.error("--foreground-model requires C-room-services")
    if args.room_ready and args.gate != "Mac-switch":
        parser.error("--room-ready requires Mac-switch")
    if args.room_minutes is not None and args.gate not in {"C-room-services", "Mac-switch"}:
        parser.error("--room-minutes requires C-room-services or Mac-switch")
    room_minutes = DEFAULT_ROOM_MINUTES if args.room_minutes is None else args.room_minutes
    try:
        room_seconds(room_minutes)
    except ValueError as error:
        parser.error(str(error))
    if args.astra_keychain_service and args.gate != "Mac-switch":
        parser.error("--astra-keychain-service requires Mac-switch")
    if args.gemini_keychain_service and args.gate != "Mac-switch":
        parser.error("--gemini-keychain-service requires Mac-switch")
    if args.gemini_api_key_env and args.gate != "Mac-switch":
        parser.error("--gemini-api-key-env requires Mac-switch")
    if args.gemini_keychain_service and args.gemini_api_key_env:
        parser.error("Select at most one Gemini credential source")
    if args.gemini_max_requests < 1 or (args.gemini_max_requests != 8 and args.gate != "Mac-switch"):
        parser.error("--gemini-max-requests requires Mac-switch and a positive request budget")
    if ((args.local_services and args.gate not in {"Mac-switch", "C-worker", "C-foreground"})
            or (args.allowed_origin and args.gate != "Mac-switch")):
        parser.error("Local serving requires Mac-switch, C-worker or C-foreground. Origins apply to Mac-switch.")
    if args.daemon and (not args.local_services or args.room_minutes is not None):
        parser.error("--daemon requires --local-services and cannot use --room-minutes")
    if args.local_services and args.gate in {"C-worker", "C-foreground"} and not args.daemon:
        parser.error("Local text services require --daemon for supervisor management")
    if args.gpu_memory_utilization is not None and (
            args.gate not in {"C-text", "C-worker", "C-foreground"}
            or not 0 < args.gpu_memory_utilization <= 0.95):
        parser.error("--gpu-memory-utilization requires C-text, C-worker or C-foreground and a fraction in (0, 0.95]")
    if args.local_foreground_ready and (args.gate != "Mac-switch" or not args.local_services or args.room_ready
            or not args.model_turns or not (args.studio_reference or args.synthetic_reference or args.voice_bank)):
        parser.error("Local readiness requires Mac-switch with local streamed foreground and an approved voice")
    if args.asr_replica_port and (args.gate != "Mac-switch" or not args.local_services
                                  or not args.with_microphone or args.semantic_listener):
        parser.error("--asr-replica-port requires Mac-switch with local Nemotron microphone services")
    if args.webrtc_microphone and (args.gate != "Mac-switch" or not args.local_services or not args.model_turns):
        parser.error("--webrtc-microphone requires Mac-switch with local streamed foreground services")
    if args.webrtc_replies and not args.webrtc_microphone:
        parser.error("--webrtc-replies requires --webrtc-microphone")
    if (args.turn_url and not args.webrtc_microphone) or (args.turn_relay_only and not args.turn_url):
        parser.error("--turn-url requires --webrtc-microphone. --turn-relay-only requires --turn-url.")
    if (args.prosody_tags or args.s1_micro_tools or args.shadow_s2 or args.natural_persona) and (args.gate != "Mac-switch" or not args.model_turns):
        parser.error("--prosody-tags, --s1-micro-tools, --shadow-s2 and --natural-persona require Mac-switch with --model-turns")
    if args.voice_bank and args.gate != "Mac-switch":
        parser.error("--voice-bank requires Mac-switch")
    if args.gate == "C-room-services" and bool(args.foreground_base) != bool(args.foreground_model):
        parser.error("Room foreground selection requires both --foreground-base and --foreground-model")
    if args.model_register and (args.gate not in {"C-foreground", "C-room-services", "Mac-switch"}
            or args.shared_text or (args.gate == "Mac-switch" and not (args.foreground_job or args.local_services))):
        parser.error("--model-register requires a dedicated foreground")
    foreground_pin = CONFIG["assets"][args.foreground_base or "C-s1"]
    replay_settings = CONFIG["text_replay"]
    if args.foreground_base == "C-s1-dense":
        replay_settings = dict(replay_settings, tokenizer_files={**replay_settings["tokenizer_files"],
                               "config.json": replay_settings["dense_config_sha256"]})
    if args.clarification_check and (args.gate != "C-text" or any((args.archive, args.probe, args.source))):
        parser.error("--clarification-check selects a separate frozen C-text prompt comparison")
    if args.arithmetic_reasoning and (args.gate != "C-text" or not args.probe or not args.source or args.archive):
        parser.error("--arithmetic-reasoning requires the frozen arithmetic probe and speech audit")
    if args.register_routing and (args.gate != "C-text" or not args.archive or args.probe or args.source):
        parser.error("--register-routing requires only the frozen V4 holdout as evaluation input")
    if args.pending_routing and (args.gate != "C-text" or not args.archive or args.probe or args.source
                                 or args.register_routing):
        parser.error("--pending-routing requires the frozen V4 holdout and its own C-text run")
    if args.qualitative_delta and args.gate not in {"Curriculum-review", "Curriculum-judge", "Curriculum-audit", "Curriculum-merge"}:
        parser.error("--qualitative-delta applies to curriculum review, judging, audit and merge")
    if args.shard_map is not None and args.gate not in {
            "Curriculum-teacher", "Curriculum-qualitative-teacher", "Curriculum-judge",
            "Curriculum-render-assistant", "Curriculum-speech-audit"}:
        parser.error("--shard-map applies to curriculum generation, assistant rendering and inference review")
    if args.node_local_compile_cache and args.gate not in {
            "Curriculum-teacher", "Curriculum-qualitative-teacher", "Curriculum-judge"}:
        parser.error("--node-local-compile-cache applies to the curriculum model servers")
    if args.reviewed_targets is not None and (args.gate != "Text-replay-count" or args.source is not None):
        parser.error("--reviewed-targets selects reviewed text targets instead of the draft --source")
    if args.replay_index is not None and args.gate != "Curriculum-text-examples":
        if args.gate != "Text-replay-count" or not (args.source or args.reviewed_targets):
            parser.error("--replay-index applies to a selected replay mix or Curriculum-text-examples")
    gate_b_plan = CONFIG["gate_b_scenes_sha256"]
    speech_pin = CONFIG["gate_b_kokoro"]
    if args.gate in {"B-probe-render", "B-probe-audit"}:
        speech_pin = dict(speech_pin, requests_sha256=CONFIG["competence_probe"]["requests_sha256"])
    repair_pin = dict(CONFIG["gate_b_repair"], review_sha256=CONFIG["gate_b_reviewed_audit_sha256"])
    if args.repair_set:
        if args.gate not in {"B-audio", "B-kokoro", "B-audit", "B-native-input", "B-native-codes",
                             "B-clean-train", "B-native", "B-native-score", "B-probe-replay", "B-probe-fit", "B-repair-plan", "B-repair-merge"}:
            parser.error("--repair-set selects the pinned replacement speech cohort for Gate B")
        repair_pin = {
            "first": repair_pin,
            "final": CONFIG["gate_b_final_repair"],
            "close": CONFIG["gate_b_closing_repair"],
        }[args.repair_set]
        if args.gate != "B-repair-plan":
            gate_b_plan = repair_pin["scenes_sha256"]
            speech_pin = dict(speech_pin, requests_sha256=repair_pin["requests_sha256"])
    if args.capture_probe_features and args.gate != "B-native":
        parser.error("--capture-probe-features is only available for B-native held-out replays")
    if args.synthetic_reference and args.gate != "Mac-switch":
        parser.error("--synthetic-reference requires Mac-switch")
    if args.asr_partials and (args.gate != "Mac-switch" or not args.with_microphone or args.semantic_listener):
        parser.error("--asr-partials requires Mac-switch with the Nemotron microphone listener")
    if args.prevoice and (args.gate != "Mac-switch" or not args.asr_partials):
        parser.error("--prevoice requires Mac-switch with --asr-partials")
    if args.partial_endpoint and (args.gate != "Mac-switch" or not args.asr_partials or args.ami_endpoint_fit):
        parser.error("--partial-endpoint requires Mac-switch with --asr-partials in a separate endpoint trial")
    if args.model_turns and (args.gate != "Mac-switch" or not args.asr_partials
            or not (args.foreground_job or args.local_services)
                             or any((args.prevoice, args.partial_endpoint, args.ami_endpoint_fit, args.model_register))):
        parser.error("--model-turns requires Mac-switch with dedicated foreground and incremental ASR")
    if args.tts_chunk_ramp and args.gate not in {"C-tts-stream", "C-speaker", "C-room-services"}:
        parser.error("--tts-chunk-ramp requires a Qwen speech service")
    if args.tts_cached_voice and (args.gate != "Mac-switch" or not (args.speaker_job or args.local_services)
                                  or not (args.studio_reference or args.synthetic_reference or args.voice_bank)):
        parser.error("--tts-cached-voice requires Mac-switch with a verified voice reference and audio service")
    if args.tts_speaker_embedding and (args.gate != "Mac-switch" or not (args.speaker_job or args.local_services)
                                      or not (args.studio_reference or args.synthetic_reference or args.voice_bank)):
        parser.error("--tts-speaker-embedding requires Mac-switch with a verified voice reference and audio service")
    if args.shared_text and args.gate != "C-room-services":
        parser.error("--shared-text requires C-room-services")
    if args.grounded_asr and (args.gate != "B-native" or args.capture_probe_features):
        parser.error("--grounded-asr selects a separate B-native connected replay")
    if args.room_trace and args.gate != "Live-room-score":
        parser.error("--room-trace is only available for Live-room-score")
    if args.foreground_job and (args.gate != "Mac-switch" or not args.with_microphone):
        parser.error("--foreground-job requires Mac-switch with microphone input")
    if args.ami_endpoint_fit or args.ami_endpoint_sha256:
        if (args.gate != "Mac-switch" or not args.with_microphone or args.semantic_listener
                or not (args.ami_endpoint_fit and args.ami_endpoint_sha256)):
            parser.error("The AMI fit and digest require Mac-switch with the Nemotron microphone listener")
    if args.gate == "A1-realtime":
        paths = [args.image, args.model, args.tokenizer, args.probe, args.out]
        if not all(paths):
            parser.error("A1-realtime requires --image, --model, --tokenizer, --probe and --out")
        voicechat(*paths, cudnn_legacy=args.cudnn_legacy)
    elif args.gate in {"A1-cpp", "A1-wire", "A1-wire-async"}:
        paths = [args.image,args.client_image,args.binary,args.model,args.probe,args.input_audio,args.out]
        if not all(paths):
            parser.error("A1 C++ requires both images, binary, model, probe, input fixtures and output")
        if args.gate in {"A1-wire", "A1-wire-async"}:
            voicechat_cpp_wire(*paths, asynchronous=args.gate == "A1-wire-async")
        else:
            voicechat_cpp(*paths)
    elif args.gate == "A1-wire-client":
        if not all((args.input_audio, args.out)):
            parser.error("A1-wire-client requires --input-audio and --out")
        import asyncio
        if __package__:
            from .voicechat_wire import run
        else:
            from voicechat_wire import run
        asyncio.run(run(args.input_audio, args.out, args.with_tool, args.followup_audio, args.tool_delay))
    elif args.gate in {"C-text", "C-worker", "C-foreground"}:
        if not (args.model and args.out and (args.image or args.local_services)):
            parser.error("Text serving requires --model and --out, plus --image on Slurm")
        diagnostic = None
        if args.gate == "C-text" and not args.context_holdout and (args.probe or args.source):
            if not all((args.probe, args.source)):
                parser.error("C-text arithmetic comparison needs the case directory --probe and audio audit --source")
            diagnostic = args.probe, args.source
        qwen_text(args.image, args.model, args.out, worker_seconds=0 if args.gate == "C-text" else 900,
                  foreground=args.gate == "C-foreground",
                  holdout=args.archive if args.gate == "C-text" and not args.context_holdout else None,
                  diagnostic=diagnostic, clarification_check=args.clarification_check,
                  arithmetic_reasoning=args.arithmetic_reasoning, register_routing=args.register_routing,
                  pending_routing=args.pending_routing, foreground_pin=foreground_pin, model_register=args.model_register,
                  context_inputs=(args.archive, args.probe) if args.context_holdout else None,
                  local_services=args.local_services,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  merged_foreground_receipt=args.merged_foreground_receipt,
                  lora_adapter=args.lora_adapter,
                  enable_prompt_embeds=args.enable_prompt_embeds)
    elif args.gate == "C-arithmetic-score":
        if not all((args.probe, args.source, args.archive, args.out)):
            parser.error("C-arithmetic-score needs --probe plan, --source speech audit, --archive Qwen result and --out")
        if bool(args.native_grades) != bool(args.runtime):
            parser.error("Pass both --native-grades and --runtime native captures for a paired score")
        from duplex_v2.competence_grade import score_text
        native = (args.native_grades, args.runtime) if args.native_grades else None
        score_text(args.probe, args.source, args.archive, args.out, CONFIG["competence_probe"],
                   foreground_pin, speech_pin["asr_revision"], native, candidate_export=args.model)
    elif args.gate == "C-qa-retention":
        if not all((args.probe, args.runtime, args.archive, args.source, args.out)):
            parser.error("C-qa-retention needs the plan --probe, speech audit --runtime, baseline --archive, "
                         "candidate --source and --out")
        from duplex_v2.competence_grade import compare_qa_retention

        compare_qa_retention(args.probe, args.runtime, args.archive, args.source, args.out, CONFIG["competence_probe"])
    elif args.gate == "C-delegation-credit":
        if not all((args.archive, args.source, args.probe, args.out)):
            parser.error("C-delegation-credit needs --archive roster, --source foreground capture, "
                         "--probe expert capture and --out")
        from duplex_v2.competence_grade import delegation_credit

        delegation_credit(args.archive, args.source, args.probe, args.out,
                          CONFIG["assets"]["C-s1"], CONFIG["assets"]["C-s1-dense"])
    elif args.gate == "C-context-score":
        if not all((args.archive, args.source, args.out)):
            parser.error("C-context-score requires --archive comparison, --source frozen cases and --out")
        from duplex_v2.competence_grade import context_holdout_review

        if bool(args.runtime) != bool(args.model):
            parser.error("Candidate scoring needs both --runtime candidate capture and --model trained export")
        models = {arm: CONFIG["assets"][arm] for arm in ("C-s1-dense", "C-s1")}
        context_holdout_review(args.archive, args.source, args.out, CONFIG["context_holdout"], models, args.probe,
                               candidate=args.runtime, export=args.model)
    elif args.gate == "C-clarification-score":
        if not all((args.archive, args.out)):
            parser.error("C-clarification-score needs --archive Qwen output and --out; --probe accepts blind marks")
        from duplex_v2.competence_grade import clarification_review, paired_clarification_review
        if args.source:
            if not args.model:
                parser.error("Paired clarification scoring needs --source baseline and --model trained export")
            paired_clarification_review(args.source, args.archive, args.out, CONFIG["clarification_check"],
                                        foreground_pin, args.probe, candidate_export=args.model)
        else:
            clarification_review(args.archive, args.out, CONFIG["clarification_check"],
                                 foreground_pin, args.probe, candidate_export=args.model)
    elif args.gate == "C-dynamics-windows":
        if not all((args.archive, args.source, args.admission, args.out)):
            parser.error("C-dynamics-windows requires aligned --archive, assembled --source, --admission and --out")
        from duplex_v2.dynamics_reward import prepare_interaction_windows

        prepare_interaction_windows(args.archive, args.source, args.admission, args.out, foreground_pin)
    elif args.gate == "C-train-sft":
        if not all((args.archive, args.probe, args.admission, args.model, args.out)):
            parser.error("C-train-sft requires compiled --archive, --probe batch plan, --admission, --model and --out")
        from duplex_v2.sft_train import run_slurm

        settings = CONFIG["qwen_sft"]
        if args.lora_rank is not None:
            settings = dict(settings, learning_rate=3e-5)
        run_slurm(args.archive, args.probe, args.admission, args.model, args.out, foreground_pin,
                  settings, resume=args.resume_checkpoint, checkpoint_every=args.checkpoint_every,
                  activation_checkpointing=args.activation_checkpointing,
                  delta_kernel=CONFIG["qwen_delta_kernel"], lora_rank=args.lora_rank,
                  action_lr=args.action_lr)
    elif args.gate == "C-admit-foreground":
        if not all((args.archive, args.source, args.probe, args.model, args.out)):
            parser.error("C-admit-foreground needs teacher --archive, replay --source, frozen --probe root, --model and --out")
        from duplex_v2.foreground_corpus import compile_and_admit
        compile_and_admit(args.archive, args.source, args.probe, args.model, args.out, replay_settings, foreground_pin)
    elif args.gate == "C-export-sft":
        if not all((args.archive, args.model, args.out)):
            parser.error("C-export-sft needs a published update --archive, pinned base --model and fresh --out")
        from duplex_v2.sft_train import export_foreground

        export_foreground(args.archive, args.model, args.out, foreground_pin)
    elif args.gate == "C-room-services":
        paths = (args.image, args.model, args.audio_image, args.speaker_model, args.listener_model,
                 args.listener_deps, args.input_audio, args.out)
        if not all(paths):
            parser.error("C-room-services needs both images, the text, speaker and listener snapshots, "
                         "listener dependencies, the reference WAV and a fresh --out")
        from duplex_v2.room_services import run

        candidate = (args.foreground_model, args.foreground_base, foreground_pin) if args.foreground_model else None
        run(*paths, tts_chunk_ramp=args.tts_chunk_ramp, shared_text=args.shared_text, foreground_candidate=candidate,
            model_register=args.model_register, room_minutes=room_minutes)
    elif args.gate == "C-asr":
        if not all((args.model, args.input_audio, args.out)):
            parser.error("C-asr requires --model, --input-audio and --out")
        nemotron_asr(args.model, args.input_audio, args.out)
    elif args.gate in {"C-tts-stream", "C-speaker"}:
        if not all((args.image, args.model, args.input_audio, args.out)):
            parser.error("Gate C speech requires --image, --model, --input-audio and --out")
        qwen_tts(args.image, args.model, args.input_audio, args.out,
                 serve_seconds=900 if args.gate == "C-speaker" else 0,
                 listener=args.listener_model, listener_deps=args.listener_deps, chunk_ramp=args.tts_chunk_ramp)
    elif args.gate == "C-listener":
        if not args.model:
            parser.error("C-listener requires --model")
        if __package__:
            from .stream_asr import serve
        else:
            from stream_asr import serve
        serve(args.model, port=18128 if args.port is None else args.port)
    elif args.gate == "C-semantic-listener":
        if not all((args.model, args.archive)):
            parser.error("C-semantic-listener requires the model asset receipt and the Mimi load receipt as --archive")
        if __package__:
            from .stream_asr import serve_semantic
        else:
            from stream_asr import serve_semantic
        serve_semantic(args.model, args.archive)
    elif args.gate == "A2-compat":
        if not all((args.image, args.model, args.input_audio, args.out)):
            parser.error("A2-compat requires --image, --model, --input-audio and --out")
        omni_compat(args.image, args.model, args.input_audio, args.out, args.cache)
    elif args.gate == "A2-probe-client":
        if not all((args.input_audio, args.out)):
            parser.error("A2-probe-client requires --input-audio and --out")
        omni_probe(args.input_audio, args.out)
    elif args.gate == "A2-native-client":
        if not all((args.input_audio, args.out)):
            parser.error("A2-native-client requires the paced input WAV and --out")
        import asyncio
        if __package__:
            from .duplexomni_wire import replay
        else:
            from duplexomni_wire import replay
        asyncio.run(replay(args.input_audio, args.out, args.followup_audio))
    elif args.gate == "A2-native":
        if not all((args.image, args.client_image, args.archive, args.runtime, args.model, args.input_audio, args.out)):
            parser.error("A2-native requires both images, the built --archive, runtime, model, input WAV and output")
        if __package__:
            from .duplexomni_native import run
        else:
            from duplexomni_native import run
        run(args.image, args.client_image, args.archive, args.runtime, args.model, args.input_audio, args.probe,
            args.followup_audio, args.out, CONFIG, ready_server, Path(__file__).resolve())
    elif args.gate == "A2-runtime":
        if not all((args.image, args.archive, args.out)):
            parser.error("A2-runtime requires the build image, --archive and --out")
        if __package__:
            from .duplexomni_native import prepare_runtime
        else:
            from duplexomni_native import prepare_runtime
        prepare_runtime(args.image, args.archive, args.out, CONFIG, install_receipt=args.probe,
                        dependencies=args.source)
    elif args.gate == "A2-build":
        if not all((args.image, args.source, args.torch_wheel, args.out)):
            parser.error("A2-build requires --image, --source, --torch-wheel and --out")
        if __package__:
            from .duplexomni_build import build
        else:
            from duplexomni_build import build
        build(args.image, args.source, args.torch_wheel, args.out, CONFIG)
    elif args.gate == "B-native":
        if not all((args.archive, args.arm, args.out)):
            parser.error("B-native requires --archive, --arm and --out")
        if (args.arm == "clean") != bool(args.model):
            parser.error("Only the clean arm takes --model, pointing to a completed B-inference-export directory")
        if args.repair_set and args.arm != "clean":
            parser.error("Only the clean arm selects a training plan with --repair-set")
        if __package__:
            from .native_bakeoff import run
        else:
            from native_bakeoff import run
        replay_config = dict(CONFIG["persona_bakeoff"], asr_revision=CONFIG["gate_b_kokoro"]["asr_revision"])
        run(args.archive, args.out, args.arm, replay_config, args.capture_probe_features,
            native=CONFIG["gate_b_native"], training=CONFIG["gate_b_train"], plan=gate_b_plan, trained=args.model,
            grounded_asr=args.grounded_asr)
    elif args.gate == "B-native-score":
        if not all((args.archive, args.source, args.model, args.probe, args.out)):
            parser.error("B-native-score requires the holdout archive, released --source, clean --model, "
                         "export summary --probe and report --out")
        from duplex_v2.gate_b_compare import compare
        result = compare(args.archive, args.source, args.model, args.probe, args.out, CONFIG["persona_bakeoff"],
                         CONFIG["gate_b_native"], CONFIG["gate_b_train"], gate_b_plan,
                         CONFIG["gate_b_kokoro"]["asr_revision"])
        print(json.dumps({arm: data["stats"] for arm, data in result["comparison"].items()}), flush=True)
    elif args.gate == "B-probe-plan":
        if not all((args.archive, args.source, args.out)):
            parser.error("B-probe-plan requires exact Gate B training scenes, frozen holdout --source and --out")
        from duplex_v2.competence import generate
        generate(args.archive, args.source, args.out, CONFIG["competence_probe"],
                 CONFIG["gate_b_closing_repair"]["scenes_sha256"], CONFIG["persona_bakeoff"]["inputs_sha"])
    elif args.gate == "B-probe-replay":
        if (not all((args.archive, args.source, args.probe, args.input_audio, args.out))
                or args.arm not in {"released", "clean"} or (args.arm == "clean") != bool(args.model)):
            parser.error("B-probe-replay requires the native --archive, plan --source, speech audit --probe, "
                         "--input-audio clips, --out and a full-weight --arm. The clean arm also needs --model.")
        if not os.environ.get("SLURM_JOB_ID"):
            parser.error("B-probe-replay needs one assigned Isambard GPU per task")
        from duplex_v2.competence import probe_inputs
        from duplex_v2.native_bakeoff import run
        rank, world = (int(os.environ.get(key, default))
                       for key, default in (("SLURM_PROCID", "0"), ("SLURM_NTASKS", "1")))
        probe_data = probe_inputs(args.source, args.input_audio, args.probe, CONFIG["competence_probe"],
                                  CONFIG["gate_b_kokoro"]["asr_revision"], rank, world)
        args.out.mkdir(parents=True, exist_ok=True)
        run(args.archive, args.out / f"rank-{rank:02d}", args.arm, CONFIG["persona_bakeoff"], capture_probe=True,
            native=CONFIG["gate_b_native"], training=CONFIG["gate_b_train"], plan=gate_b_plan, trained=args.model,
            probe_data=probe_data)
    elif args.gate == "B-probe-grade":
        if not all((args.archive, args.source, args.model, args.out)) or not os.environ.get("SLURM_JOB_ID"):
            parser.error("B-probe-grade needs the plan --archive, capture --source, pinned Whisper --model, "
                         "report --out and one allocated GPU")
        from duplex_v2.competence_grade import run
        run(args.archive, args.source, args.model, args.out, CONFIG["competence_probe"],
            CONFIG["gate_b_kokoro"]["asr_revision"])
    elif args.gate == "B-probe-fit":
        if not all((args.archive, args.source, args.probe, args.model, args.out)):
            parser.error("B-probe-fit needs the plan --archive, capture --source, independent answer review "
                         "--probe, clean export summary --model and report --out")
        from duplex_v2.competence_fit import run
        trained = json.loads(args.model.read_text())
        training = CONFIG["gate_b_train"]
        updates = 500 * training["epochs"] // (training["accumulation"] * training["world"])
        if (trained["context_commit"] != CONFIG["gate_b_native"]["context_commit"]
                or trained["plan_sha256"] != gate_b_plan or trained["optimizer_updates"] != updates):
            parser.error("B-probe-fit requires the complete clean export for this speech plan")
        settings = dict(CONFIG["competence_probe"], asr_revision=CONFIG["gate_b_kokoro"]["asr_revision"])
        run(args.archive, args.source, args.probe, args.out, settings, trained["model_sha256"])
    elif args.gate == "B-scenes":
        if not all((args.archive, args.out)):
            parser.error("B-scenes requires the pinned AMI events file as --archive and an --out directory")
        if __package__:
            from .gate_b_scenes import generate
        else:
            from gate_b_scenes import generate
        generate(args.archive, args.out, CONFIG["ami_headsets"])
    elif args.gate == "B-audio":
        if not all((args.archive, args.out)):
            parser.error("B-audio requires the pinned --archive scenes and --out")
        if __package__:
            from .gate_b_audio import assemble
        else:
            from gate_b_audio import assemble
        assemble(args.archive, args.out, gate_b_plan, args.input_audio)
    elif args.gate in {"B-kokoro", "B-probe-render"}:
        if not all((args.archive, args.model, args.out)):
            parser.error("B-kokoro requires the pinned speech requests, cached --model directory and --out")
        if __package__:
            from .gate_b_kokoro import render
        else:
            from gate_b_kokoro import render
        render(args.archive, args.model, args.out, speech_pin, reuse=args.source if args.gate == "B-probe-render" else None)
    elif args.gate in {"B-audit", "B-probe-audit"}:
        if not all((args.archive, args.model, args.input_audio, args.out)):
            parser.error("B-audit requires the pinned requests, local --model, --input-audio clips and --out")
        if __package__:
            from .gate_b_audit import audit
        else:
            from gate_b_audit import audit
        audit(args.archive, args.input_audio, args.model, args.out, speech_pin)
    elif args.gate == "B-audit-review":
        if not all((args.archive, args.input_audio, args.probe, args.out)):
            parser.error("B-audit-review requires the original requests, clips, audit and a separate output")
        if __package__:
            from .gate_b_audit import reassess
        else:
            from gate_b_audit import reassess
        reassess(args.archive, args.input_audio, args.probe, args.out, CONFIG["gate_b_kokoro"],
                 CONFIG["gate_b_first_audit_sha256"])
    elif args.gate == "B-repair-plan":
        if not all((args.archive, args.probe, args.out)):
            parser.error("B-repair-plan requires the original scene plan, reviewed speech audit and separate output")
        if __package__:
            from .gate_b_audit import closing_utterance, remaining_utterance, repair_plan, repair_utterance
        else:
            from gate_b_audit import closing_utterance, remaining_utterance, repair_plan, repair_utterance
        source_sha, correction = {
            "first": (CONFIG["gate_b_scenes_sha256"], repair_utterance),
            "final": (CONFIG["gate_b_repair"]["scenes_sha256"], remaining_utterance),
            "close": (CONFIG["gate_b_final_repair"]["scenes_sha256"], closing_utterance),
        }[args.repair_set or "first"]
        repair_plan(args.archive, args.probe, args.out, source_sha, repair_pin["review_sha256"],
                    correction=correction)
    elif args.gate == "B-repair-merge":
        if not all((args.archive, args.source, args.probe, args.input_audio, args.runtime, args.out)):
            parser.error("B-repair-merge requires the repair plan, old clips and review, replacement clips and audit, and output")
        if __package__:
            from .gate_b_audit import merge_repairs
        else:
            from gate_b_audit import merge_repairs
        merge_repairs(args.archive, args.source, args.probe, args.input_audio, args.runtime, args.out,
                      dict(repair_pin, asr_revision=speech_pin["asr_revision"]))
    elif args.gate == "B-native-input":
        if not all((args.archive, args.source, args.probe, args.out)) or not args.probe.is_dir():
            parser.error("B-native-input requires the scene plan, assembled audio, --probe audit directory and output")
        if __package__:
            from .gate_b_audio import native_alignment
        else:
            from gate_b_audio import native_alignment
        native_alignment(args.archive, args.source, args.probe, args.out, gate_b_plan)
    elif args.gate == "B-native-codes":
        if not all((args.archive, args.source, args.out)):
            parser.error("B-native-codes requires the native-input archive, assembled audio source and output")
        if __package__:
            from .gate_b_codec import compile_inputs
        else:
            from gate_b_codec import compile_inputs
        compile_inputs(args.source, args.archive, args.out, gate_b_plan, CONFIG["gate_b_native"])
    elif args.gate == "B-clean-train":
        if not all((args.archive, args.out)):
            parser.error("B-clean-train requires the complete native code archive and a fresh output path")
        if __package__:
            from .gate_b_train import run
        else:
            from gate_b_train import run
        run(args.archive, args.out, gate_b_plan, CONFIG["gate_b_native"], CONFIG["gate_b_train"])
    elif args.gate == "B-inference-export":
        if not all((args.archive, args.out)):
            parser.error("B-inference-export requires a completed Gate B milestone and a fresh output path")
        if __package__:
            from .gate_b_train import export_for_inference
        else:
            from gate_b_train import export_for_inference
        export_for_inference(args.archive, args.out, CONFIG["gate_b_native"], CONFIG["gate_b_train"])
    elif args.gate == "AMI-timing":
        if not all((args.archive, args.out)):
            parser.error("AMI-timing requires the pinned --archive and --out")
        if __package__:
            from .ami_timing import extract
        else:
            from ami_timing import extract
        extract(args.archive, args.out, CONFIG["ami_manual"])
    elif args.gate == "AMI-headsets":
        if not all((args.archive, args.out)):
            parser.error("AMI-headsets requires the pinned timing export as --archive and the corpus --out directory")
        if __package__:
            from .ami_audio import acquire
        else:
            from ami_audio import acquire
        acquire(args.archive, args.out, CONFIG["ami_headsets"],
                Path(args.cache) if args.cache else None, args.allow_download)
    elif args.gate == "AMI-endpoint":
        if not all((args.archive, args.out)):
            parser.error("AMI-endpoint requires the complete indexed headset cohort and fresh output")
        if __package__:
            from .ami_endpoint import run
        else:
            from ami_endpoint import run
        run(args.archive, args.out, CONFIG["ami_headsets"], CONFIG["ami_endpoint"])
    elif args.gate == "AMI-lexical-endpoint":
        if not all((args.archive, args.probe, args.out)):
            parser.error("AMI-lexical-endpoint requires the timing export, --probe annotation ZIP and fresh output")
        if __package__:
            from .ami_endpoint import run_lexical
        else:
            from ami_endpoint import run_lexical
        run_lexical(args.archive, args.probe, args.out, CONFIG["ami_headsets"],
                    CONFIG["ami_endpoint"], CONFIG["ami_manual"])
    elif args.gate == "AMI-matched-endpoints":
        if not all((args.archive, args.probe, args.out)):
            parser.error("AMI-matched-endpoints requires the indexed headsets, annotation ZIP and fresh output")
        if __package__:
            from .ami_endpoint import run_matched_endpoints
        else:
            from ami_endpoint import run_matched_endpoints
        run_matched_endpoints(args.archive, args.probe, args.out, CONFIG["ami_headsets"],
                              CONFIG["ami_endpoint"], CONFIG["ami_manual"])
    elif args.gate == "AMI-curriculum":
        if not all((args.archive, args.out)):
            parser.error("AMI-curriculum requires the indexed AMI headset archive and a fresh output")
        if __package__:
            from .ami_audio import export_curriculum_windows
        else:
            from ami_audio import export_curriculum_windows
        settings = CONFIG["ami_curriculum"]
        export_curriculum_windows(args.archive, args.out, settings["audio_index_sha256"], settings["episode_targets"])
    elif args.gate == "Curriculum-plan":
        if not all((args.archive, args.out)):
            parser.error("Curriculum-plan requires a pinned AMI curriculum export and a fresh output")
        from duplex_v2.curriculum import generate
        generate(args.archive, args.out, CONFIG["curriculum"])
    elif args.gate == "Curriculum-balance":
        if not all((args.archive, args.out)):
            parser.error("Curriculum-balance needs the pinned original plan --archive and a fresh --out")
        from duplex_v2.curriculum import rebalance
        rebalance(args.archive, args.out, CONFIG["curriculum"])
    elif args.gate == "Curriculum-qualitative-delta":
        if not all((args.archive, args.out)):
            parser.error("Curriculum-qualitative-delta needs the balanced --archive and an --out directory")
        from duplex_v2.curriculum import qualitative_delta
        qualitative_delta(args.archive, args.out, CONFIG["curriculum"]["truth_sha256"],
                          CONFIG["curriculum_delta"]["draft_truth_sha256"], CONFIG["curriculum_delta"]["episodes"])
    elif args.gate in {"Curriculum-teacher", "Curriculum-qualitative-teacher", "Curriculum-judge"}:
        if not all((args.archive, args.image, args.model, args.out)):
            parser.error(f"{args.gate} requires --archive, --image, --model and --out")
        run_teacher(args.archive, args.image, args.model, args.out, review=args.gate == "Curriculum-judge",
                    qualitative=args.gate == "Curriculum-qualitative-teacher" or args.qualitative_delta,
                    shard_map=args.shard_map, node_local_compile_cache=args.node_local_compile_cache)
    elif args.gate == "Curriculum-review":
        if not all((args.archive, args.source, args.out)):
            parser.error("Curriculum-review needs the pinned plan --archive, teacher candidates --source and --out")
        from duplex_v2.curriculum_teacher import review_requests
        settings, truth_sha = curriculum_pins(args.qualitative_delta)
        review_requests(args.archive, args.source, args.out, settings, truth_sha,
                        CONFIG["assets"]["Teacher-qwen"], control_examples=4 if args.qualitative_delta else 2)
    elif args.gate == "Curriculum-judge-challenge":
        if not args.out:
            parser.error("Curriculum-judge-challenge needs a fresh --out")
        from duplex_v2.curriculum_teacher import judge_challenges

        teacher, truth_sha = curriculum_pins(False)
        judge_challenges(args.out, CONFIG["curriculum_judge_challenge"], CONFIG["assets"]["Teacher-qwen"],
                         truth_sha, teacher["requests_sha256"])
    elif args.gate == "Curriculum-audit":
        if not all((args.archive, args.source, args.out)):
            parser.error("Curriculum-audit needs the review pack --archive, reviewer decisions --source and --out")
        from duplex_v2.curriculum_teacher import audit_judgments
        _, truth_sha = curriculum_pins(args.qualitative_delta)
        audit_judgments(args.archive, args.source, args.out,
                        dict(CONFIG["curriculum_judge"], **CONFIG["curriculum_audit"]),
                        truth_sha, CONFIG["assets"]["Teacher-qwen"],
                        CONFIG["assets"]["C-s1"])
    elif args.gate == "Curriculum-review-page":
        if not all((args.archive, args.out)):
            parser.error("Curriculum-review-page needs the blinded audit --archive and a fresh --out HTML file")
        from duplex_v2.curriculum_teacher import export_review_page

        export_review_page(args.archive, args.out)
    elif args.gate == "Curriculum-merge":
        if not all((args.archive, args.source, args.out)) or args.automated_review == bool(args.probe):
            parser.error("Curriculum-merge needs --archive, --source, --out and exactly one of "
                         "--probe human ratings or --automated-review")
        from duplex_v2.curriculum_teacher import merge_reviewed
        settings, truth_sha = curriculum_pins(args.qualitative_delta)
        merge_reviewed(args.archive, args.source, args.probe, args.out, truth_sha,
                       settings["episodes"], CONFIG["assets"]["C-s1"])
    elif args.gate == "Curriculum-compose":
        if not all((args.archive, args.source, args.probe, args.out)):
            parser.error("Curriculum-compose needs the balanced draft --archive, original merge --source, "
                         "qualitative merge --probe and --out")
        from duplex_v2.curriculum_teacher import compose_balanced
        compose_balanced(args.archive, args.source, args.probe, args.out, CONFIG["curriculum"]["truth_sha256"],
                         CONFIG["curriculum_delta"]["truth_sha256"], CONFIG["curriculum_delta"]["draft_truth_sha256"],
                         CONFIG["curriculum"]["episodes"])
    elif args.gate == "Curriculum-text-targets":
        if not all((args.archive, args.model, args.out)):
            parser.error("Curriculum-text-targets requires --archive composed corpus, --model pinned tokenizer and --out")
        from duplex_v2.sft_data import export_text_targets

        export_text_targets(args.archive, args.model, args.out, CONFIG["curriculum_delta"]["draft_truth_sha256"],
                            CONFIG["curriculum"]["episodes"], replay_settings, foreground_pin)
    elif args.gate == "Curriculum-text-examples":
        if not all((args.archive, args.source, args.probe, args.replay_index, args.model, args.out)):
            parser.error("Curriculum-text-examples requires --archive targets, --source replay, --probe mix, "
                         "--replay-index, --model and --out")
        from duplex_v2.sft_data import compile_text_examples

        compile_text_examples(args.archive, args.source, args.probe, args.replay_index, args.model, args.out,
                              replay_settings, foreground_pin)
    elif args.gate == "Curriculum-batches":
        if not all((args.archive, args.world_size, args.out)):
            parser.error("Curriculum-batches requires --archive compiled examples, --world-size and --out")
        from duplex_v2.sft_data import plan_batches

        settings = CONFIG["sft_batch_plan"]
        if args.max_padded_tokens_per_microbatch is not None:
            examples_per_rank = settings["examples_per_microbatch"] * settings["microbatches_per_update"]
            settings = dict(settings, examples_per_microbatch=examples_per_rank, microbatches_per_update=1,
                            max_padded_tokens_per_microbatch=args.max_padded_tokens_per_microbatch)
        plan_batches(args.archive, args.out, args.world_size, args.epoch, settings)
    elif args.gate == "Curriculum-admit":
        if not all((args.archive, args.source, args.mix_receipt, args.s1_selection, args.gate_comparison, args.out)):
            parser.error("Curriculum-admit requires --archive, --source, --mix-receipt, "
                         "--s1-selection, --gate-comparison and --out")
        if args.text_only:
            if any((args.probe, args.input_audio, args.studio_reference, args.synthetic_voice_manifest)):
                parser.error("Supply audio evidence only for speech-aligned admission")
        elif not all((args.probe, args.input_audio)) or (
                (args.studio_reference is None) == (args.synthetic_voice_manifest is None)):
            parser.error("Speech-aligned admission requires --probe, --input-audio and exactly one "
                         "of --studio-reference or --synthetic-voice-manifest")
        from duplex_v2.sft_data import admit_examples

        admit_examples(args.archive, args.source, args.mix_receipt, args.probe, args.input_audio,
                      args.s1_selection, args.studio_reference, args.out, foreground_pin,
                      CONFIG["curriculum"]["episodes"], gate_comparison=args.gate_comparison,
                      synthetic_manifest=args.synthetic_voice_manifest, text_only=args.text_only)
    elif args.gate == "Curriculum-render-assistant":
        if not all((args.archive, args.studio_reference, args.image, args.model, args.out)):
            parser.error("Curriculum-render-assistant requires --archive audio plan, --studio-reference, --image, --model and --out")
        job = os.environ.get("SLURM_JOB_ID")
        if not job or not job.isdigit():
            parser.error("Curriculum rendering requires a bounded Slurm GPU job")
        from duplex_v2.curriculum_voice import render_assistant
        from duplex_v2.speech import QwenSpeaker

        repo, revision = CONFIG["assets"]["C-tts"]
        if args.model.resolve().parts[-3:] != ('models--' + repo.replace('/', '--'), 'snapshots', revision):
            parser.error("Curriculum rendering requires the pinned Qwen TTS snapshot")
        tasks = int(os.environ.get("SLURM_STEP_NUM_TASKS") or os.environ.get("SLURM_NTASKS", "1"))
        world = tasks if args.world_size is None else args.world_size
        rank = curriculum_shard_rank(tasks, int(os.environ.get("SLURM_PROCID", "0")), world, args.shard_map)
        if world > 1:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not visible or "," in visible or "SLURM_LOCALID" not in os.environ:
                parser.error("Sharded assistant rendering requires one visible GPU per Slurm task")
        port = 18127 + int(os.environ.get("SLURM_LOCALID", "0"))

        @contextmanager
        def open_speaker(reference, voice):
            attempt = args.out / (f"attempt-{job}-{rank:02d}" if world > 1 else f"attempt-{job}")
            attempt.mkdir()
            command = ["apptainer", "exec", "--nv", "--bind", "/projects,/lus",
                       "--env", "HF_HUB_OFFLINE=1", "--env", "TRANSFORMERS_OFFLINE=1", str(args.image),
                       "vllm-omni", "serve", str(args.model), "--omni", "--host", "127.0.0.1",
                       "--port", str(port), "--served-model-name", "duplex-v2-tts"]
            with ready_server(command, port, attempt):
                yield QwenSpeaker(f"http://127.0.0.1:{port}/v1/audio/speech", reference,
                                  {"sha256": voice["assistant_voice_reference_sha256"],
                                   "transcript": voice["reference_transcript"]})

        print(json.dumps(render_assistant(args.archive, args.studio_reference, args.out,
                                 (repo, revision), open_speaker, shard=(rank, world))), flush=True)
    elif args.gate == "Curriculum-render-user":
        if not all((args.archive, args.model, args.out)):
            parser.error("Curriculum-render-user requires --archive audio plan, cached --model and --out")
        from duplex_v2.curriculum_voice import curriculum_requests
        from duplex_v2.gate_b_kokoro import render

        _, requests_sha = curriculum_requests(args.archive)
        pin = CONFIG["gate_b_kokoro"]
        pin = dict(pin, requests_sha256=requests_sha, voice_by_role={"user": pin["voice_by_role"]["user"]})
        render(args.archive / "speech_requests.jsonl", args.model, args.out, pin, reuse=args.source, role="user")
    elif args.gate == "Curriculum-speech-clips":
        if not all((args.archive, args.source, args.input_audio, args.out)):
            parser.error("Curriculum-speech-clips requires --archive audio plan, --source assistant clips, "
                         "--input-audio user clips and --out")
        from duplex_v2.curriculum_voice import combine_voice_clips

        combine_voice_clips(args.archive, args.source, args.input_audio, args.out,
                            synthetic_manifest=args.synthetic_voice_manifest)
    elif args.gate == "Curriculum-speech-audit":
        if not all((args.archive, args.model, args.input_audio, args.out)):
            parser.error("Curriculum-speech-audit requires --archive audio plan, --model Whisper, --input-audio clips and --out")
        if not os.environ.get("SLURM_JOB_ID"):
            parser.error("Curriculum speech audit requires a bounded Slurm GPU job")
        from duplex_v2.curriculum_voice import curriculum_requests
        from duplex_v2.gate_b_audit import audit, audit_curriculum_shard

        _, requests_sha = curriculum_requests(args.archive)
        pin = dict(CONFIG["gate_b_kokoro"], requests_sha256=requests_sha)
        requests = args.archive / "speech_requests.jsonl"
        tasks = int(os.environ.get("SLURM_STEP_NUM_TASKS") or os.environ.get("SLURM_NTASKS", "1"))
        if args.world_size is not None or tasks > 1:
            world = tasks if args.world_size is None else args.world_size
            rank = curriculum_shard_rank(tasks, int(os.environ.get("SLURM_PROCID", "0")), world, args.shard_map)
            audit_curriculum_shard(requests, args.input_audio, args.model, args.out, pin, rank, world,
                                   reuse=args.source)
        else:
            if args.shard_map is not None:
                parser.error("Resuming an audit shard requires the original --world-size")
            audit(requests, args.input_audio, args.model, args.out, pin, curriculum=True, reuse=args.source)
    elif args.gate == "Curriculum-word-clock-probe":
        if not all((args.archive, args.input_audio, args.model, args.out)) or not os.environ.get("SLURM_JOB_ID"):
            parser.error("Curriculum-word-clock-probe requires a Slurm job, --archive roster, --input-audio clips, "
                         "--model cached CTC snapshot and --out")
        from duplex_v2.word_clock_probe import run

        run(args.archive, args.input_audio, args.model, args.out, CONFIG["word_clock_probe"])
    elif args.gate == "Curriculum-speech-audit-merge":
        if not all((args.archive, args.input_audio, args.source, args.world_size, args.out)):
            parser.error("Curriculum-speech-audit-merge requires --archive audio plan, --input-audio clips, "
                         "--source shards, --world-size and --out")
        from duplex_v2.gate_b_audit import merge_curriculum_audit

        merge_curriculum_audit(args.archive, args.input_audio, args.source, args.out, args.world_size,
                               CONFIG["gate_b_kokoro"]["asr_revision"])
    elif args.gate in {"Curriculum-audio", "Curriculum-align"}:
        if not all((args.archive, args.out)):
            parser.error(f"{args.gate} requires the merged text corpus --archive and an --out directory")
        from duplex_v2.gate_b_audio import assemble, native_alignment
        corpus = json.loads((args.archive / "summary.json").read_text())
        allowed_truth = {CONFIG["curriculum"]["truth_sha256"], CONFIG["curriculum_delta"]["draft_truth_sha256"]}
        if (corpus["truth_sha256"] not in allowed_truth
                or corpus["episodes"] != CONFIG["curriculum"]["episodes"] or corpus["training_admitted"] is not False
                or not corpus["human_ratings_sha256"]):
            raise ValueError("Curriculum audio requires the reviewed text corpus")
        scenes = args.archive / "scenes.jsonl"
        if args.gate == "Curriculum-audio":
            assemble(scenes, args.out, corpus["scenes_sha256"], args.input_audio, strict_timing=True)
        else:
            if not all((args.input_audio, args.probe)):
                parser.error("Curriculum-align requires assembled --input-audio and the independent word audit --probe")
            native_alignment(scenes, args.input_audio, args.probe, args.out, corpus["scenes_sha256"], strict_timing=True)
    elif args.gate in {"Recovery-label-actions", "Recovery-prefixes"}:
        if not all((args.archive, args.source, args.probe, args.out)):
            parser.error(f"{args.gate} needs TRAIN scenes --archive, rollouts --source, digests --probe and --out")
        from duplex_v2.recovery_prefixes import label_actions, select_prefixes

        pins = json.loads(args.probe.read_bytes())
        inputs = (args.archive, pins["scenes_sha256"], args.source, pins["rollouts_sha256"], args.out)
        if args.gate == "Recovery-label-actions":
            label_actions(*inputs)
        else:
            select_prefixes(*inputs, CONFIG["recovery_prefixes"])
    elif args.gate == "Safety-compare":
        if not all((args.archive, args.source, args.probe, args.out)):
            parser.error("Safety-compare needs pinned prompts --archive, baseline --source, candidate --probe and --out")
        from duplex_v2.retention import compare_duplex_safety

        compare_duplex_safety(args.archive, args.source, args.probe, args.out, CONFIG["duplex_safety"])
    elif args.gate == "Text-replay":
        if not all((args.archive, args.source, args.probe, args.out)):
            parser.error("Text-replay requires cached sources --archive, frozen holdout --source, "
                         "arithmetic diagnostic plan --probe and a fresh --out directory")
        from duplex_v2.retention import run
        run(args.archive, args.source, args.probe, args.out, CONFIG["text_replay"],
            CONFIG["persona_bakeoff"]["inputs_sha"], CONFIG["competence_probe"]["cases_sha256"])
    elif args.gate == "Text-replay-count":
        if not all((args.archive, args.model, args.out)):
            parser.error("Text-replay-count needs --archive admitted replay data, --model local tokenizer and --out")
        from duplex_v2.retention import count_replay_tokens
        curriculum = (args.source, CONFIG["curriculum"]["truth_sha256"]) if args.source else None
        reviewed = (args.reviewed_targets, CONFIG["curriculum_delta"]["draft_truth_sha256"],
                    CONFIG["curriculum"]["episodes"]) if args.reviewed_targets else None
        count_replay_tokens(args.archive, args.model, args.out, replay_settings, foreground_pin,
                            curriculum, args.replay_index, reviewed_targets=reviewed)
    elif args.gate == "Mac-switch":
        if (not (args.ssh_job or args.local_services) or not args.out or args.credentials and args.astra_keychain_service
                or not any((args.credentials, args.astra_keychain_service,
                            args.gemini_keychain_service, args.gemini_api_key_env))):
            parser.error("Mac-switch requires --ssh-job or --local-services, --out and a cloud credential.")
        import asyncio
        from duplex_v2.live import run
        speaker_service = args.speaker_job
        foreground_service = args.foreground_job
        if args.local_services:
            if args.with_microphone or args.input_audio or args.studio_reference:
                speaker_service = speaker_service or 'local'
            if args.model_turns or args.model_register:
                foreground_service = foreground_service or 'local'
        if args.with_microphone and not speaker_service:
            parser.error("Microphone preview requires the audio service job")
        if args.semantic_listener and not args.with_microphone:
            parser.error("Semantic recognition requires --with-microphone")
        if args.studio_reference and (not speaker_service or args.input_audio):
            parser.error("Use --studio-reference with the audio service in place of --input-audio")
        if args.synthetic_reference and not all((speaker_service, args.input_audio, args.synthetic_voice_manifest)):
            parser.error("Use --synthetic-reference with its WAV, approved source manifest and audio service")
        if args.room_ready and (not args.with_microphone or not args.foreground_job
                                or not (args.studio_reference or args.synthetic_reference)):
            parser.error("--room-ready needs the dedicated foreground, microphone and verified voice reference")
        if speaker_service and not (args.input_audio or args.studio_reference or args.voice_bank):
            parser.error("A speech preview requires the approved reference WAV or --voice-bank")
        if not 0 <= args.tool_delay <= 10:
            parser.error("The synthetic register delay must be between 0 and 10 seconds")
        acoustic_endpoint = None
        if args.ami_endpoint_fit:
            from duplex_v2.ami_endpoint import LiveEndpoint

            acoustic_endpoint = LiveEndpoint.load(args.ami_endpoint_fit, args.ami_endpoint_sha256)
        reference = args.input_audio
        reference_identity = CONFIG.get("tts_smoke_reference")
        candidate = None
        voice = None
        expiry = None
        if args.studio_reference:
            from duplex_v2.curriculum_voice import studio_voice
            reference, voice = studio_voice(args.studio_reference)
        elif args.synthetic_reference:
            from duplex_v2.curriculum_voice import synthetic_reference_voice
            voice = synthetic_reference_voice(reference, args.synthetic_reference, args.synthetic_voice_manifest)
        if voice:
            reference_identity = dict(sha256=voice['assistant_voice_reference_sha256'],
                                      transcript=voice['reference_transcript'],
                                      permission_sha256=voice['assistant_voice_permission_sha256'])
            if args.room_ready:
                from duplex_v2.room_services import trial_identity
                candidate = trial_identity(args.room_ready, args.ssh_job, args.foreground_job, args.speaker_job, voice)
                expiry = json.loads(args.room_ready.read_bytes()).get("expires_at_unix")
        track_b_engine = None
        track_b_speaker = None
        if args.track_b_vllm_url and args.track_b_bundle:
            if not (args.track_b_encoder_path and args.track_b_thinker_path and args.track_b_vllm_model):
                parser.error("--track-b-vllm-url requires --track-b-bundle, --track-b-encoder-path, --track-b-thinker-path, and --track-b-vllm-model")
            from duplex_v2.track_b_live import VLLMTrackBAudioNativeEngine

            track_b_engine = VLLMTrackBAudioNativeEngine(
                vllm_url=args.track_b_vllm_url,
                vllm_model=args.track_b_vllm_model,
                encoder_id="whisper-large-v3-turbo",
                encoder_path=args.track_b_encoder_path,
                thinker_path=args.track_b_thinker_path,
                projector_checkpoint=args.track_b_bundle,
                downsample_factor=4,
                device=args.track_b_device,
            )
        elif args.track_b_bundle:
            if not (args.track_b_encoder_path and args.track_b_thinker_path):
                parser.error("--track-b-bundle requires --track-b-encoder-path and --track-b-thinker-path")
            from duplex_v2.track_b_live import TrackBAudioNativeEngine

            track_b_engine = TrackBAudioNativeEngine(
                encoder_id="whisper-large-v3-turbo",
                encoder_path=args.track_b_encoder_path,
                thinker_path=args.track_b_thinker_path,
                stage2_bundle=args.track_b_bundle,
                talker_bridge_checkpoint=args.track_b_talker_bridge,
                downsample_factor=4,
                device=args.track_b_device,
            )
        if args.track_b_residual_tts_model is not None:
            if args.track_b_talker_bridge is None:
                parser.error("--track-b-residual-tts-model requires --track-b-talker-bridge")
            from duplex_v2.track_b_live import Stage3ResidualCodecSpeaker

            track_b_speaker = Stage3ResidualCodecSpeaker(
                tts_model_path=args.track_b_residual_tts_model,
                talker_bridge_checkpoint=args.track_b_talker_bridge,
                track_b_engine=track_b_engine if hasattr(track_b_engine, "extract_aligned_hidden_states") else None,
                reference_wav=reference,
                repetition_penalty=1.10,
                device=args.track_b_device,
            )
        asyncio.run(run(args.ssh_job, 8876 if args.port is None else args.port, args.credentials, args.out,
                        speaker_service,
                        reference, reference_identity, args.with_microphone,
                        CONFIG["live_fixture_records"], args.semantic_listener, lookup_delay=args.tool_delay,
                        foreground_job=foreground_service, acoustic_endpoint=acoustic_endpoint,
                        asr_partials=args.asr_partials, prevoice=args.prevoice,
                        partial_release=args.partial_endpoint, model_register=args.model_register,
                        trial_identity=candidate, astra_keychain_service=args.astra_keychain_service,
                        room_minutes=room_minutes, room_expiry=expiry, tts_cached_voice=args.tts_cached_voice,
                        model_turns=args.model_turns, gemini_keychain_service=args.gemini_keychain_service,
                        gemini_api_key_env=args.gemini_api_key_env, gemini_max_requests=args.gemini_max_requests,
                        local_services=args.local_services, allowed_origins=tuple(args.allowed_origin),
                        daemon=args.daemon,
                        asr_replica_ports=tuple(args.asr_replica_port),
                        webrtc_microphone=args.webrtc_microphone,
                        webrtc_replies=args.webrtc_replies,
                        turn_url=args.turn_url, turn_relay_only=args.turn_relay_only,
                        local_foreground_ready=args.local_foreground_ready,
                        tts_speaker_embedding=args.tts_speaker_embedding,
                        prosody_tags=args.prosody_tags,
                        s1_micro_tools=args.s1_micro_tools,
                        shadow_s2=args.shadow_s2,
                        voice_bank_manifest=args.voice_bank,
                        natural_persona=args.natural_persona,
                        track_b_engine=track_b_engine,
                        track_b_speaker=track_b_speaker,
                        neural_vad=args.neural_vad,
                        speech_eagerness=args.speech_eagerness, silero_vad_onnx=args.silero_vad_onnx,
                        skip_local_s2=args.skip_local_s2,
                        audio_router_head=args.audio_router_head,
                        s2_model_label=args.s2_model_label,
                        s2_served_model=args.s2_served_model,
                        s2_reasoning_effort=args.s2_reasoning_effort,
                        s2_reasoning_budget=args.s2_reasoning_budget))
    elif args.gate == "C-live-heldout":
        if not all((args.qwen_workspace_id, args.out)):
            parser.error("C-live-heldout requires --qwen-workspace-id and --out")
        import asyncio
        from duplex_v2.live_heldout import run

        asyncio.run(run(args.out, args.qwen_workspace_id))
    elif args.gate == "C-qwen-live":
        if not all((args.input_audio, args.out)):
            parser.error("C-qwen-live requires --input-audio and --out")
        import asyncio
        from duplex_v2.qwen_live_probe import run

        asyncio.run(run(args.input_audio, args.out, CONFIG["live_fixture_records"], args.qwen_workspace_id,
                        register_tools=args.qwen_register_tools))
    elif args.gate == "Live-room-score":
        if not all((args.input_audio, args.archive, args.out)):
            parser.error("Live-room-score requires a reference WAV, its annotation archive, and a new report path")
        if __package__:
            from .room_audio import run
        else:
            from room_audio import run
        run(args.input_audio, args.archive, args.out, CONFIG["room_acoustics"], args.room_trace, CONFIG["room_behavior"])
    elif args.gate == "Voice-reference":
        if not all((args.archive, args.input_audio, args.source, args.out)):
            parser.error("Voice-reference requires --archive take index, --input-audio recordings, --source permission and --out")
        from duplex_v2.voice_intake import prepare_reference

        prepare_reference(args.archive, args.input_audio, args.source, args.out)
    elif args.gate in {"Voice-panel-pack", "Voice-panel-score"}:
        if not all((args.archive, args.out)):
            parser.error("The voice panel requires an input --archive and a fresh --out path")
        if __package__:
            from .voice_panel import pack, score
        else:
            from voice_panel import pack, score
        if args.gate == "Voice-panel-pack":
            pack(args.archive, args.out, CONFIG["voice_panel"])
        else:
            if not args.probe:
                parser.error("Voice-panel-score requires its completed ratings CSV as --probe")
            score(args.archive, args.probe, args.out, CONFIG["voice_panel"])
    elif args.cache:
        prepare(args.gate, args.cache, args.allow_download)
    else:
        parser.error("Pinned asset preparation requires --cache")
