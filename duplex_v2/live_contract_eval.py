"""Replay frozen gold-text cases through the deployed model-turn contract."""
import argparse
import asyncio
from collections import Counter
from contextlib import aclosing
from hashlib import sha256
import json
import os
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.competence import diagnostic_text_cases
from duplex_v2.foreground_contract import MAX_HOLD_MS, PROBE_PAUSE_MS, SYSTEM, request_sha256
from duplex_v2.launch import CONFIG, ready_server
from duplex_v2.providers import LocalVLLM
from duplex_v2.retention import file_hash
from duplex_v2.sft_train import foreground_export_identity
from duplex_v2.speech import foreground_events


def frozen_cases(arithmetic, speech_audit, context, proof):
    numeric = CONFIG['competence_probe']
    labels = CONFIG['context_holdout']
    numbers = diagnostic_text_cases(arithmetic, speech_audit, numeric)
    turns = pinned_rows(context, labels['cases_sha256'])
    if (len(numbers) != 94 or len({row['id'] for row in numbers}) != 94
            or len(turns) != 96 or len({row['id'] for row in turns}) != 96
            or file_hash(proof) != labels['label_proof_sha256']):
        raise ValueError('Deployed-prompt replay requires all frozen arithmetic and context cases')
    clarify = CONFIG['clarification_check']
    rows = [dict(id=row['id'], lane='arithmetic', prompts=[row['question']], family=row['family']) for row in numbers]
    rows.extend(dict(id=f'{group}-{route}', lane='clarification', route=route, prompts=[case[route]])
                for group, case in clarify.items() for route in ('answer', 'clarify'))
    rows.extend(dict(id=row['id'], lane='context', prompts=[row['first'], row['followup']]) for row in turns)
    return rows


async def probe(provider, prompt, history, pause):
    """Use the same request options and action parser as the room."""
    options = dict(pause_ms=pause, history=history)
    payload = provider.foreground_turn_payload(prompt, **options)
    mode, fragments = 'answer', []
    try:
        stream = provider.foreground_turn_stream(prompt, **options)
        async with aclosing(foreground_events(stream)) as actions:
            async for kind, item in actions:
                if kind == 'text':
                    fragments.append(item)
                elif kind == 'tool':
                    mode = 'unexpected_tool'
                else:
                    mode = kind
    except ValueError:
        mode = 'invalid_stream'
    text = ''.join(fragments).strip()
    if mode == 'answer' and not text:
        mode = 'empty'
    if mode == 'backchannel' and not 0 < len(text) <= 48:
        mode = 'invalid_stream'
    return dict(mode=mode, text=text, pause_ms=pause, request_sha256=request_sha256(payload))


async def replay(provider, row):
    history, turns = [], []
    for prompt in row['prompts']:
        early = await probe(provider, prompt, history, PROBE_PAUSE_MS)
        probes = [early]
        if early['mode'] in {'wait', 'backchannel', 'invalid_stream', 'empty'}:
            probes.append(await probe(provider, prompt, history, MAX_HOLD_MS))
        completed = probes[-1]
        reply = completed['text'] if completed['mode'] == 'answer' else ''
        turns.append(dict(probes=probes, reply=reply))
        if reply:
            history.extend([dict(role='user', content=prompt), dict(role='assistant', content=reply)])
        elif len(row['prompts']) > 1:
            # A missing first answer has no committed assistant text to attach.
            # Keep the original user request for the continuation.
            history.append(dict(role='user', content=prompt))
    return dict(row, turns=turns)


async def capture(rows, provider, ledger, concurrency=8):
    actions = Counter()
    counts = Counter()
    with ledger.open('x') as stream:
        for start in range(0, len(rows), concurrency):
            async with asyncio.TaskGroup() as tasks:
                batch = [tasks.create_task(replay(provider, row)) for row in rows[start:start + concurrency]]
            for task in batch:
                result = task.result()
                counts[result['lane']] += 1
                for turn in result['turns']:
                    actions[f'{result["lane"]}:{turn["probes"][0]["mode"]}'] += 1
                write = json.dumps(result, ensure_ascii=False, sort_keys=True)
                stream.write(write + '\n')
            stream.flush()
    return dict(cases=counts, initial_actions=actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'arithmetic', 'speech_audit', 'context', 'label_proof', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdigit():
        raise ValueError('Run the frozen deployed prompt replay in an allocated Slurm job')
    identity = foreground_export_identity(args.model, CONFIG['assets']['C-s1'], verify_weights=True)
    rows = frozen_cases(args.arithmetic, args.speech_audit, args.context, args.label_proof)
    args.output.mkdir(mode=0o700)
    name, port = 'duplex-v2-foreground', 18361
    command = ['vllm', 'serve', str(args.model), '--host', '127.0.0.1', '--port', str(port),
               '--served-model-name', name, '--max-model-len', '4096', '--language-model-only', '--enforce-eager',
               '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder', '--reasoning-parser', 'qwen3']
    path = args.output / 'turns.jsonl'
    with ready_server(command, port, args.output):
        provider = LocalVLLM(name, f'http://127.0.0.1:{port}/v1/chat/completions')
        counts = asyncio.run(capture(rows, provider, path))
    result = dict(schema='duplex-v2-deployed-gold-text-v1', job=job, **identity, **counts,
                  turns_sha256=file_hash(path), prompt_sha256=sha256(SYSTEM.encode()).hexdigest(),
                  arithmetic_sha256=CONFIG['competence_probe']['cases_sha256'],
                  arithmetic_audit_sha256=CONFIG['competence_probe']['input_audit_sha256'],
                  context_sha256=CONFIG['context_holdout']['cases_sha256'],
                  context_proof_sha256=CONFIG['context_holdout']['label_proof_sha256'],
                  content_reviewed=False, measured_audio=False, promotion_gate=False)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
