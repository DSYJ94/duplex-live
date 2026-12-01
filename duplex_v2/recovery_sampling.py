"""Sample frozen-model continuations from observed TRAIN failure prefixes."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import aiohttp

from duplex_v2.providers import register_decision
from duplex_v2.recovery_continuations import resume


EXPLORATION = dict(temperature=0.7, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0,
                   frequency_penalty=0.0, presence_penalty=0.0, logprobs=True, top_logprobs=0,
                   return_tokens_as_token_ids=True)


class InvalidModelDecision(ValueError):
    """The model produced a completion outside the foreground contract."""


async def sample_suffixes(scenes, prefixes, provider, ledger, *, samples=8, concurrency=8):
    """Record one greedy control plus seeded samples, without grading spoken content."""
    by_id = {scene['id']: scene for scene in scenes}
    if len(by_id) != len(scenes) or any(scene['fold'] != 'train' for scene in scenes):
        raise ValueError('The recovery sampling roster must contain distinct TRAIN scenes')
    identities = [(row['scene_id'], row['prefix_sha256']) for row in prefixes]
    if (samples < 1 or concurrency < 1 or len(set(identities)) != len(identities)
            or any(scene_id not in by_id for scene_id, _ in identities)):
        raise ValueError('Expected distinct sampled prefixes within the TRAIN roster')

    outcomes = Counter()
    limiter = asyncio.Semaphore(concurrency)

    async def sample(session, prefix, index):
        digest = prefix['prefix_sha256']
        temperature = 0.0 if index == 0 else EXPLORATION['temperature']
        generations = []

        async def ask(question, *, history, pending):
            payload, allowed = provider.foreground_register_payload(question, history=history, pending=pending)
            seed_key = f'{digest}:{index}:{len(generations)}'
            seed = int.from_bytes(sha256(seed_key.encode()).digest()[:4], 'big')
            payload.update(temperature=temperature, seed=seed, return_token_ids=True)
            if index:
                payload.update(EXPLORATION)
            async with session.post(provider.endpoint, json=payload, allow_redirects=False) as response:
                response.raise_for_status()
                data = await response.json()
            choice = data['choices'][0]
            prompt_ids, completion_ids = data.get('prompt_token_ids'), choice.get('token_ids')
            if any(not isinstance(tokens, list) or not tokens
                   or any(type(token) is not int or token < 0 for token in tokens)
                   for tokens in (prompt_ids, completion_ids)):
                raise RuntimeError('vLLM did not return exact prompt and completion token IDs')
            generations.append(dict(request=payload, prompt_token_ids=prompt_ids,
                                    choice=choice, usage=data.get('usage')))
            try:
                return register_decision(choice, allowed)
            except (ValueError, TypeError, KeyError) as exc:
                raise InvalidModelDecision from exc

        async with limiter:
            try:
                result = await resume(by_id[prefix['scene_id']], prefix, ask)
            except InvalidModelDecision:
                result = dict(status='invalid_model_decision', structural_passed=False)
        return dict(scene_id=prefix['scene_id'], prefix_sha256=digest, start_step=prefix['step'],
                    original_failure=prefix['failure'], sample=index, temperature=temperature,
                    generations=generations, **result)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
        with ledger.open('x', encoding='utf-8', buffering=1) as output:
            for prefix in prefixes:
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(sample(session, prefix, index)) for index in range(samples + 1)]
                for task in tasks:
                    row = task.result()
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
                    finding = row.get('failure')
                    outcomes[finding['kind'] if finding else row['status']] += 1
    return dict(prefixes=len(prefixes), samples_per_prefix=samples + 1, outcomes=dict(outcomes))


def main():
    from duplex_v2.ami_audio import pinned_rows
    from duplex_v2.launch import CONFIG, ready_server
    from duplex_v2.providers import LocalVLLM
    from duplex_v2.retention import file_hash
    from duplex_v2.sft_train import foreground_export_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('export', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    capture = args.capture.resolve()
    report = json.loads((capture / 'result.json').read_bytes())
    pin = tuple(CONFIG['assets']['C-s1'])
    if (report['frozen_baseline'] is not False or report['foreground_update'] != 359
            or tuple(report['model']) != pin):
        raise ValueError('Expected Gate C post-SFT TRAIN capture at update 359')
    roster = pinned_rows(capture / 'roster.jsonl', report['roster_sha256'])
    prefix_receipt = report['prefixes']
    if prefix_receipt and prefix_receipt['scenes_sha256'] != report['roster_sha256']:
        raise ValueError('Prefix selection must belong to the captured TRAIN roster')
    prefixes = (pinned_rows(capture / 'prefixes/prefixes.jsonl', prefix_receipt['prefixes_sha256'])
                if prefix_receipt else [])
    if prefix_receipt and len(prefixes) != prefix_receipt['prefixes']:
        raise ValueError('Prefix count differs from capture receipt')

    output = args.output.resolve()
    output.mkdir()
    ledger = output / 'continuations.jsonl'
    name, port = 'duplex-recovery-sparse', 18139
    provider = LocalVLLM(name, f'http://127.0.0.1:{port}/v1/chat/completions')
    export = args.export.resolve()
    trained = foreground_export_identity(export, pin, verify_weights=bool(prefixes))
    if any(report[key] != value for key, value in trained.items()):
        raise ValueError('The export does not match the capture')
    if prefixes:
        command = ['vllm', 'serve', str(export), '--host', '127.0.0.1', '--port', str(port),
                   '--served-model-name', name, '--max-model-len', '4096', '--language-model-only',
                   '--enforce-eager', '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder',
                   '--reasoning-parser', 'qwen3', '--logprobs-mode', 'processed_logprobs']
        with ready_server(command, port, output):
            summary = asyncio.run(sample_suffixes(roster, prefixes, provider, ledger))
    else:
        summary = asyncio.run(sample_suffixes(roster, prefixes, provider, ledger))
    summary.update(model=pin, capture_report_sha256=file_hash(capture / 'result.json'),
                   prefixes_sha256=prefix_receipt['prefixes_sha256'] if prefix_receipt else None,
                   continuations_sha256=file_hash(ledger), logprobs_mode='processed_logprobs',
                   content_graded=False, training_admitted=False,
                   **trained)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
