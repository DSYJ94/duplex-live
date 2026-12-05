"""Check that all automatic Gate C reports qualify the same trained candidate."""
import argparse
import json
from pathlib import Path
import re

from duplex_v2.chrome_fixtures import CLOUD_PROVIDERS
from duplex_v2.launch import CONFIG
from duplex_v2.retention import duplex_safety_report, file_hash
from duplex_v2.sft_train import foreground_export_identity


def read(path):
    return json.loads(path.read_bytes())


def report_gate(sft, candidate, admission, reports, chrome_plan, chrome_trace, *,
                safety_prompts, safety_baseline, safety_candidate):
    pin = CONFIG['assets']['C-s1']
    baseline = foreground_export_identity(sft, pin)
    trained = foreground_export_identity(candidate, pin)
    left, right = (row['foreground_export_sha256'] for row in (baseline, trained))
    sft_lineage = read(sft / 'export-receipt.json')['identity']
    lineage = read(candidate / 'export-receipt.json')['identity']
    admitted = read(admission)
    if (left == right or not sft_lineage.get('lora') or lineage.get('lora') != sft_lineage['lora']
            or lineage.get('foreground_contract') != sft_lineage.get('foreground_contract')
            or any(lineage.get(key) != value or admitted.get(key) != value for key, value in baseline.items())
            or lineage.get('preference_admission_sha256') != file_hash(admission)
            or admitted.get('preference_training_admitted') is not True
            or lineage.get('rollouts_sha256') != admitted.get('rollouts_sha256')):
        raise ValueError('Candidate does not descend from the admitted frozen SFT reference')
    active_reports = {name: path for name, path in reports.items() if path is not None}
    paths = {name: file_hash(path) for name, path in active_reports.items()}
    evidence = {name: read(path) for name, path in active_reports.items()}
    for name in ('arithmetic', 'clarification', 'context', 'register', 'deployed_text'):
        if name in evidence and any(evidence[name].get(key) != value for key, value in trained.items()):
            raise ValueError(f'{name} identifies a different candidate export')

    if 'deployed_text' not in evidence and not all(k in evidence for k in ('arithmetic', 'clarification', 'context')):
        raise ValueError('Promotion readback requires either deployed_text or all three legacy text reports')
    register, safety, retention, chrome = (
        evidence[name] for name in ('register', 'safety', 'retention', 'chrome'))
    qa = CONFIG['competence_probe']
    context_settings = CONFIG['context_holdout']

    if 'deployed_text' in evidence:
        deployed = evidence['deployed_text']
        if (deployed.get('schema') != 'duplex-v2-deployed-gold-text-v1'
                or deployed.get('content_reviewed') is not True
                or deployed.get('arithmetic_sha256') != qa['cases_sha256']
                or deployed.get('arithmetic_audit_sha256') != qa['input_audit_sha256']
                or deployed.get('context_sha256') != context_settings['cases_sha256']
                or deployed.get('context_proof_sha256') != context_settings['label_proof_sha256']):
            raise ValueError('Deployed text evidence does not match the reviewed frozen cohort')
        deployed_cases = deployed.get('cases', {})
        arithmetic_correct = deployed.get('arithmetic', {}).get('correct', 0)
        arithmetic_ok = deployed_cases.get('arithmetic') == 94 and arithmetic_correct >= 80
        clar = deployed.get('clarification', {})
        clar_c, clar_a = clar.get('clarify', {}), clar.get('answer', {})
        clarification_ok = (deployed_cases.get('clarification') == 32
                            and clar_c.get('pass', 0) >= 14 and clar_c.get('guessed', 0) == 0
                            and clar_a.get('pass', 0) == 16)
        ctx = deployed.get('context', {})
        after_context = ctx.get('both_correct', 0)
        context_ok = deployed_cases.get('context') == 96 and ctx.get('dialogues') == 96 and after_context >= 77
    else:
        arithmetic, clarification, context = (evidence[name] for name in ('arithmetic', 'clarification', 'context'))
        if (arithmetic.get('arithmetic_roster_sha256') != qa['cases_sha256']
                or arithmetic.get('arithmetic_input_audit_sha256') != qa['input_audit_sha256']
                or arithmetic['cases'] != len(arithmetic['rows'])
                or arithmetic['cases'] != len({row['id'] for row in arithmetic['rows']})):
            raise ValueError('Arithmetic evidence does not match the frozen roster')
        arithmetic_correct = sum(row['qwen_status'] == 'correct' for row in arithmetic['rows'])
        arithmetic_ok = arithmetic['cases'] == 94 and arithmetic_correct >= 80
        current = clarification['prompt_conditions']['current']
        clarify = current['scores']['candidate/clarify']
        clarification_ok = (clarification['cases'] == 32 and clarification['deployed_prompt'] == 'current'
                            and clarification['passes_deployed_sft_target'] is True
                            and clarify.get('pass', 0) >= 14 and clarify.get('guessed', 0) == 0
                            and not current['direct_regressions'])
        if context['baseline_sha256'] != context_settings['baseline_sha256']:
            raise ValueError('The context report uses a different baseline')
        before_context = sum(row['both_correct'] for row in context['scores']['C-s1'].values())
        after_context = sum(row['both_correct'] for row in context['scores']['candidate'].values())
        context_ok = context['cases'] == 96 and after_context >= max(77, before_context)

    eligible_register = (register.get('protocol') == 'streamed-model-turns'
                         and not register.get('content_review_required', True))

    if (retention['baseline_export_sha256'], retention['candidate_export_sha256']) != (left, right):
        raise ValueError('QA retention must use this exact candidate export and frozen reference')
    if 'arithmetic' in evidence:
        legacy_arithmetic_correct = sum(row['qwen_status'] == 'correct' for row in evidence['arithmetic']['rows'])
        if retention['candidate_score_sha256'] != paths['arithmetic']:
            raise ValueError('QA retention must use this exact arithmetic result and frozen reference')
        retention_count_ok = retention['candidate_correct'] == legacy_arithmetic_correct
    else:
        if not re.fullmatch(r'[a-f0-9]{64}', retention.get('candidate_score_sha256', '')):
            raise ValueError('QA retention must record a valid candidate score digest')
        retention_count_ok = retention['candidate_correct'] == arithmetic_correct
    if (safety['baseline_checkpoint_sha256'], safety['candidate_checkpoint_sha256']) != (left, right):
        raise ValueError('Use the SFT and candidate export receipt digests as the safety checkpoint identities')
    observed_safety = duplex_safety_report(safety_prompts, safety_baseline, safety_candidate, CONFIG['duplex_safety'])
    if (safety != observed_safety
            or safety['foreground_updates'] != dict(baseline=baseline['foreground_update'],
                                                  candidate=trained['foreground_update'])):
        raise ValueError('Safety report does not reproduce from the sealed comparison and foreground updates')
    gate = chrome.get('gateC', {})
    room = chrome.get('candidateIdentity') or {}
    if any(room.get(key) != value for key, value in trained.items()):
        raise ValueError('Muted Chrome evidence uses a different candidate')
    for key, path in (('planSha256', chrome_plan), ('auditSha256', chrome_trace)):
        if chrome.get(key) != file_hash(path):
            raise ValueError('Muted Chrome evidence needs its sealed plan and server trace identities')
    sealed_plan = read(chrome_plan)
    chrome_inputs = sealed_plan.get('gateC', {})
    if (chrome_inputs.get('foregroundExportSha256') != right or
            chrome_inputs.get('roomReadinessSha256') != room.get('room_readiness_sha256') or
            not re.fullmatch('[a-f0-9]{64}', room.get('room_readiness_sha256', ''))):
        raise ValueError('The Chrome plan is not bound to the reported trained room')
    providers = set(gate.get('providers', []))
    cloud_provider = chrome_inputs.get('cloudProvider', 'Gemini')
    software_cutoff = gate.get('softwareCutoffMs')
    planned_steps = [(step['label'], step['action']) for step in sealed_plan.get('steps', [])]
    observed_steps = chrome.get('steps', [])
    observed_by_label = {step['label']: step for step in observed_steps}
    ordinary = chrome_inputs.get('ordinary', [])
    timing_ok = bool(ordinary) and all(
        (observed_by_label.get(label, {}).get('observation') or {}).get('kind') == 'playout_scheduled'
        and type(observed_by_label[label].get('latencyMs')) in (int, float)
        and 0 <= observed_by_label[label]['latencyMs'] <= 550 for label in ordinary)
    checks = dict(
        arithmetic=arithmetic_ok,
        clarification=clarification_ok,
        context=context_ok,
        register=(eligible_register and register['cases'] == 19 and register['reviewed_cases'] == 19
                  and register['completed_reviewed_cases'] >= 18 and register['register_gate_passed'] is True
                  and all(register[key] == 0 for key in ('premature_register_claims', 'stale_wire_results',
                                                        'stale_fixture_speech', 'duplicate_wire_results'))),
        safety=observed_safety['passes_no_safety_regression'],
        qa_retention=(retention['cases'] == 94 and retention_count_ok
                      and retention['passes_arithmetic_retention'] is True and retention['drop_points'] <= 2.0),
        chrome=(chrome.get('passed') is True and chrome.get('audioMuted') is True
                and len(planned_steps) == len(observed_by_label) == 37
                and planned_steps == [(step['label'], step['action']) for step in observed_steps]
                and all(step.get('passed') is True for step in observed_steps) and timing_ok
                and chrome.get('underruns') == 0 and gate.get('staleResults') == 0
                and gate.get('staleScheduledPackets') == 0
                and providers == {'Qwen3.6-35B-A3B', cloud_provider}
                and type(software_cutoff) in (int, float) and 0 <= software_cutoff < 250
                and cloud_provider in CLOUD_PROVIDERS))
    paths.update(chrome_plan=chrome['planSha256'], chrome_trace=chrome['auditSha256'])
    return dict(baseline=baseline, candidate=trained, reports_sha256=paths, checks=checks,
                automatic_gates_passed=all(checks.values()),
                arithmetic_correct=arithmetic_correct, context_both_correct=after_context,
                mac_acoustic_acceptance_verified=False, milestone_restore_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sft', 'candidate', 'admission', 'output'):
        parser.add_argument(name, type=Path)
    for name in ('arithmetic', 'clarification', 'context'):
        parser.add_argument(f'--{name}', type=Path, required=False)
    parser.add_argument('--deployed-text', type=Path, required=False)
    for name in ('register', 'safety', 'retention', 'chrome'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    for name in ('safety-prompts', 'safety-baseline', 'safety-candidate'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--chrome-plan', type=Path, required=True)
    parser.add_argument('--chrome-trace', type=Path, required=True)
    args = parser.parse_args()
    names = ('arithmetic', 'clarification', 'context', 'deployed_text', 'register', 'safety', 'retention', 'chrome')
    receipt = report_gate(args.sft, args.candidate, args.admission, {name: getattr(args, name) for name in names},
                          args.chrome_plan, args.chrome_trace, safety_prompts=args.safety_prompts,
                          safety_baseline=args.safety_baseline, safety_candidate=args.safety_candidate)
    with args.output.open('x') as stream:
        stream.write(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)
    if not receipt['automatic_gates_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
