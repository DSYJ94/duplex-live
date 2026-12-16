"""Proposed four-epoch learning-curve schedule and development selection.

No optimizer, model, API, resource changes or execution authorization. Existing
eight-update runtime guards remain unchanged. All objective validators below are
the original complete-corpus validators, applied to complete epoch blocks.
"""
from collections import Counter

from evals.native_saved_stage_recovery import METADATA, canonical
from evals.native_reasoning_continuation_state import STATE_SHA, ADAPTER_SHA
from evals.context_native_complete_batch import validate_exposure
from evals.context_native_stream_training import exposure as native_exposure
from evals.native_control_training import exposure as control_exposure
from evals.native_reasoning_training import exposure as reasoning_exposure

EPOCHS = 4
PARTITIONS = 8
START = 528
RATE = 1e-6
SCHEMA = 'dl-native-reasoning-learning-curve-plan-v1'


def plan(parent):
    if canonical(parent) != METADATA:
        raise ValueError('Exact complete approved saved528 recipe required')
    recipe = parent['recipe']
    audio = recipe['assistant_audio_auxiliary']
    policies = dict(native49=audio['native_stream_auxiliary'],
                    control40=recipe['control40'], reasoning32=recipe['reasoning32'])
    sizes = dict(native49=49, control40=40, reasoning32=32)
    for group, size in sizes.items():
        teachers = policies[group]['teachers']
        if len(teachers) != size or len({r['id'] for r in teachers}) != size:
            raise ValueError('Every unique native/control/reasoning teacher required')
    updates = []
    for stage_step in range(1, EPOCHS * PARTITIONS + 1):
        partition = (stage_step - 1) % PARTITIONS
        selected = {group: [dict(id=r['id'], weight=r['weight_when_selected'],
                                **{k:r[k] for k in ('family', 'kind') if k in r})
                            for r in policy['teachers'][partition::PARTITIONS]]
                    for group, policy in policies.items()}
        updates.append(dict(stage_step=stage_step, epoch=(stage_step - 1) // PARTITIONS + 1,
            partition=partition, global_adam_step=START + stage_step,
            learning_rate=RATE, retained154_components=154, selected=selected))
    for group, policy in policies.items():
        seen = Counter(r['id'] for update in updates for r in update['selected'][group])
        if seen != Counter({r['id']:EPOCHS for r in policy['teachers']}):
            raise ValueError('Each native/control/reasoning teacher must occur in every epoch')
    reasoning = policies['reasoning32']['target_counts']
    new_ids = {r['id'] for r in policies['reasoning32']['teachers']}
    if set(reasoning) != new_ids:
        raise ValueError('All32 pinned reasoning target-count records required')
    per_epoch = dict(supervised_text_clock_targets=sum(c['text'] for c in reasoning.values()),
        assistant_audio_mask_frames=sum(c['audio_mask_frames'] for c in reasoning.values()),
        per_head_audio_code_targets=[sum(c['audio'][i] for c in reasoning.values()) for i in range(8)])
    return dict(schema=SCHEMA, status='PROPOSED_NOT_AUTHORIZED',
        parent_state_sha256=STATE_SHA, parent_adapter_sha256=ADAPTER_SHA,
        original_metadata_sha256=METADATA, maximum_additional_updates=32,
        maximum_additional_epochs=4, initial_global_adam_step=START,
        maximum_final_global_adam_step=560, updates=updates,
        target_count_scope='Reasoning32 only; not all training targets or words',
        reasoning32_per_epoch=per_epoch,
        reasoning32_maximum_targets=dict(
            supervised_text_clock_targets=4 * per_epoch['supervised_text_clock_targets'],
            assistant_audio_mask_frames=4 * per_epoch['assistant_audio_mask_frames'],
            per_head_audio_code_targets=[4 * n for n in per_epoch['per_head_audio_code_targets']]),
        retained154_full_passes_per_component=32,
        native49_control40_reasoning32_exposures_per_teacher=4,
        original_losses_masks_data_folds_and_heldouts_unchanged=True,
        new_data_or_api_payloads=False, optimizer_updates_executed=0,
        behavior_qualified=False, model_adopted=False)


def validate_executed_epochs(rows, parent):
    """A declared early stop never becomes a missing-scene passing subset."""
    declared = plan(parent)
    if (not rows or len(rows) % PARTITIONS or len(rows) > 32
            or any(type(r['stage_step']) is not int for r in rows)
            or [r['stage_step'] for r in rows] != list(range(1, len(rows) + 1))):
        raise ValueError('Only sequential complete epochs up to32 updates are eligible')
    recipe = parent['recipe']
    audio = recipe['assistant_audio_auxiliary']
    for offset in range(0, len(rows), PARTITIONS):
        block = []
        for partition, actual in enumerate(rows[offset:offset + PARTITIONS]):
            expected = declared['updates'][offset + partition]
            if (actual['epoch'] != expected['epoch'] or type(actual['epoch']) is not int
                    or actual['global_adam_step'] != expected['global_adam_step']
                    or type(actual['global_adam_step']) is not int
                    or actual['learning_rate'] != RATE):
                raise ValueError('Changed epoch, global Adam clock or declared rate')
            block.append(dict(actual, step=partition + 1))
        validate_exposure(block, audio['teacher_ids'],
                          audio['source_unique49_acoustic_targets'], audio['complete_batch_membership'])
        native_exposure(block, audio['native_stream_auxiliary'])
        control_exposure(block, recipe['control40'])
        reasoning_exposure(block, recipe['reasoning32'])
    return dict(completed_epochs=len(rows) // PARTITIONS, actual_additional_updates=len(rows),
        actual_global_adam_step=START + len(rows), all_teachers_covered_each_epoch=True,
        numerical_restore_approved=False, behavior_qualified=False, model_adopted=False)


def monitor(actor, epoch, *, checkpoint_state_sha256, baseline_pcm=None):
    """Count an already reviewed complete dev10; this performs no audio judging."""
    cases = actor['cases']
    if (type(epoch) is not int or not 0 <= epoch <= EPOCHS
            or actor['all10_reviewed'] is not True or len(cases) != 10
            or any(type(r['index']) is not int for r in cases)
            or [r['index'] for r in cases] != list(range(10))):
        raise ValueError('Complete unchanged development10 review required')
    if (type(checkpoint_state_sha256) is not str or len(checkpoint_state_sha256) != 64
            or any(c not in '0123456789abcdef' for c in checkpoint_state_sha256)
            or (epoch == 0 and checkpoint_state_sha256 != STATE_SHA)):
        raise ValueError('Exact checkpoint identity, including the pinned saved528 baseline, required')
    pcm = []
    for i, case in enumerate(cases):
        if (case['behavior_and_receipts_reviewed'] is not True
                or case['speech_quality_issue_reviewed'] is not True
                or type(case['speech_agreement_gate_passed']) is not bool
                or case['behavior_verdict'] not in ('pass', 'partial', 'fail')
                or (i < 4 and type(case['ordinary_core_correct']) is not bool)):
            raise ValueError('All behavior and independent speech judgments required')
        if i < 4 and case['behavior_verdict'] == 'pass' and case['ordinary_core_correct'] is not True:
            raise ValueError('An incorrect ordinary answer cannot be a task pass')
        for key in ('run_report_sha256', 'audio_sha256', 'user_pcm_sha256'):
            digest = case[key]
            if type(digest) is not str or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('Exact development report/audio/PCM identities required')
        pcm.append(case['user_pcm_sha256'])
    if baseline_pcm is not None and pcm != baseline_pcm:
        raise ValueError('Development input PCM changed between checkpoints')
    return dict(epoch=epoch, global_adam_step=START + epoch * PARTITIONS, user_pcm_sha256=pcm,
        checkpoint_state_sha256=checkpoint_state_sha256,
        ordinary_passes=sum(c['ordinary_core_correct'] and c['speech_agreement_gate_passed'] for c in cases[:4]),
        task_passes=sum(c['behavior_verdict'] == 'pass' and c['speech_agreement_gate_passed'] for c in cases),
        speech_passes=sum(c['speech_agreement_gate_passed'] for c in cases),
        role='development_selection_only', behavior_qualified=False, model_adopted=False)


def decision(history):
    """Predeclared patience protects monitoring; absolute adoption gates stay separate."""
    if (not history or len(history) > EPOCHS + 1
            or [r['epoch'] for r in history] != list(range(len(history)))):
        raise ValueError('Sequential baseline0 and complete epoch monitor records required')
    baseline = history[0]
    if (baseline['checkpoint_state_sha256'] != STATE_SHA
            or len({r['checkpoint_state_sha256'] for r in history}) != len(history)):
        raise ValueError('Pinned baseline and distinct checkpoint states required')
    best = baseline
    stale = 0
    regression = 0
    def rank(row):
        return tuple(row[k] for k in ('ordinary_passes', 'task_passes', 'speech_passes'))
    reason = None
    for row in history:
        if (row['user_pcm_sha256'] != baseline['user_pcm_sha256']
                or type(row['epoch']) is not int or type(row['global_adam_step']) is not int
                or row['global_adam_step'] != START + row['epoch'] * PARTITIONS
                or any(type(row[k]) is not int or not 0 <= row[k] <= limit for k, limit in
                       (('ordinary_passes', 4), ('task_passes', 10), ('speech_passes', 10)))
                or row['ordinary_passes'] > row['speech_passes']
                or row['task_passes'] > row['speech_passes']):
            raise ValueError('Matched inputs and bounded actual development counts required')
        if reason is not None:
            raise ValueError('Cannot continue beyond a declared early-stop decision')
        if row['epoch'] == 0:
            if rank(row) == (4, 10, 10):
                reason = 'baseline_development_gates_saturated_check_full_qualification'
            continue
        eligible = (row['ordinary_passes'] >= baseline['ordinary_passes']
                    and row['speech_passes'] >= baseline['speech_passes'])
        if eligible and rank(row) > rank(best):
            best, stale = row, 0
        else:
            stale += 1
        regression = regression + 1 if (row['ordinary_passes'] < baseline['ordinary_passes']
                                       or row['speech_passes'] < baseline['speech_passes']) else 0
        if rank(row) == (4, 10, 10):
            reason = 'development_gates_saturated_check_full_qualification'
        elif regression >= 2:
            reason = 'two_consecutive_development_retention_regressions'
        elif stale >= 3:
            reason = 'three_complete_epochs_without_development_improvement'
        elif row['epoch'] == EPOCHS:
            reason = 'maximum_four_additional_epochs'
    return dict(stop=reason is not None, reason=reason,
        best_development_epoch=best['epoch'], best_global_adam_step=best['global_adam_step'],
        development_improved=rank(best) > rank(baseline),
        training_loss_never_used_as_validation=True,
        numerical_restore_approved=False, behavior_qualified=False, model_adopted=False)
