"""Epoch exposure and selection cannot become training-loss-only qualification."""
from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import patch

from evals import native_reasoning_learning_curve as curve
from evals.harness import test_native_reasoning_continuation_objective as objective


class LearningCurve(unittest.TestCase):
    def setUp(self):
        rows, audio, control, reasoning = objective.ContinuationObjective().fixture()
        self.block = rows
        self.parent = dict(recipe=dict(assistant_audio_auxiliary=audio,
                                       control40=control, reasoning32=reasoning))
        self.pin = patch.object(curve, 'METADATA', curve.canonical(self.parent))
        self.pin.start()
        self.addCleanup(self.pin.stop)

    def rows(self, epochs=4):
        rows = []
        for epoch in range(epochs):
            for partition, original in enumerate(self.block):
                stage_step = epoch * 8 + partition + 1
                rows.append(dict(deepcopy(original), stage_step=stage_step,
                                 epoch=epoch + 1, global_adam_step=528 + stage_step))
        return rows

    def test_all_teachers_four_times_and_old_full_batch_thirty_two_times(self):
        declared = curve.plan(self.parent)
        self.assertEqual(len(declared['updates']), 32)
        self.assertEqual([r['global_adam_step'] for r in declared['updates']], list(range(529, 561)))
        for group, count in (('native49', 49), ('control40', 40), ('reasoning32', 32)):
            seen = Counter(r['id'] for update in declared['updates'] for r in update['selected'][group])
            self.assertEqual(len(seen), count)
            self.assertEqual(set(seen.values()), {4})
        self.assertEqual(declared['retained154_full_passes_per_component'], 32)
        self.assertFalse(declared['model_adopted'])
        self.assertTrue(curve.validate_executed_epochs(self.rows(), self.parent)['all_teachers_covered_each_epoch'])

    def test_complete_epoch_early_stop_records_actual_count_not_planned_maximum(self):
        result = curve.validate_executed_epochs(self.rows(2), self.parent)
        self.assertEqual(result['actual_additional_updates'], 16)
        self.assertEqual(result['actual_global_adam_step'], 544)
        self.assertFalse(result['numerical_restore_approved'])

    def test_incomplete_omitted_or_repeated_epoch_cannot_pass(self):
        for mode in ('partial', 'reasoning', 'retention', 'clock', 'epoch'):
            rows = self.rows()
            if mode == 'partial': rows.pop()
            if mode == 'reasoning': rows[12]['reasoning32_microbatch'].pop()
            if mode == 'retention': rows[20]['complete_balanced_microbatches']['old25'].pop()
            if mode == 'clock': rows[8]['global_adam_step'] = 529
            if mode == 'epoch': rows[8]['epoch'] = 1
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                curve.validate_executed_epochs(rows, self.parent)

    def review(self, ordinary=1, tasks=1, speech=8):
        cases = []
        for i in range(10):
            correct = i < ordinary if i < 4 else None
            passed = i < tasks and (i >= 4 or correct)
            cases.append(dict(index=i, ordinary_core_correct=correct,
                behavior_verdict='pass' if passed else 'fail',
                speech_agreement_gate_passed=i < speech,
                behavior_and_receipts_reviewed=True, speech_quality_issue_reviewed=True,
                run_report_sha256='a'*64, audio_sha256='b'*64, user_pcm_sha256='c'*64))
        return dict(all10_reviewed=True, cases=cases)

    def monitor(self, epoch, ordinary=1, tasks=1, speech=8):
        return curve.monitor(self.review(ordinary, tasks, speech), epoch,
            checkpoint_state_sha256=curve.STATE_SHA if epoch == 0 else str(epoch)*64)

    def test_training_loss_cannot_reset_patience_or_qualify(self):
        history = [self.monitor(i) for i in range(4)]
        for i, row in enumerate(history): row['train_loss'] = 10. / (i + 1)
        self.assertFalse(curve.decision(history[:3])['stop'])
        result = curve.decision(history)
        self.assertTrue(result['stop'])
        self.assertEqual(result['reason'], 'three_complete_epochs_without_development_improvement')
        self.assertFalse(result['development_improved'])
        self.assertFalse(result['model_adopted'])

    def test_better_ordinary_with_worse_speech_is_not_selected(self):
        history = [self.monitor(0), self.monitor(1, ordinary=2, tasks=2, speech=7),
                   self.monitor(2, ordinary=2, tasks=2, speech=7)]
        result = curve.decision(history)
        self.assertTrue(result['stop'])
        self.assertEqual(result['best_development_epoch'], 0)
        self.assertEqual(result['reason'], 'two_consecutive_development_retention_regressions')

    def test_development_improvement_can_continue_to_full_run_without_adopting(self):
        history = [self.monitor(i, ordinary=min(4, i+1), tasks=min(4, i+1), speech=8) for i in range(5)]
        result = curve.decision(history)
        self.assertEqual(result['reason'], 'maximum_four_additional_epochs')
        self.assertEqual(result['best_development_epoch'], 3)
        self.assertFalse(result['numerical_restore_approved'])
        self.assertFalse(result['behavior_qualified'])

    def test_subset_changed_pcm_and_wrong_checkpoint_cannot_be_monitored(self):
        for mode in ('subset', 'pcm', 'state'):
            actor = self.review()
            if mode == 'subset': actor['cases'].pop()
            if mode == 'pcm': actor['cases'][0]['user_pcm_sha256'] = 'd'*64
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                curve.monitor(actor, 0, baseline_pcm=['c'*64]*10,
                    checkpoint_state_sha256='d'*64 if mode == 'state' else curve.STATE_SHA)

    def test_passing_complete_development_stops_extra_updates_without_adopting(self):
        result = curve.decision([self.monitor(0), self.monitor(1, ordinary=4, tasks=10, speech=10)])
        self.assertTrue(result['stop'])
        self.assertEqual(result['best_development_epoch'], 1)
        self.assertEqual(result['reason'], 'development_gates_saturated_check_full_qualification')
        self.assertFalse(result['behavior_qualified'])

    def test_existing_eight_update_execution_limit_remains_eight(self):
        from evals.native_reasoning_continuation_objective import UPDATES
        self.assertEqual(UPDATES, 8)


if __name__ == '__main__':
    unittest.main()
