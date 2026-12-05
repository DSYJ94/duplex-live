// Match muted Chrome observations to the production room trace on stable epochs and revisions.
import assert from 'node:assert/strict';

export function verifyInterruptedPlayout(interrupt, wire) {
  const {interruptedSpeechId: id, interruptReceiptAt: receipt, interruptFixtureOnsetAt: onset} = interrupt;
  assert(Number.isInteger(id) && Number.isFinite(onset) && Number.isFinite(receipt),
    'Barge-in needs an identified speech owner and observed fixture onset');
  const scheduled = wire.filter(row => row.kind === 'playout_scheduled' && row.speechId === id);
  assert(scheduled.every(row => row.at <= receipt), 'Interrupted speech scheduled PCM after cutoff');
  const outstanding = scheduled.filter(row => row.scheduledAt + row.durationMs > receipt);
  assert(outstanding.some(row => row.scheduledAt <= receipt), 'Barge-in did not interrupt active PCM');
  const stopped = new Map(wire.filter(row => row.kind === 'playout_stopped' && row.speechId === id && row.at <= receipt)
    .map(row => [row.sequence, row.stopAt]));
  const ended = new Map(wire.filter(row => row.kind === 'playout_ended' && row.speechId === id)
    .map(row => [row.sequence, row.endedAt]));
  let finalAt = receipt;
  for (const packet of outstanding) {
    const stopAt = stopped.get(packet.sequence);
    const endAt = ended.get(packet.sequence);
    assert(Number.isFinite(stopAt) || Number.isFinite(endAt), 'Interrupted speech left a scheduled audio source unstopped');
    const resolvedAt = Number.isFinite(stopAt) ? stopAt : endAt;
    if (resolvedAt > packet.scheduledAt) finalAt = Math.max(finalAt, Math.min(resolvedAt, packet.scheduledAt + packet.durationMs));
  }
  const delay = finalAt - onset;
  assert(delay >= 0 && delay < 250, 'Interrupted audio source extended beyond the 250 ms cutoff');
  return delay;
}

export function scoreMutedGate(requirements, steps, wire, audit, candidate) {
  assert(candidate?.foreground_export_sha256 === requirements.foregroundExportSha256 &&
    /^[a-f0-9]{64}$/.test(requirements.foregroundExportSha256), 'Unexpected foreground export');
  assert(candidate.room_readiness_sha256 === requirements.roomReadinessSha256 &&
    /^[a-f0-9]{64}$/.test(requirements.roomReadinessSha256), 'Unexpected room readiness receipt');
  const openings = audit.filter(row => row.kind === 'session_opened' && row.model_turns &&
    row.dedicated_foreground && row.asr_partials &&
    row.candidate_identity?.room_readiness_sha256 === candidate.room_readiness_sha256 &&
    row.candidate_identity?.foreground_export_sha256 === candidate.foreground_export_sha256 &&
    (!requirements.roomOrigin || row.candidate_identity?.local_room_id === candidate.local_room_id &&
      row.candidate_identity?.foreground_restore_sha256 === candidate.foreground_restore_sha256));
  assert.equal(openings.length, 1, 'Use a trace for exactly one matching model-turn session');
  const trace = audit.filter(row => row.session === openings[0].session);
  const byLabel = new Map(steps.map(row => [row.label, row]));
  function match(label, kind) {
    const observation = byLabel.get(label)?.observation;
    assert(observation?.kind === kind, `Expected ${kind} at ${label}`);
    return observation;
  }
  function input(label) {
    const step = byLabel.get(label);
    assert(Number.isInteger(step?.captureEpoch), `Missing capture epoch at ${label}`);
    return step;
  }
  function dispatch(label) {
    const observed = match(label, 'background_started');
    const matches = trace.filter(row => row.kind === 'background_started' &&
      row.revision === observed.revision && row.provider === observed.provider);
    assert(matches.length === 1 && matches[0].source === 'foreground_model', 'Dispatch must be model-driven');
    return observed;
  }
  function delivered(label, expected) {
    const observed = match(label, 'background_result');
    assert(observed.revision === expected.revision && observed.provider === expected.provider &&
      !observed.error && observed.checkedText, 'A different, failed or unchecked result reached the browser');
    return observed;
  }
  assert(Array.isArray(requirements.ordinary) && requirements.ordinary.length > 0, 'Ordinary turn required');
  for (const label of requirements.ordinary) {
    const step = byLabel.get(label);
    assert(step?.observation?.kind === 'playout_scheduled' && step.latencyMs >= 0 && step.latencyMs <= 550,
      'Ordinary playout exceeded 550 ms');
  }
  const hesitation = input(requirements.hesitation);
  assert(hesitation.pauseMs >= 1800 && hesitation.pauseMs <= 2200, 'Expected the timed hesitation fixture');
  assert(trace.some(row => (row.kind === 'foreground_wait' || row.kind === 'foreground_backchannel') &&
    row.server_epoch === hesitation.captureEpoch), 'S1 did not wait during hesitation');
  const continuingSpeech = new Set(wire.filter(row => row.kind === 'speech_started' && row.continuing === true)
    .map(row => row.id));
  assert(wire.some(row => row.kind === 'playout_scheduled' && row.capture_epoch === hesitation.captureEpoch &&
    !continuingSpeech.has(row.speechId) && row.scheduledAt >= hesitation.inputEndAt) &&
    !wire.some(row => row.kind === 'playout_scheduled' && row.capture_epoch === hesitation.captureEpoch &&
    !continuingSpeech.has(row.speechId) && row.scheduledAt < hesitation.inputEndAt),
  'Hesitation was interrupted or never answered');

  const interrupt = input(requirements.barge.input);
  assert(interrupt.cutoffAfterFixtureOnsetMs >= 0 && interrupt.cutoffAfterFixtureOnsetMs < 250,
    'Barge-in did not cut scheduled speech within 250 ms');
  const softwareCutoffMs = verifyInterruptedPlayout(interrupt, wire);
  const pivot = match(requirements.barge.reply, 'foreground_result');
  assert(pivot.checkedText && pivot.captureEpoch === interrupt.captureEpoch, 'Missing correct same-capture barge reply');
  const pivotAudio = match(requirements.barge.playout, 'playout_scheduled');
  assert.equal(pivotAudio.captureEpoch, interrupt.captureEpoch);

  const pending = dispatch(requirements.pending.dispatch);
  const side = input(requirements.pending.input);
  const sideAnswer = match(requirements.pending.reply, 'foreground_result');
  const pendingResult = delivered(requirements.pending.delivered, pending);
  assert(sideAnswer.checkedText && sideAnswer.captureEpoch === side.captureEpoch &&
    sideAnswer.at >= side.inputEndAt && sideAnswer.at < pendingResult.at, 'Side answer did not arrive while pending');
  const firstSide = trace.find(row => ['first_pcm_sent', 'first_opus_sent'].includes(row.kind) &&
    row.server_epoch === side.captureEpoch && row.revision === null);
  const ready = trace.find(row => row.kind === 'background_ready' && row.revision === pending.revision && !row.failed);
  assert(firstSide && ready && firstSide.server_ms < ready.server_ms, 'Side speech must start before the worker finishes');

  const old = dispatch(requirements.redirect.original);
  const replacement = dispatch(requirements.redirect.replacement);
  assert(replacement.revision > old.revision, 'Redirect did not replace the original revision');
  assert(trace.some(row => row.kind === 'background_retired' && row.reason === 'replaced' &&
    row.retired_revision === old.revision && row.revision === replacement.revision), 'Missing redirect retirement');
  assert(!wire.some(row => row.kind === 'background_result' && row.revision === old.revision),
    'The superseded lookup was delivered');
  delivered(requirements.redirect.delivered, replacement);

  const cancelled = dispatch(requirements.cancel.original);
  match(requirements.cancel.retired, 'background_task_retired');
  assert(trace.some(row => row.kind === 'background_retired' && row.reason === 'cancel' &&
    row.source === 'foreground_model' && row.retired_revision === cancelled.revision), 'Cancellation must be model-driven');
  assert(!wire.some(row => row.kind === 'background_result' && row.revision === cancelled.revision),
    'The cancelled lookup was delivered');

  const first = dispatch(requirements.switch.original);
  const selected = match(requirements.switch.selection, 'background_model_selected');
  const firstResult = delivered(requirements.switch.originalResult, first);
  const second = dispatch(requirements.switch.repeated);
  delivered(requirements.switch.repeatedResult, second);
  assert(first.at < selected.at && selected.at < firstResult.at && firstResult.at < second.at &&
    first.provider !== second.provider && selected.provider === second.provider, 'Provider switch did not occur during the first request');
  const providers = new Set([first.provider, second.provider]);
  const cloud = requirements.cloudProvider ?? 'Gemini';
  assert(['Gemini', 'GPT-6 Astra'].includes(cloud) && first.provider === 'Qwen3.6-35B-A3B' &&
    second.provider === cloud, 'Expected the local worker and the cloud worker named in the plan');
  const originalInput = input(requirements.switch.originalInput);
  const repeatedInput = input(requirements.switch.repeatedInput);
  assert(/^[a-f0-9]{64}$/.test(originalInput.inputSha256) && originalInput.inputSha256 === repeatedInput.inputSha256 &&
    originalInput.captureEpoch !== repeatedInput.captureEpoch, 'Provider comparison requires the same spoken question');
  const firstStart = trace.find(row => row.kind === 'background_started' && row.revision === first.revision);
  const firstReady = trace.find(row => row.kind === 'background_ready' && row.revision === first.revision);
  assert(firstReady && trace.some(row => row.kind === 'background_model_selected' && row.provider === second.provider &&
    row.server_ms > firstStart.server_ms && row.server_ms < firstReady.server_ms),
  'Provider switch happened after the first worker finished');

  let active = null;
  const receipts = new Set();
  const spoken = new Map();
  for (const event of wire) {
    if (event.kind === 'background_started') active = event.revision;
    if (event.kind === 'background_task_retired') active = null;
    if (event.kind === 'background_result') {
      assert(event.revision === active && !receipts.has(active), 'Stale or duplicate worker delivery');
      receipts.add(active);
    }
    if (event.kind === 'speech_started') spoken.set(event.id, event.revision);
    if (event.kind === 'playout_scheduled') {
      assert(spoken.has(event.speechId), 'Scheduled PCM has no speech owner');
      const revision = spoken.get(event.speechId);
      assert(revision == null || revision === active && receipts.has(revision), 'Stale worker speech');
    }
  }
  return { session: openings[0].session, providers: [...providers], softwareCutoffMs,
    staleResults: 0, staleScheduledPackets: 0 };
}
