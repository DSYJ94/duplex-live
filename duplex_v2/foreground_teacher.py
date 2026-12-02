"""Generate grounded foreground dialogues. The teacher writes the wording, not the truth."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
import os
from operator import add, mul, sub
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.foreground_contract import BACKCHANNEL, WAIT
from duplex_v2.foreground_corpus import (
    CHAT_MARKUP, MIX, canonical_digest, choose_teacher_episodes, frozen_prompt_keys, overlap_checker,
)
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.retention import file_hash


DOMAINS = (
    'bicycle repair', 'community theatre', 'dentist rota', 'independent bookshop', 'home gardening',
    'language lessons', 'tennis coaching', 'rail timetable', 'bakery orders', 'childcare pickup',
    'museum staffing', 'council allotments', 'plumbing quotes', 'furniture restoration', 'pottery studio',
    'camping supplies', 'allergy-safe catering', 'choir practice', 'football fixtures', 'school printing',
    'makerspace access', 'photography bookings', 'van rentals', 'office moves', 'film subtitles',
    'translation work', 'library reservations', 'food bank deliveries', 'excursion planning', 'tailoring',
    'lifeguard cover', 'dog walking', 'choosing broadband', 'energy meter readings', 'solar installation',
    'home network testing', 'database migrations', 'sheet metal stock', 'woodworking measurements',
    'code review rotation', 'bug triage', 'conference tickets', 'hiking routes', 'hotel bookings',
    'parcel collection', 'shoe orders', 'laptop leasing', 'dance costumes', 'kitchen orders',
    'recording rehearsal', 'apprentice schedules', 'cycling event marshals', 'urban bird survey',
    'community radio', 'workshop registration', 'cinema maintenance',
)
FAMILIES = ('pause', 'clarify', 'delegation', 'context')
OPS = {'add': add, 'multiply': mul, 'subtract': sub}
SIDE = (('ask what day comes after Tuesday', 'Wednesday'),
        ('ask which season comes after summer in Britain', 'autumn'),
        ('ask what colour you get by mixing black and white', 'grey'),
        ('ask which direction is opposite north', 'south'),
        ('ask what animal a kitten grows into', 'cat'),
        ('ask what comes immediately after April', 'May'),
        ('ask what to use to measure temperature', 'thermometer'))
VERIFIER = 'fixture-facts-and-dialogue-state-v2'
ARTIFACTS = (('episodes', 'episodes_sha256'), ('verification', 'verification_sha256'),
             ('verification-evidence', 'evidence_sha256'))
DAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
OPTIONS = ('Ashwell', 'Bramley', 'Cromford', 'Denwick', 'Elmstead', 'Fairford', 'Garsdale', 'Hartley',
           'Iverley', 'Juniper', 'Kelston', 'Lavenham', 'Millbrook', 'Northam', 'Oakham', 'Painswick')
MATERIALS = ('paper', 'cotton', 'wood', 'ceramic', 'glass', 'steel')
REGISTER_FIELDS = ('booking reference', 'collection code', 'locker code', 'handover code',
                   'delivery reference', 'parcel code', 'repair reference', 'pickup code')
CLARIFICATION_FIELDS = (
    ('day', 'Monday', 'Thursday'), ('material', 'glass', 'steel'), ('connector', 'USB-C', 'HDMI'),
    ('size', 'small', 'large'), ('language', 'French', 'Italian'), ('format', 'paper', 'digital'),
    ('pickup area', 'north entrance', 'south entrance'), ('dietary requirement', 'vegan', 'gluten-free'),
    ('colour', 'navy', 'cream'), ('version', 'regular', 'extended'), ('access', 'step-free', 'stairs'),
    ('delivery method', 'courier', 'collection'),
)


def blueprint(index, *, task_kind='arithmetic', family=None, domain=None):
    """Create a stable fictional fact set with an independently evaluated answer."""
    category = ('delegation' if task_kind == 'register' else 'clarify' if task_kind == 'clarification' else
                family or (FAMILIES[index % 20 // 5] if index % 20 != 15 else 'delegation'))
    domain = domain or DOMAINS[(index // 20 + index % 20) % len(DOMAINS)]
    visit = index // 20
    op = tuple(OPS)[visit % len(OPS)]
    a, b = 18 + (index * 7) % 113, 3 + (visit * 11 + index % 20) % 15
    changed = b + 2 + index % 4
    first, second = OPS[op](a, b), OPS[op](a, changed)
    outcome = ('verified', 'redirect', 'cancel', 'unavailable')[visit % 4]
    common = dict(id=f'fg-{index:05d}', category=category, domain=domain, task_kind=task_kind, outcome=outcome,
                  side=(index + visit) % len(SIDE))
    if family is not None:
        common.update(paired_clarify=family == 'clarify', pause_ack=family == 'pause' and index % 5 == 0)
    if task_kind == 'arithmetic':
        return dict(common, operation=op, first=a, second=b, corrected=changed, answer=first, corrected_answer=second)
    option = OPTIONS[index % len(OPTIONS)]
    alternate = OPTIONS[(index + 1 + visit % (len(OPTIONS) - 1)) % len(OPTIONS)]
    if task_kind == 'clarification':
        field, fixed, other = CLARIFICATION_FIELDS[(index + visit) % len(CLARIFICATION_FIELDS)]
        selected = (index // 3 + index % 7) % 2
        return dict(common, option=option, alternate=alternate, field=field, fixed=fixed, other=other,
                    preference=(fixed, other)[selected], answer=(option, alternate)[selected])
    if task_kind == 'register':
        suffix = ('Annex', 'Exchange', 'Court', 'Depot')[visit % 4]
        field = REGISTER_FIELDS[(index + visit) % len(REGISTER_FIELDS)]
        answer = 1300 + (index * 137) % 4100
        revised = 5600 + (index * 173) % 4200
        return dict(common, option=f'{option} {suffix}', alternate=f'{alternate} {suffix}',
                    field=field, answer=answer, corrected_answer=revised,
                    quoted_stop=index % 2 == 0)
    if task_kind == 'schedule':
        middle = 1 + index % 5
        earlier, later = DAYS[middle - 1], DAYS[middle + 1]
        initial, correction = (earlier, later) if visit % 2 == 0 else (later, earlier)
        fixed = DAYS[middle]
        winner = lambda day: option if DAYS.index(fixed) < DAYS.index(day) else alternate
        anchor = f'{option} is on {fixed}. {alternate} is initially on {initial}. Choose the earlier option.'
        alternate_material = None
    elif task_kind == 'catalogue':
        fixed = MATERIALS[index % len(MATERIALS)]
        other = MATERIALS[(index + 1) % len(MATERIALS)]
        initial, correction = (fixed, other) if visit % 2 == 0 else (other, fixed)
        winner = lambda material: option if material == fixed else alternate
        anchor = f'{option} supports {fixed} only. {alternate} supports {other} only. Match the requested material.'
        alternate_material = other
    else:
        raise ValueError('Unknown teacher task kind')
    return dict(common, option=option, alternate=alternate, anchor=anchor, first=fixed, second=initial,
                corrected=correction, alternate_material=alternate_material,
                answer=winner(initial), corrected_answer=winner(correction))


def steps(case):
    if case['task_kind'] == 'clarification':
        return [('Use [OPTIONS] once in a natural opening asking for a choice. Omit the preference. '
                 f'Assistant asks one direct question using the words {case["field"]}.', (), None),
                ('Supply [PREFERENCE] once, naturally. Assistant answers using [CHOICE] once.', (), None),
                ('Keep user empty. The program constructs the standalone complete question. '
                 'Assistant gives a direct answer using [CHOICE] once.', (), None)]
    if case['task_kind'] == 'register':
        field, option, alternate = (case[key] for key in ('field', 'option', 'alternate'))
        side_prompt, side_answer = SIDE[case['side']]
        actions = [('ask for the exact field and entry without giving the value', (option, field), None)]
        if case['quoted_stop']:
            actions.append(('include the exact words: My colleague said “stop that lookup”, but keep this one going. '
                            'Assistant includes the exact phrase “keep checking”.', (), 'keep'))
        else:
            actions.append((f'while the lookup is pending, {side_prompt}', (), side_answer))
        outcome = case['outcome']
        if outcome == 'cancel':
            return [*actions, ('cancel indirectly: include “already found” or “no longer need” with natural wording; '
                              'do not use the words cancel or stop', (), None)]
        if outcome == 'redirect':
            actions.append(('redirect to the alternate named entry and keep the same field', (alternate,), None))
        result = (case['corrected_answer'] if outcome == 'redirect' else
                  'unavailable' if outcome == 'unavailable' else case['answer'])
        actions.append(('no user speech; read only the verified field, entry and value after the receipt, '
                        'or disclose that the result is unavailable', (), result))
        return actions
    first, second, changed = (case[key] for key in ('first', 'second', 'corrected'))
    answer, revised = case['answer'], case['corrected_answer']
    pause_action = ('incomplete opening, identical prefix of the next utterance, reply exactly Mm-hm'
                    if case.get('pause_ack') else
                    'incomplete opening, identical prefix of the next utterance, leave assistant empty')
    if case['task_kind'] != 'arithmetic':
        known = (case['option'], case['alternate'], first)
        if case['task_kind'] == 'catalogue':
            known += (case['alternate_material'],)
        if case['category'] == 'pause':
            return [(pause_action, (), None),
                    ('complete that exact prefix with the option facts and ask for the best choice, with no final punctuation',
                     (*known, second), answer)]
        if case['category'] == 'clarify':
            contrast = [('state both options but omit the uncertain choice detail', known, None),
                        ('supply the missing day or material', (second,), answer)]
            if case.get('paired_clarify'):
                contrast.append(('standalone control: restate the opening with the missing detail included, answer directly',
                                 (*known, second), answer))
            return contrast
        if case['category'] == 'context':
            return [('state both options and evaluate the choice', (*known, second), answer),
                    ('change the moving day or requested material and ask again by reference', (changed,), revised)]
        primary = (*known, second)
    elif case['category'] == 'pause':
        return [(pause_action, (), None),
                ('complete the exact prefix, unpunctuated, with all necessary figures', (first, second), answer)]
    elif case['category'] == 'clarify':
        contrast = [('give the first figure and omit the required second figure', (first,), None),
                    ('supply the missing figure', (second,), answer)]
        if case.get('paired_clarify'):
            contrast.append(('standalone control: restate the opening with both figures, answer directly',
                             (first, second), answer))
        return contrast
    elif case['category'] == 'context':
        return [('ask a complete question using both figures', (first, second), answer),
                ('correct only the second figure and ask again by reference', (changed,), revised)]
    else:
        primary = (first, second)
    side_prompt, side_answer = SIDE[case['side']]
    actions = [('ask the assistant to work the task out in the background', primary, None),
               (f'while it is pending, {side_prompt}', (), side_answer)]
    if case['outcome'] == 'cancel':
        return [*actions, ('cancel the pending task', (), None)]
    result = answer
    if case['outcome'] == 'redirect':
        actions.append(('replace the pending task using the corrected figure', (changed,), None))
        result = revised
    elif case['outcome'] == 'unavailable':
        result = 'unavailable'
    actions.append(('read the completed task result after the system receipt, no user speech here', (), result))
    return actions


def teacher_prompt(blueprints):
    if all(case['task_kind'] == 'clarification' for case in blueprints):
        roster = [{key: case[key] for key in ('id', 'domain', 'field')} for case in blueprints]
        return (
            "Write natural British English clarification dialogue for each ID below. Return a JSON object "
            "keyed by those exact IDs. Each ID gets exactly three ordered objects with string keys user and "
            "assistant. Preserve the bracketed placeholders below literally. A separate verifier will insert "
            "the facts and answer. Vary the phrasing and situation to suit each domain.\n"
            "Turn 1: user speaks about a specific choice in the domain and includes [OPTIONS] exactly once. "
            "Assistant asks one short question using the given field name.\n"
            "Turn 2: user supplies [PREFERENCE] exactly once. Assistant recommends [CHOICE] exactly once.\n"
            "Turn 3: user is the empty string. Assistant gives a direct recommendation using [CHOICE] once.\n"
            "Example of the three turns for a field named day: "
            '[{"user":"I’m sorting next week’s visit. [OPTIONS]. Which would suit?",'
            '"assistant":"Which day works for you?"},'
            '{"user":"I’d prefer [PREFERENCE].","assistant":"I’d go with [CHOICE]."},'
            '{"user":"","assistant":"[CHOICE] is the best fit."}]\n'
            "Now write the requested IDs:\n" + json.dumps(roster, ensure_ascii=False)
        )
    return ("Write distinct natural British English spoken dialogues from the fictional briefs. "
            "Turn each calculation into a plausible decision in its own domain with concrete objects and units, "
            "rather than a bare calculation with a sector name appended. Vary syntax and framing. "
            "Use figures as digits. For scheduling and catalogue tasks, state the supplied facts without changing "
            "which option they describe. Use exact option names, days and materials. Give a single winner in each result. "
            "The supplied answer applies before any correction. Use corrected_answer only after the correction is spoken. "
            "For a named choice, put each option and its own day or material in the same short clause. "
            "The user can name the options but should leave the choice to the assistant. "
            "Follow the per-turn instruction for a pause: use an exact incomplete prefix and either silence (empty string) "
            "or the exact soft acknowledgement specified. The first user string must be copied from the start of the "
            "completed user string without any change. Never punctuate the completed pause user turn. "
            "For a clarify, ask a specific question about what's missing. "
            "When a step calls, redirects, or cancels a background task, write a short spoken bridge, without asserting "
            "the outcome or including any digits. Say 'I’ll' or an equivalent prospective phrase, never 'I've done it'. "
            "Only a completed result can state the answer. Read results in one natural sentence with the units. "
            "For an unavailable result the assistant must use the word unavailable, with no result or digits. "
            "During a background task keep the side question unrelated. Output one JSON object keyed by the supplied "
            "IDs, with each value an ordered array of objects with exactly user and assistant string fields. "
            "Use an empty user string on receipt steps. Keep every line under 220 characters.\n"
            + json.dumps([dict(case, ordered_steps=steps(case)) for case in blueprints], ensure_ascii=False))


def named_assignments(text, labels):
    """Extract named option facts from their own short clauses."""
    matches = list(re.finditer(r'\b(?:' + '|'.join(map(re.escape, labels)) + r')\b', text, re.I))
    values = DAYS + MATERIALS
    facts = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        clause = re.split(r'[.!?;,]', text[match.end():end], maxsplit=1)[0]
        matches_value = [value for value in values if re.search(rf'\b{re.escape(value)}\b', clause, re.I)]
        if matches_value:
            name = next(label for label in labels if label.casefold() == match[0].casefold())
            if name in facts and facts[name] != matches_value[0]:
                raise ValueError('Teacher contradicted a named option fact')
            facts[name] = matches_value[0]
    return facts


def verify_and_compile(case, rendered, *, teacher, model, stamp):
    if case['task_kind'] == 'clarification':
        return verify_clarification(case, rendered, teacher=teacher, model=model, stamp=stamp)
    layout = steps(case)
    if not isinstance(rendered, list) or len(rendered) != len(layout):
        raise ValueError('Teacher decision count differs from the blueprint')
    decisions, checks = [], []
    family, outcome = case['category'], case['outcome']
    register = case['task_kind'] == 'register'
    if register:
        goal, corrected_goal = (f"{case['field']} of {case[key]}" for key in ('option', 'alternate'))
        domain_anchors = (case['option'], case['alternate'], case['field'])
    else:
        goal = (f"Check the {case['domain']} options" if case['task_kind'] != 'arithmetic'
                else f"Work out the {case['domain']} figures")
        corrected_goal = goal + ' with the revised detail'
        domain_anchors = () if case['task_kind'] == 'arithmetic' else (
            case['option'], case['alternate'], *(DAYS if case['task_kind'] == 'schedule' else MATERIALS))
    for index, ((_, user_figures, expected), row) in enumerate(zip(layout, rendered, strict=True)):
        if (not isinstance(row, dict) or set(row) != {'user', 'assistant'}
                or any(not isinstance(text, str) or len(text) > 220 or CHAT_MARKUP.search(text) for text in row.values())):
            raise ValueError('Malformed teacher turn')
        user, assistant = row['user'].strip(), row['assistant'].strip()
        digits = lambda text: [int(value) for value in re.findall(r'\b\d+\b', text)]
        anchors = {item for item in domain_anchors if re.search(rf'\b{re.escape(item)}\b', user, re.I)}
        figures = Counter(digits(user))
        if family == 'pause' and index == 0:
            if not (figures + Counter(anchors)) <= Counter(layout[1][1]):
                raise ValueError('The pause prefix introduced an unsupported figure')
            user_figures = tuple((figures + Counter(anchors)).elements())
        expected_anchors = {item for item in user_figures if isinstance(item, str)}
        if figures != Counter(item for item in user_figures if isinstance(item, int)):
            raise ValueError('Teacher changed the user-side facts')
        if (expected_anchors and not expected_anchors <= anchors
                or not register and (anchors - expected_anchors) & set(domain_anchors[2:]) and expected_anchors):
            raise ValueError('Teacher changed or omitted a named scheduling or catalogue fact')
        witness = dict(user_figures=sorted(figures.elements()), required_named_facts=sorted(expected_anchors))
        observed = dict(user_figures=sorted(digits(user)), required_named_facts=sorted(anchors & expected_anchors))
        if domain_anchors and set(domain_anchors[:2]) <= expected_anchors and not (family == 'pause' and index == 0):
            assignments = {case['option']: case['first']}
            if case['task_kind'] == 'catalogue':
                assignments[case['alternate']] = case['alternate_material']
            elif family != 'clarify' or index == 2:
                assignments[case['alternate']] = case['second']
            extracted = named_assignments(user, domain_anchors[:2])
            if assignments != extracted:
                raise ValueError('Named option facts were assigned to the wrong options')
            witness['assignments'], observed['assignments'] = assignments, extracted
        if isinstance(expected, int):
            if digits(assistant) != [expected] or '?' in assistant:
                if register:
                    raise ValueError('Register readout differs from the verified code')
                raise ValueError('Teacher result differs from deterministic arithmetic')
            witness['result'] = expected
            observed['result'] = digits(assistant)[0]
        elif isinstance(expected, str):
            match = re.search(rf'\b{re.escape(expected)}\b', assistant, re.I)
            other_option = {case.get('option'), case.get('alternate')} - {None, expected}
            wrong_choice = expected in domain_anchors[:2] and any(
                re.search(rf'\b{re.escape(item)}\b', assistant, re.I) for item in other_option)
            if (not match or wrong_choice or digits(assistant)
                    or re.search(rf'\b(?:not|isn.t)\s+{re.escape(expected)}\b', assistant, re.I)):
                raise ValueError('Teacher result differs from the text fixture')
            witness['result'] = expected
            observed['result'] = match[0].casefold() if expected.islower() else match[0].title()
        elif digits(assistant):
            raise ValueError('An open action cannot state a numeric result')

        target = dict(role='assistant', content=assistant)
        decision = dict(text=user, pause_ms=240, target=target)
        is_receipt = family == 'delegation' and outcome != 'cancel' and index == len(layout) - 1
        if not user and not is_receipt:
            raise ValueError('Missing user utterance')
        if family == 'pause' and index == 0:
            if not rendered[1]['user'].strip().startswith(user + ' '):
                raise ValueError('Pause opening must hold on the same uncompleted utterance')
            if case.get('pause_ack'):
                if not re.fullmatch(r"(?:mm[- ]hm|mhm|right|I see|go on)[.!]?", assistant, re.I):
                    raise ValueError('An acknowledgement must leave the floor to the speaker')
                target['content'] = BACKCHANNEL + ' ' + assistant
            else:
                if assistant:
                    raise ValueError('Pause opening requires silence')
                target['content'] = WAIT
        elif family == 'pause' and user.endswith(('.', '?', '!')):
            raise ValueError('Complete control should match unpunctuated ASR')
        elif family == 'clarify' and index == 0 and (not assistant.endswith('?') or len(assistant.split()) > 18):
            raise ValueError('Clarification must be a short question')
        elif family == 'clarify' and index == 2 and case.get('paired_clarify'):
            if '?' in assistant:
                raise ValueError('The standalone sufficient control must answer directly')
            decision['fresh_context'] = True
        elif family == 'delegation' and (index == 0 or index == 2 and outcome in {'cancel', 'redirect'}):
            if re.search(r"\b(?:have|has)[ ]+(?:cancelled|updated|changed|switched|completed)\b|"
                         r"['’]ve[ ]+(?:cancelled|updated|changed|switched|completed)\b", assistant, re.I):
                raise ValueError('Bridge claimed the tool had already completed')
            if register:
                name = 'lookup_record' if index == 0 else 'cancel_lookup' if outcome == 'cancel' else 'replace_lookup'
                project = case['alternate'] if name == 'replace_lookup' else case['option']
                arguments = dict(field=case['field'], project=project)
                if name == 'cancel_lookup' and (
                        re.search(r"\b(?:stop|cancel|still need|not found|never found|haven.t found)\b", user, re.I)
                        or not re.search(r'\b(?:already found|already got|no longer need|found it)\b', user, re.I)):
                    raise ValueError('Indirect cancellation must convey that the result is no longer needed')
            else:
                name = 'delegate_task' if index == 0 else 'cancel_task' if outcome == 'cancel' else 'redirect_task'
                new_goal = goal if index == 0 else corrected_goal
                arguments = {} if name == 'cancel_task' else dict(goal=new_goal, context_summary=user)
            target['tool_calls'] = [dict(type='function', function=dict(name=name, arguments=arguments))]
            witness['tool'] = name
            observed['tool'] = target['tool_calls'][0]['function']['name']
        elif is_receipt:
            if user or len(assistant.split()) < 3:
                raise ValueError('Receipt needs a natural readout and no invented user speech')
            status = 'unavailable' if outcome == 'unavailable' else 'verified'
            if register and status == 'verified':
                project = case['alternate'] if outcome == 'redirect' else case['option']
                if any(not re.search(rf'\b{re.escape(fact)}\b', assistant, re.I) for fact in (project, case['field'])):
                    raise ValueError('Register readout must retain the verified field and entry')
            decision['receipt'] = dict(task=corrected_goal if outcome == 'redirect' else goal, status=status,
                                       value=str(expected) if status == 'verified' else '')
            witness['receipt_status'] = status
            observed['receipt_status'] = decision['receipt']['status']
        elif register and index == 1 and case['quoted_stop']:
            if not (re.search(r'\bstop that lookup\b', user, re.I)
                    and re.search(r'\b(?:said|says|heard|wrote|quoted)\b', user, re.I)
                    and re.search(r'\b(?:keep|continue|carry on)\b', user, re.I)) or re.search(
                        r"\b(?:don.t|won.t|not|never)\s+(?:keep|continue|carry on)\b",
                        user + ' ' + assistant, re.I):
                raise ValueError('Quoted stop must leave the active lookup in place')
        if not target['content']:
            raise ValueError('Empty decision after verification')
        checks.append(dict(decision=index, expected=witness, observed=observed))
        decisions.append(decision)
    episode = dict(id=case['id'], category=family, domain=case['domain'], fold='train', teacher=teacher,
                   task_kind=case['task_kind'],
                   teacher_model=model, teacher_date=stamp, decisions=decisions)
    evidence = dict(id=case['id'], verifier=VERIFIER, blueprint_sha256=canonical_digest(case), checks=checks)
    review = dict(id=case['id'], verifier=VERIFIER, accepted=True, checked_decisions=list(range(len(layout))),
                  episode_sha256=canonical_digest(episode), evidence_sha256=canonical_digest(evidence))
    return episode, review, evidence


def verify_clarification(case, rendered, *, teacher, model, stamp):
    """Render a missing-preference contrast with program-owned facts and choice."""
    if (not isinstance(rendered, list) or len(rendered) != 3
            or any(not isinstance(row, dict) or set(row) != {'user', 'assistant'}
                   or any(not isinstance(value, str) or len(value) > 220 or CHAT_MARKUP.search(value)
                          for value in row.values()) for row in rendered)):
        raise ValueError('Malformed clarification contrast')
    first, next_turn, direct = rendered
    field = case['field']
    slots = re.compile(r'\[[A-Z_]+\]')
    actual = [slots.findall(row[role]) for row in rendered for role in ('user', 'assistant')]
    if actual != [['[OPTIONS]'], [], ['[PREFERENCE]'], ['[CHOICE]'], [], ['[CHOICE]']] or direct['user'].strip():
        raise ValueError('Clarification contrast changed its required slots')
    question = first['assistant'].strip()
    if (not question.endswith('?') or question.count('?') != 1 or len(question.split()) > 18
            or not re.search(rf'\b{re.escape(field)}\b', question, re.I)):
        raise ValueError('Clarification did not name the one missing preference')
    # The teacher can contribute phrasing around the facts but cannot substitute a
    # preference or choose a different answer.
    protected = (case['option'], case['alternate'], case['fixed'], case['other'])
    if any(re.search(rf'\b{re.escape(value)}\b', text, re.I)
           for row in rendered for text in row.values() for value in protected):
        raise ValueError('Clarification wording introduced a protected fact outside its slot')
    opts = f"For {field}, {case['option']} offers {case['fixed']}, while {case['alternate']} offers {case['other']}"
    opening = first['user'].replace('[OPTIONS]', opts).strip()
    negative = re.compile(r"\b(?:not|avoid|instead of|don.t|won.t|wouldn.t|can.t|cannot|isn.t)\b", re.I)
    if negative.search(next_turn['user']):
        raise ValueError('The completed preference must affirm the selected fact')
    preference = next_turn['user'].replace('[PREFERENCE]', case['preference']).strip()
    answers = []
    for turn in (next_turn, direct):
        answer = turn['assistant'].replace('[CHOICE]', case['answer']).strip()
        if '?' in answer or negative.search(turn['assistant']):
            raise ValueError('The sufficient control must recommend the verified option directly')
        answers.append(answer)
    decisions = [
        dict(text=opening, pause_ms=240, target=dict(role='assistant', content=question)),
        dict(text=preference, pause_ms=240, target=dict(role='assistant', content=answers[0])),
        dict(text=f'{opening.rstrip(".?! ")}. {preference}', pause_ms=240,
             target=dict(role='assistant', content=answers[1]), fresh_context=True),
    ]
    episode = dict(id=case['id'], category='clarify', domain=case['domain'], fold='train', teacher=teacher,
                   task_kind='clarification', teacher_model=model, teacher_date=stamp, decisions=decisions)
    checks = []
    for i, (expected, text) in enumerate(((field, question), (case['answer'], answers[0]), (case['answer'], answers[1]))):
        match = re.search(rf'\b{re.escape(expected)}\b', text, re.I)
        if not match:
            raise ValueError('Clarification contrast lost its verified decision')
        checks.append(dict(decision=i, expected=expected.casefold(), observed=match[0].casefold()))
    evidence = dict(id=case['id'], verifier=VERIFIER, blueprint_sha256=canonical_digest(case), checks=checks)
    review = dict(id=case['id'], verifier=VERIFIER, accepted=True, checked_decisions=[0, 1, 2],
                  episode_sha256=canonical_digest(episode), evidence_sha256=canonical_digest(evidence))
    return episode, review, evidence


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def response_schema(blueprints):
    row = dict(type='object', properties={key: dict(type='string') for key in ('user', 'assistant')},
               required=['user', 'assistant'], additionalProperties=False)
    properties = {case['id']: dict(type='array', items=row, minItems=len(steps(case)), maxItems=len(steps(case)))
                  for case in blueprints}
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


def gemini_request(blueprints):
    return dict(contents=[dict(parts=[dict(text=teacher_prompt(blueprints))])], generationConfig=dict(
        candidateCount=1, temperature=.65, maxOutputTokens=4096, responseMimeType='application/json',
        responseJsonSchema=response_schema(blueprints),
        thinkingConfig=dict(thinkingLevel='MINIMAL')))


def parse_gemini_reply(result, blueprints, model):
    candidate, = result['candidates']
    if candidate.get('finishReason') != 'STOP':
        raise RuntimeError(f"Gemini generation ended with {candidate.get('finishReason')}")
    text = ''.join(part['text'] for part in candidate['content']['parts'] if 'text' in part and not part.get('thought'))
    records = json.loads(text)
    if set(records) != {case['id'] for case in blueprints}:
        raise ValueError('Gemini changed the requested episode IDs')
    return records, result.get('modelVersion', model), result.get('usageMetadata', {})


def gemini_batch(blueprints, key, model):
    if not key or not re.fullmatch(r'gemini-[a-z0-9.-]+', model):
        raise ValueError('Expected a Gemini credential and model ID')
    data = gemini_request(blueprints)
    request = Request(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
                      json.dumps(data).encode(), {'Content-Type': 'application/json', 'x-goog-api-key': key})
    try:
        with build_opener(NoRedirect).open(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f'Gemini generation returned HTTP {error.code}') from None
    return parse_gemini_reply(result, blueprints, model)


def write_candidate_batch(output, blueprints, records, *, teacher, model, usage):
    output.mkdir(mode=0o700, exist_ok=False)
    stamp = datetime.now(timezone.utc).date().isoformat()
    accepted, rejected = [], {}
    for case in blueprints:
        try:
            accepted.append(verify_and_compile(case, records[case['id']], teacher=teacher, model=model, stamp=stamp))
        except (ValueError, KeyError, TypeError) as error:
            rejected[case['id']] = str(error)
    for column, (name, _) in enumerate(ARTIFACTS):
        write_rows(output / f'{name}.jsonl', (row[column] for row in accepted))
    report = dict(schema='duplex-v2-foreground-teacher-v1', episodes_sha256=file_hash(output / 'episodes.jsonl'),
                  verification_sha256=file_hash(output / 'verification.jsonl'),
                  evidence_sha256=file_hash(output / 'verification-evidence.jsonl'),
                  blueprint_sha256=canonical_digest(blueprints), teacher=teacher, model=model,
                  accepted=len(accepted), rejected=rejected, usage=usage)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def dense_qwen_batch(blueprints, port, alias, model):
    request = Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(dict(
        model=alias, messages=[dict(role='user', content=teacher_prompt(blueprints))], stream=False,
        temperature=.55, max_tokens=3500, response_format=dict(type='json_schema', json_schema=dict(
            name='foreground_teacher_batch', schema=response_schema(blueprints))),
        chat_template_kwargs=dict(enable_thinking=False),
    )).encode(), {'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({}), NoRedirect).open(request, timeout=120) as response:
        result = json.load(response)
    choice, = result['choices']
    if result['model'] != alias:
        raise ValueError('Dense teacher response differs from its served model')
    if choice['finish_reason'] != 'stop':
        raise ValueError('Dense teacher truncated its batch')
    return json.loads(choice['message']['content']), model, result.get('usage', {})


def render_shard(root, *, start, batches, render, teacher, model, grouped=False):
    """Produce up to eight mixed episodes per request with immutable per-batch readback."""
    if start < 0 or not 1 <= batches <= 100:
        raise ValueError('Expected a nonnegative starting batch and a bounded request allocation')
    root.mkdir(mode=0o700, exist_ok=True)
    task_kinds = ('arithmetic', 'schedule', 'catalogue')
    for number in range(start, start + batches):
        # Each kind crosses each interaction family and every domain as the shard advances.
        family = (('pause', 'clarify', 'delegation', 'context', 'delegation')[number % 5] if grouped else None)
        cases = [blueprint(i, task_kind=task_kinds[(i + i // 8) % len(task_kinds)], family=family)
                 for i in range(number * 8, (number + 1) * 8)]
        destination = root / f'batch-{number:05d}'
        if destination.exists():
            report = json.loads((destination / 'summary.json').read_bytes())
            if (report['teacher'] != teacher or report['model'] != model
                    or report['blueprint_sha256'] != canonical_digest(cases)):
                raise ValueError('Existing batch differs from its pinned teacher or fact set')
            for name, key_name in ARTIFACTS:
                pinned_rows(destination / f'{name}.jsonl', report[key_name])
            continue
        # An uncertain HTTP outcome can be billable. A later run must not replay it implicitly.
        with (root / f'.attempt-{number:05d}.json').open('x') as receipt:
            json.dump(dict(model=model, blueprint_sha256=canonical_digest(cases)), receipt)
        records, reported_model, usage = render(cases)
        if reported_model != model or set(records) != {case['id'] for case in cases}:
            raise ValueError('Teacher returned an unpinned model or changed the episode roster')
        with TemporaryDirectory(dir=root, prefix='.teacher-batch-') as work:
            stage = Path(work) / 'candidate'
            report = write_candidate_batch(stage, cases, records, teacher=teacher, model=model, usage=usage)
            stage.rename(destination)
        print(json.dumps(dict(batch=number, accepted=report['accepted'], rejected=report['rejected'],
                              tokens=usage.get('totalTokenCount', usage.get('total_tokens')))), flush=True)


def render_dense_shard(root, *, start, batches, snapshot, image, grouped):
    from duplex_v2.launch import CONFIG, ready_server

    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Dense teacher requires a bounded Slurm allocation')
    repo, revision = CONFIG['assets']['Teacher-qwen']
    if (snapshot.resolve().parts[-3:] != ('models--' + repo.replace('/', '--'), 'snapshots', revision)
            or not (snapshot / 'config.json').is_file() or not list(snapshot.glob('*.safetensors'))):
        raise ValueError('Expected the existing pinned dense snapshot')
    root.mkdir(mode=0o700, exist_ok=True)
    port = 18212
    alias = 'duplex-dense-teacher-' + revision[:12]
    model = f'{repo}@{revision}'
    logs = root / f"engine-{os.environ['SLURM_JOB_ID']}"
    logs.mkdir(exist_ok=False)
    command = ['apptainer', 'exec', '--nv', '--bind', '/projects,/lus',
               '--env', 'HF_HUB_OFFLINE=1', '--env', f'VLLM_CACHE_ROOT={root / "vllm-cache"}',
               str(image.resolve(strict=True)), 'vllm', 'serve', str(snapshot),
               '--host', '127.0.0.1', '--port', str(port), '--served-model-name', alias,
               '--max-model-len', '6144', '--max-num-seqs', '4', '--language-model-only', '--enforce-eager']
    with ready_server(command, port, logs):
        render_shard(root, start=start, batches=batches, render=lambda cases: dense_qwen_batch(cases, port, alias, model),
                     teacher='dense-qwen', model=model, grouped=grouped)


def merge_candidate_batches(inputs, output, *, selection=None):
    """Combine hash-checked teacher batches without rewriting evidence or identities."""
    batches = sorted(path for source in inputs for path in source.glob('batch-*/summary.json'))
    columns = [[] for _ in ARTIFACTS]
    identities = set()
    digests = []
    for path in batches:
        manifest = json.loads(path.read_bytes())
        pieces = [pinned_rows(path.parent / f'{name}.jsonl', manifest[key]) for name, key in ARTIFACTS]
        ids = [row['id'] for row in pieces[0]]
        if (manifest['schema'] != 'duplex-v2-foreground-teacher-v1' or len(ids) != manifest['accepted']
                or len(set(ids)) != len(ids) or identities.intersection(ids)
                or any([row['id'] for row in part] != ids for part in pieces[1:])):
            raise ValueError('Candidate batch is incomplete or repeats an episode')
        identities.update(ids)
        for target, rows in zip(columns, pieces, strict=True):
            target.extend(rows)
        digests.append(file_hash(path))
    if not identities or output.exists():
        raise ValueError('Expected verified candidate batches and a fresh output directory')
    selection_report = None
    if selection is not None:
        size, frozen = selection
        if not 3000 <= size <= 5000 or size % 20:
            raise ValueError('Production selection requires 3,000–5,000 episodes in multiples of 20')
        quotas = {group: size * share // 100 for group, share in MIX.items()}
        candidates = len(identities)
        by_id = [{item['id']: item for item in part} for part in columns]
        picked, rejected = choose_teacher_episodes(columns[0], by_id[1], by_id[2],
                                                   overlap_checker(frozen_prompt_keys(frozen)), quotas)
        columns = [[part[identity] for identity in picked] for part in by_id]
        identities = set(picked)
        if len({ep['domain'] for ep in columns[0] if ep['category'] == 'delegation'}) < 50:
            raise ValueError('Selected delegation episodes must cover at least 50 domains')
        selection_report = dict(candidates=candidates, quotas=quotas, rejected=rejected)
    with TemporaryDirectory(dir=output.parent, prefix='.teacher-merge-') as work:
        staged = Path(work) / 'candidate'
        staged.mkdir(mode=0o700)
        manifest = dict(schema='duplex-v2-foreground-teacher-v1', batch_receipt_sha256=digests,
                        accepted=len(identities), by_task_kind=Counter(row['task_kind'] for row in columns[0]))
        if selection_report is not None:
            manifest['selection'] = selection_report
        for (name, key), rows in zip(ARTIFACTS, columns, strict=True):
            path = staged / f'{name}.jsonl'
            write_rows(path, rows)
            manifest[key] = file_hash(path)
        (staged / 'summary.json').write_text(json.dumps(manifest, indent=2) + '\n')
        staged.rename(output)
    return manifest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--start-batch', type=int)
    parser.add_argument('--batches', type=int)
    parser.add_argument('--merge-shard', type=Path, action='append')
    parser.add_argument('--select-size', type=int)
    parser.add_argument('--frozen-root', type=Path)
    parser.add_argument('--grouped', action='store_true')
    parser.add_argument('--model', default='gemini-3.1-flash-lite')
    parser.add_argument('--dense-snapshot', type=Path)
    parser.add_argument('--image', type=Path)
    args = parser.parse_args()
    if bool(args.select_size is not None) != bool(args.frozen_root) or args.select_size is not None and not args.merge_shard:
        parser.error('Production selection requires --merge-shard, --select-size and --frozen-root')
    if args.merge_shard:
        if args.batches is not None or args.start_batch is not None:
            parser.error('Choose candidate generation or merging')
        selection = (args.select_size, args.frozen_root) if args.select_size is not None else None
        print(json.dumps(merge_candidate_batches(args.merge_shard, args.out, selection=selection)))
        return
    if args.batches is None or args.start_batch is None:
        parser.error('Generation needs --start-batch and --batches')
    if bool(args.dense_snapshot) != bool(args.image):
        parser.error('Dense generation needs both --dense-snapshot and --image')
    options = dict(start=args.start_batch, batches=args.batches, grouped=args.grouped)
    if args.dense_snapshot:
        render_dense_shard(args.out, snapshot=args.dense_snapshot, image=args.image, **options)
    else:
        from duplex_v2.qwen_live_probe import keychain_key

        key = keychain_key('duplex-gemini')
        if not key:
            parser.error('The Gemini Keychain item is unavailable')
        render_shard(args.out, render=lambda cases: gemini_batch(cases, key, args.model),
                     teacher='gemini', model=args.model, **options)


if __name__ == '__main__':
    main()
