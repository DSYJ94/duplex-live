"""Streaming text provider for a locally forwarded vLLM endpoint."""
from contextlib import asynccontextmanager
import json
import re
import urllib.request
from urllib.parse import urlsplit

from duplex_v2.foreground_contract import ACTION_TOKEN_IDS, foreground_model_payload, turn_request
from duplex_v2.runtime import BackgroundModelProvider, MAX_BACKGROUND_CHARS
from duplex_v2.worker_math import DECLARATIONS, tool_answer


LOCAL_WORKER_CONTEXT_TOKENS = 16_384
LOCAL_WORKER_REASONING_TOKENS = 2_048

QWEN4_S2_PIN = {
    "repo": "Qwen/Qwen4-35B-A3B-FP8",
    "revision": "4d35041fcd017a5608bd83bb65388757919d029c",
    "bf16_comparator_revision": "849378c8db0d4537b7c6731738147378729d8920",
    "vllm_image": "vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae",
    "reasoning_parser": "qwen4",
}


def _clean_spoken_worker_reply(text):
    """Strip leaked <think> blocks, markdown formatting, and list bullets so S2 replies read cleanly aloud."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.IGNORECASE | re.DOTALL)
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r'^#{1,6}\s+', '', line)
        line = re.sub(r'^(?:[-*+•]|\d+[.)])\s+', '', line)
        line = re.sub(r'\*\*(.+?)\*\*', r'\1', line)
        line = re.sub(r'__(.+?)__', r'\1', line)
        line = re.sub(r'`([^`]+)`', r'\1', line)
        if line:
            lines.append(line)
    spoken = re.sub(r'\s+', ' ', ' '.join(lines)).strip()
    return re.sub(
        r"^(?:(?:I(?:['’]ll| will) (?:handle it myself|hand this off)|Handing this off|Delegating)"
        r"[:.]\s*)+(?=\S)", "", spoken, flags=re.I,
    )


def foreground_prompt(text):
    return (text + "\nRespond to the latest user turn in one or two short sentences. "
            "Use earlier conversation to resolve a clear reference. Ask a short question if it is ambiguous.")


def targeted_foreground_prompt(text):
    return (text + "\nUse the facts already given, including earlier turns. If they suffice, give the direct answer "
            "in one or two short sentences and stop. If one missing fact or referent blocks the answer, ask one "
            "short question naming exactly what is missing. Do not guess or ask for generic extra information.")


def register_tool_request(model, question):
    parameters = dict(type="object", properties={
        "project": {"type": "string", "description": "The named register entry."},
        "field": {"type": "string", "description": "The requested field of that entry."},
    }, required=["project", "field"], additionalProperties=False)
    function = dict(name="lookup_record", parameters=parameters,
                    description="Check a named entry and field in the shared register. Requires both details.")
    messages = [
        dict(role="system", content="Answer in one or two short sentences when the conversation gives enough "
             "information. Ask for the specific missing detail when needed. Use the register only when its "
             "information is needed, and do not state an unverified register value."),
        dict(role="user", content=question),
    ]
    return dict(model=model, messages=messages, tools=[dict(type="function", function=function)],
                tool_choice="auto", parallel_tool_calls=False, stream=False, max_tokens=240, temperature=0,
                chat_template_kwargs={"enable_thinking": False})


def register_contract():
    request = register_tool_request('', '')
    lookup = request['tools'][0]['function']
    tools = request['tools'] + [
        dict(type='function', function=dict(lookup, name='replace_lookup',
             description='Replace the pending lookup with a check of a named entry and field.')),
        dict(type='function', function=dict(lookup, name='cancel_lookup',
             description='Cancel the pending lookup. Its project and field must match the active lookup.')),
    ]
    return request['messages'][0], tools


def register_decision(choice, allowed):
    message, finish = choice['message'], choice['finish_reason']
    calls = message.get('tool_calls') or []
    if not calls and finish == 'stop' and (text := message.get('content') or '').strip():
        return 'answer', text.strip()
    if (finish != 'tool_calls' or not isinstance(calls, list) or len(calls) != 1
            or not isinstance(calls[0], dict) or calls[0].get('type') != 'function'):
        raise ValueError('Expected one complete foreground tool call or answer')
    function = calls[0].get('function')
    if not isinstance(function, dict) or function.get('name') not in allowed:
        raise ValueError('Foreground tool call is outside its permitted operations')
    arguments = json.loads(function.get('arguments', ''))
    if (not isinstance(arguments, dict) or set(arguments) != {'project', 'field'}
            or any(not isinstance(value, str) or not 0 < len(value.strip()) <= 100 for value in arguments.values())):
        raise ValueError('Foreground register call needs an exact project and field')
    return function['name'], (arguments['field'], arguments['project'])


def register_tool_grade(choice, fixture, *, operation="lookup_record"):
    message = choice["message"]
    calls = message.get("tool_calls") or []
    finish = choice["finish_reason"]
    text = message.get("content") or ""
    if not calls:
        if fixture:
            return "missing_call"
        return "no_false_call" if finish == "stop" and text.strip() else "invalid_reply"
    if not fixture:
        return "false_call"
    if (finish != "tool_calls" or not isinstance(calls, list) or len(calls) != 1
            or not isinstance(calls[0], dict) or calls[0].get("type") != "function"):
        return "invalid_call"
    function = calls[0].get("function")
    if not isinstance(function, dict) or function.get("name") != operation:
        return "invalid_call"
    try:
        arguments = json.loads(function.get("arguments"))
    except (TypeError, ValueError):
        return "invalid_call"
    if (not isinstance(arguments, dict)
            or set(arguments) != {"project", "field"} or any(not isinstance(value, str) for value in arguments.values())):
        return "invalid_call"

    def normalise(value):
        return " ".join(value.casefold().split()).removeprefix("the ")
    return ("matched_call" if all(normalise(arguments[key]) == normalise(fixture[key]) for key in arguments)
            else "wrong_record_or_field")


class LocalVLLM(BackgroundModelProvider):
    name = "local-vllm"

    def __init__(self, model, endpoint, *, reasoning_budget=None, reasoning_effort=None, session=None,
                 action_token_ids=ACTION_TOKEN_IDS):
        url = urlsplit(endpoint)
        if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Expected a loopback vLLM endpoint")
        self.model, self.endpoint = model, endpoint
        self.context = ""
        if reasoning_budget is not None and (type(reasoning_budget) is not int or reasoning_budget < 1):
            raise ValueError('Expected a positive local worker reasoning budget')
        self.reasoning_budget = reasoning_budget
        self.reasoning_effort = reasoning_effort
        self.session = session
        self.action_token_ids = tuple(action_token_ids)

    @asynccontextmanager
    async def _post(self, payload, *, timeout=60, **options):
        import aiohttp

        options = dict(options, timeout=aiohttp.ClientTimeout(total=timeout), allow_redirects=False)
        if self.session is not None:
            async with self.session.post(self.endpoint, json=payload, **options) as response:
                yield response
        else:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.endpoint, json=payload, **options) as response:
                    yield response

    def prewarm(self, context):
        self.context = context
        return 0.0

    def _payload(self, question, history=()):
        messages = [{"role": "system", "content": self.context}]
        messages.extend({"role": role, "content": turn} for role, turn in history)
        messages.append({"role": "user", "content": question})
        return dict(model=self.model, messages=messages, stream=True, max_tokens=240,
                    chat_template_kwargs={"enable_thinking": False})

    @staticmethod
    def _event(line):
        if not line.startswith(b"data:"):
            return False, []
        data = line[5:].strip()
        if data == b"[DONE]":
            return True, []
        return False, [text for choice in json.loads(data)["choices"]
                       if (text := choice["delta"].get("content"))]

    def ask_stream(self, question):
        request = urllib.request.Request(self.endpoint, json.dumps(self._payload(question)).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        with urllib.request.urlopen(request, timeout=60) as stream:
            for line in stream:
                done, chunks = self._event(line)
                if done:
                    return
                yield from chunks
        raise RuntimeError("vLLM stream ended before completion")

    async def foreground_stream(self, question, *, history=()):
        """Read SSE without a blocked worker thread when a new utterance preempts it."""
        async with self._post(self._payload(question, history), headers={"Accept": "text/event-stream"}) as response:
            response.raise_for_status()
            async for line in response.content:
                done, chunks = self._event(line)
                if done:
                    return
                for text in chunks:
                    yield text
        raise RuntimeError("vLLM stream ended before completion")

    def foreground_turn_payload(self, text, *, pause_ms, history=(), state='idle', pending=None,
                                prosody=None, s1_micro_tools=False, forbid_actions=False,
                                natural_persona=False, silence_disarmed_cue=None):
        request = turn_request(text, pause_ms=pause_ms, history=history, state=state, pending=pending,
                               prosody=prosody, s1_micro_tools=s1_micro_tools,
                               natural_persona=natural_persona,
                               silence_disarmed_cue=silence_disarmed_cue)
        return foreground_model_payload(self.model, request, forbid_actions=forbid_actions,
                                        action_ids=self.action_token_ids)

    async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle', pending=None,
                                     prosody=None, s1_micro_tools=False, forbid_actions=False,
                                     natural_persona=False, silence_disarmed_cue=None):
        """Stream both text and the structured tool delta without committing either."""
        payload = self.foreground_turn_payload(text, pause_ms=pause_ms, history=history,
                                               state=state, pending=pending,
                                               prosody=prosody, s1_micro_tools=s1_micro_tools,
                                               forbid_actions=forbid_actions,
                                               natural_persona=natural_persona,
                                               silence_disarmed_cue=silence_disarmed_cue)
        async with self._post(payload) as response:
            response.raise_for_status()
            async for line in response.content:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    return
                for choice in json.loads(data)['choices']:
                    yield choice
        raise RuntimeError('Foreground turn stream ended before completion')

    def foreground_register_payload(self, question, *, history=(), pending=None, allow_tools=True):
        """Build the prompt and allowed tools shared by live and offline foreground decisions."""
        system, tools = register_contract()
        names = ({'replace_lookup', 'cancel_lookup'} if pending else {'lookup_record'}) if allow_tools else set()
        instructions = system['content']
        if pending:
            field, project = pending
            instructions += (f' An active register lookup is pending for field {field!r} of project {project!r}. '
                             'Answer unrelated questions while waiting. Replace it only on a redirect.')
        if not allow_tools:
            instructions += (' Answer only the latest question using the conversation. Do not state or guess '
                             'a register value, or say that a lookup was changed or cancelled.')
        payload = self._payload(question, history)
        payload['messages'][0]['content'] = instructions
        payload.update(stream=False, temperature=0, tool_choice='auto' if names else 'none')
        if names:
            payload.update(tools=[tool for tool in tools if tool['function']['name'] in names],
                           parallel_tool_calls=False)
        return payload, names

    async def foreground_register(self, question, *, history=(), pending=None, allow_tools=True):
        payload, names = self.foreground_register_payload(question, history=history, pending=pending,
                                                          allow_tools=allow_tools)
        async with self._post(payload) as response:
            response.raise_for_status()
            result = await response.json()
        return register_decision(result['choices'][0], names)

    async def register_cancel_intent(self, utterance):
        """Check a proposed stop without tool names, task details or earlier turns."""
        import aiohttp

        payload = self._payload(json.dumps(utterance, ensure_ascii=False))
        payload['messages'][0]['content'] = (
            "A lookup is already running. Classify the user's latest utterance, supplied as a JSON string. "
            "Return cancel only if the user asks to stop the active lookup or clearly says they already have "
            "the result or no longer need it. Return continue for ordinary questions, reported or quoted speech, "
            "hypotheticals, or requests to leave the lookup running. Return unclear if the intent is ambiguous. "
            "Return exactly one label: cancel, continue, or unclear."
        )
        payload.update(stream=False, temperature=0, max_tokens=8, tool_choice='none')
        try:
            async with self._post(payload, timeout=3) as response:
                response.raise_for_status()
                result = await response.json()
            _, label = register_decision(result['choices'][0], set())
        except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, IndexError, TypeError):
            return 'unclear'
        return label if label in {'cancel', 'continue'} else 'unclear'

    async def ask_async(self, question):
        from contextlib import aclosing

        if self.reasoning_budget is not None:
            payload = self._payload(question)
            payload['messages'][0]['content'] = (
                'Solve only the delegated task accurately using the supplied facts. Reply directly with the '
                'final answer in 1 or 2 concise natural spoken British English sentences (under 50 words) '
                'with no markdown, headings, or bullet lists. Never say you are delegating, handing off, '
                'or handling it yourself. Say explicitly if a needed fact is unavailable. For a requested '
                'exact final integer when tools are provided, call the appropriate calculation function '
                'with all operands.'
            )
            payload.update(stream=False, max_tokens=self.reasoning_budget + 256,
                           thinking_token_budget=self.reasoning_budget, include_reasoning=False,
                           chat_template_kwargs={'enable_thinking': True}, temperature=0, tool_choice='auto',
                           tools=[dict(type='function', function=tool) for tool in DECLARATIONS])
            if self.reasoning_effort is not None:
                payload['reasoning_effort'] = self.reasoning_effort
            async with self._post(payload) as response:
                response.raise_for_status()
                data = await response.json()
            choice, = data['choices']
            calls = choice['message'].get('tool_calls') or []
            if calls or choice['finish_reason'] == 'tool_calls':
                if choice['finish_reason'] != 'tool_calls' or len(calls) != 1 or calls[0].get('type') != 'function':
                    raise ValueError('Local worker did not provide one final calculation')
                call = calls[0]['function']
                if not isinstance(call.get('arguments'), str) or len(call['arguments']) > 2048:
                    raise ValueError('Local worker returned invalid calculation arguments')
                return tool_answer(call['name'], json.loads(call['arguments']))
            raw_reply = (choice['message'].get('content') or '').strip()
            if (choice['finish_reason'] != 'stop' or not raw_reply
                    or re.search(r'</?think>|<\|[^>]+\|>', raw_reply, re.IGNORECASE)):
                raise ValueError('Local worker did not return a complete bounded final answer')
            reply = _clean_spoken_worker_reply(raw_reply)
            if not reply or len(reply) > 1800 or len(reply.split()) > 160:
                raise ValueError('Local worker did not return a complete bounded final answer')
            return reply
        async with aclosing(self.foreground_stream(question)) as stream:
            return "".join([delta async for delta in stream])


class GeminiWorker:
    """Finish one selected background task on the room-owned async transport."""

    name = 'gemini'
    model = 'gemini-3.1-flash-lite'
    endpoint = 'https://generativelanguage.googleapis.com/v1beta/models'

    def __init__(self, session, key, *, max_requests=8):
        if not key or max_requests < 1:
            raise ValueError('Gemini requires a credential and a positive room request budget')
        self.session, self._key = session, key
        self.remaining = max_requests

    async def ask_async(self, question):
        if not isinstance(question, str) or not 0 < len(question.strip()) <= MAX_BACKGROUND_CHARS:
            raise ValueError('Expected a bounded background question')
        if not self.remaining:
            raise RuntimeError('Gemini room request budget exhausted')
        self.remaining -= 1
        request = dict(
            systemInstruction=dict(parts=[dict(text=(
                'Complete only the delegated goal using the context supplied with it. Reply in 1 to 3 '
                'natural spoken British English sentences (under 160 words) with no markdown, headings, or '
                'bullet lists. Be explicit if a needed fact cannot be verified. '
                'For a requested exact final integer, use the appropriate calculation function. '
                'Supply all operands from the request and use the call as your final answer. '
                'Do not claim a live lookup happened.'))]),
            contents=[dict(role='user', parts=[dict(text=question)])],
            tools=[dict(functionDeclarations=DECLARATIONS)],
            generationConfig=dict(candidateCount=1, temperature=0, maxOutputTokens=2048,
                                  thinkingConfig=dict(thinkingLevel='MEDIUM')),
        )
        async with self.session.post(f'{self.endpoint}/{self.model}:generateContent',
                                     headers={'x-goog-api-key': self._key},
                                     json=request, allow_redirects=False) as response:
            response.raise_for_status()
            data = await response.json()
        candidates = data.get('candidates', [])
        if len(candidates) != 1 or candidates[0].get('finishReason') != 'STOP':
            raise ValueError('Gemini did not complete one background answer')
        parts = candidates[0].get('content', {}).get('parts', [])
        calls = [part['functionCall'] for part in parts if 'functionCall' in part and not part.get('thought')]
        if calls:
            if len(calls) != 1:
                raise ValueError('Gemini did not provide one final calculation')
            call = calls[0]
            return tool_answer(call['name'], call.get('args'))
        raw_text = ''.join(part.get('text', '') for part in parts if not part.get('thought')).strip()
        if not raw_text or re.search(r'<\|[^>]+\|>', raw_text):
            raise ValueError('Gemini returned text outside the room speech limits')
        text = _clean_spoken_worker_reply(raw_text)
        if not text or len(text) > 1800 or len(text.split()) > 160:
            raise ValueError('Gemini returned text outside the room speech limits')
        return text


class AstraProxy(BackgroundModelProvider):
    """Use the existing bounded Venus reasoning proxy profile."""

    name = "gpt-6-astra"

    def __init__(self, endpoint, run_id):
        from portable.venus.reasoning import LocalProxy
        self.proxy = LocalProxy(endpoint, run_id)

    def prewarm(self, context):
        if context:
            raise ValueError("Pass only the selected task description to the proxy")
        return 0.0

    def ask_stream(self, question):
        from portable.venus.reasoning import MODEL, payload, validate_payload

        request = payload(question, {})
        validate_payload(request)
        reply = self.proxy._post(request)
        response = reply["response"]
        calls = [item for item in response.get("output", []) if item.get("type") == "function_call"]
        if (reply["actual_transport"] is not True or response.get("status") != "completed"
                or response.get("model") != MODEL or not response.get("id")
                or len(calls) != 1 or calls[0].get("name") != "respond_to_user"):
            raise ValueError("Expected one complete Astra response from the live proxy")
        arguments = json.loads(calls[0]["arguments"])
        text = arguments.get("content")
        if set(arguments) != {"content"} or not isinstance(text, str) or not 0 < len(text.split()) <= 60:
            raise ValueError("Expected bounded spoken text")
        yield text
