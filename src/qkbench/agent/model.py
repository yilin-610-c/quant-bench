"""Streaming Chat Completions with bounded, identical-request transport retries."""
from http.client import IncompleteRead
from datetime import datetime, timezone
import json
import math
import os
import re
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from typing import NamedTuple


FIELDS = ('base_url', 'model', 'api_key_env', 'temperature', 'max_tokens',
          'input_price_per_million', 'output_price_per_million')


class ModelError(RuntimeError):
    """Sanitized transport diagnostic, safe to retain in researcher logs."""


class PilotBudgetExceeded(ModelError):
    """No request was sent because the authorized total could be exceeded."""


def usage_cost(usage, config):
    if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0
                                         for k in ('prompt_tokens', 'completion_tokens')):
        return None
    return (usage['prompt_tokens']*config['input_price_per_million']
            + usage['completion_tokens']*config['output_price_per_million'])/1e6


class CostBudget:
    """Reserve a conservative request ceiling, including unknown failed usage."""
    def __init__(self, limit, spent, request_ceiling, checkpoint=lambda: None):
        if any(not math.isfinite(v) or v < 0 for v in (limit, spent, request_ceiling)):
            raise ValueError('Invalid total budget')
        self.limit, self.spent, self.request_ceiling = limit, spent, request_ceiling
        self.checkpoint = checkpoint

    def reserve(self):
        if self.spent+self.request_ceiling > self.limit:
            raise PilotBudgetExceeded('Pilot total budget cannot cover another request; user approval required')
        self.spent += self.request_ceiling
        self.checkpoint()

    def settle(self, cost):
        if cost is not None:
            self.spent += cost-self.request_ceiling
        self.checkpoint()


class ModelReply(NamedTuple):
    content: str | None
    usage: dict | None
    finish_reason: str | None = None
    model: str | None = None
    system_fingerprint: str | None = None


def load_config(path):
    config = json.loads(path.read_text())
    if set(config)-{'thinking'} != set(FIELDS):
        raise ValueError('Configuration requires: ' + ', '.join(FIELDS) + '; optional: thinking')
    if 'thinking' in config and config['thinking'] not in ('enabled','disabled'):
        raise ValueError('thinking must be enabled or disabled')
    url = urlsplit(config['base_url'])
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('base_url must be HTTPS without embedded credentials/query')
    if (not isinstance(config['model'], str) or not config['model']
            or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', config['api_key_env'])
            or type(config['max_tokens']) is not int or config['max_tokens'] <= 0):
        raise ValueError('Invalid model, API key environment name or max_tokens')
    for key in ('temperature', 'input_price_per_million', 'output_price_per_million'):
        if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'{key} must be a finite nonnegative number')
    return config


class ChatModel:
    def __init__(self, config, *, allow_api=False, transport=urlopen,
                 sleep=time.sleep, clock=time.monotonic, budget=None):
        if not allow_api:
            raise ValueError('Real API calls require explicit --allow-api')
        self.config, self.transport = config, transport
        self.sleep, self.clock, self.budget = sleep, clock, budget
        self.attempts, self.reasoning_content, self.attempt_logger = [], None, None

    def _stream(self, response, state, deadline):
        content, reasoning = [], []
        for raw in response:
            if self.clock() >= deadline:
                raise TimeoutError
            try:
                line = raw.decode('utf-8') if isinstance(raw, bytes) else raw
            except UnicodeDecodeError:
                if not raw.endswith(b'\n'):
                    raise IncompleteRead(b'') from None
                raise
            line = line.strip()
            if not line or line.startswith(':'):
                continue  # SSE keep-alives contain no model output.
            if not line.startswith('data:'):
                raise ModelError('Chat Completions stream has no valid SSE data')
            payload = line[5:].strip()
            if payload == '[DONE]':
                if state.get('finish_reason') is None:
                    raise ModelError('Chat Completions stream has no valid finish_reason')
                return
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                if not raw.endswith(b'\n' if isinstance(raw, bytes) else '\n'):
                    raise IncompleteRead(b'') from None
                raise
            choices = data.get('choices') if isinstance(data, dict) else None
            if not isinstance(choices, list):
                raise ModelError('Chat Completions stream has no valid choices')
            if isinstance(data.get('usage'), dict):
                state['usage'] = data['usage']
            for field in ('model', 'system_fingerprint'):
                if data.get(field) is not None:
                    if not isinstance(data[field], str):
                        raise ModelError('Chat Completions stream has no valid metadata')
                    state[field] = data[field]
            if not choices and isinstance(data.get('usage'), dict):
                continue  # Also accept OpenAI-compatible usage-only final chunks.
            if len(choices) != 1 or not isinstance(choices[0], dict):
                raise ModelError('Chat Completions stream has no valid choices')
            choice = choices[0]
            delta = choice.get('delta')
            if not isinstance(delta, dict):
                raise ModelError('Chat Completions stream has no valid delta')
            for field, parts in (('content', content), ('reasoning_content', reasoning)):
                value = delta.get(field)
                if value is not None and not isinstance(value, str):
                    raise ModelError('Chat Completions stream has no valid text delta')
                if value is not None:
                    parts.append(value)
                state[field] = parts
            if choice.get('finish_reason') is not None:
                if not isinstance(choice['finish_reason'], str) or not choice['finish_reason']:
                    raise ModelError('Chat Completions stream has no valid finish_reason')
                state['finish_reason'] = choice['finish_reason']
        if not (state.get('finish_reason') is not None and isinstance(state.get('usage'), dict)):
            raise IncompleteRead(b'')

    def __call__(self, messages, timeout, max_tokens):
        c = self.config
        key = os.environ[c['api_key_env']]
        body = {k: c[k] for k in ('model', 'temperature')}
        body.update(messages=messages, max_tokens=max_tokens, stream=True,
                    stream_options={'include_usage': True})
        if 'thinking' in c:
            body['thinking'] = {'type':c['thinking']}
        request = Request(c['base_url'].rstrip('/')+'/chat/completions',
                          data=json.dumps(body).encode(), headers={
                              'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
        self.attempts, self.reasoning_content = [], None
        deadline = self.clock()+timeout
        for number in range(1, 4):
            if self.budget:
                self.budget.reserve()
            tick, state, error, retryable = self.clock(), {}, None, False
            started_at = datetime.now(timezone.utc).isoformat()
            try:
                with self.transport(request, timeout=max(.001, deadline-self.clock())) as response:
                    self._stream(response, state, deadline)
            except Exception as exc:
                retryable = isinstance(exc, (ConnectionError, IncompleteRead, TimeoutError, URLError)) and not isinstance(exc, HTTPError)
                # A complete final chunk already includes the reply and usage;
                # losing only [DONE] must not cause another billable generation.
                if not (retryable and state.get('finish_reason') is not None and isinstance(state.get('usage'), dict)):
                    status = f', HTTP {exc.code}' if isinstance(exc, HTTPError) else ''
                    error = str(exc) if isinstance(exc, ModelError) else f'Chat Completions request failed ({type(exc).__name__}{status})'
            delay = (30, 120)[number-1] if error and retryable and number < 3 else 0
            if delay and self.clock()+delay >= deadline:
                delay = 0  # Retry backoff is part of the existing run time limit.
            usage = state.get('usage')
            for field in ('content', 'reasoning_content'):
                state[field] = ''.join(state.get(field, []))
            cost = usage_cost(usage, c)
            attempt = dict(attempt=number, started_at=started_at, status='failed' if error else 'complete', error=error,
                           usage=usage, estimated_cost=cost, elapsed_seconds=self.clock()-tick,
                           retry_delay_seconds=delay, finish_reason=state.get('finish_reason'),
                           model=state.get('model'), system_fingerprint=state.get('system_fingerprint'),
                           content_characters=len(state.get('content', '')),
                           reasoning_characters=len(state.get('reasoning_content', '')))
            self.attempts.append(attempt)
            if self.attempt_logger:
                self.attempt_logger(attempt)
            if self.budget:
                self.budget.settle(cost)
            if not error:
                self.reasoning_content = state.get('reasoning_content', '')
                return ModelReply(state.get('content', ''), usage, state.get('finish_reason'),
                                  state.get('model'), state.get('system_fingerprint'))
            print(f'API attempt {number}/3 failed: {error}; retry in {delay}s' if delay else
                  f'API attempt {number}/3 failed: {error}; no transport retry', flush=True)
            if not delay:
                raise ModelError(error) from None
            self.sleep(delay)


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def __call__(self, messages, timeout, max_tokens):
        return ModelReply(next(self.responses), dict(prompt_tokens=10, completion_tokens=10, total_tokens=20))
