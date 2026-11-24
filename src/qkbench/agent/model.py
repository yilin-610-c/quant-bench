"""Streaming Chat Completions with bounded, identical-request transport retries."""
from http.client import IncompleteRead
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from typing import NamedTuple


FIELDS = ('base_url', 'model', 'api_key_env', 'input_price_per_million', 'output_price_per_million')
REQUIRED_PER_PROVIDER = {'deepseek': ('temperature', 'max_tokens'), 'openai': ('max_completion_tokens',)}
OPTIONAL_FIELDS = ('provider', 'temperature', 'max_tokens', 'max_completion_tokens', 'reasoning_effort')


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
    present = set(config) - {'thinking', '_price_verification_date', '_price_source', '_notes', 'cached_input_price_per_million'}
    if present - set(FIELDS) - set(OPTIONAL_FIELDS):
        raise ValueError('Unknown fields: ' + ', '.join(present - set(FIELDS) - set(OPTIONAL_FIELDS)))
    if not present >= set(FIELDS):
        raise ValueError('Configuration requires: ' + ', '.join(FIELDS))
    if 'thinking' in config and config['thinking'] not in ('enabled','disabled'):
        raise ValueError('thinking must be enabled or disabled')
    if 'provider' in config and config['provider'] not in ('deepseek', 'openai'):
        raise ValueError('provider must be deepseek or openai')
    if 'reasoning_effort' in config and config['reasoning_effort'] not in ('none','low','medium','high','xhigh','max'):
        raise ValueError('reasoning_effort must be none, low, medium, high, xhigh, or max')
    url = urlsplit(config['base_url'])
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('base_url must be HTTPS without embedded credentials/query')
    if (not isinstance(config['model'], str) or not config['model']
            or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', config['api_key_env'])):
        raise ValueError('Invalid model or API key environment name')
    # OpenAI reasoning models: temperature must be null, need max_completion_tokens
    provider = config.get('provider', 'deepseek')
    if provider == 'openai':
        if config.get('temperature') is not None:
            raise ValueError('OpenAI reasoning models do not support temperature (must be null)')
        if 'max_completion_tokens' not in config:
            raise ValueError('OpenAI models require max_completion_tokens')
        if type(config['max_completion_tokens']) is not int or config['max_completion_tokens'] <= 0:
            raise ValueError('max_completion_tokens must be a positive integer')
    else:  # DeepSeek and other providers
        if type(config.get('max_tokens')) is not int or config.get('max_tokens', 0) <= 0:
            raise ValueError('max_tokens must be a positive integer')
        if not isinstance(config.get('temperature'), (int, float)) or not math.isfinite(config['temperature']) or config['temperature'] < 0:
            raise ValueError('temperature must be a finite nonnegative number')
    for key in ('input_price_per_million', 'output_price_per_million'):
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
        self.diagnostic_prefix = None

    def _stream(self, response, state, deadline, diagnostics, capture):
        content, reasoning = [], []
        for raw in response:
            capture(raw)
            diagnostics['line_count'] += 1
            if self.clock() >= deadline:
                raise TimeoutError
            try:
                line = raw.decode('utf-8') if isinstance(raw, bytes) else raw
            except UnicodeDecodeError:
                if not raw.endswith(b'\n'):
                    diagnostics['stream_end'] = 'eof'
                    raise IncompleteRead(b'') from None
                raise
            line = line.strip()
            if not line or line.startswith(':'):
                continue  # SSE keep-alives contain no model output.
            if not line.startswith('data:'):
                raise ModelError('Chat Completions stream has no valid SSE data')
            payload = line[5:].strip()
            diagnostics['sse_data_events'] += 1
            if payload == '[DONE]':
                diagnostics.update(done_received=True, stream_end='done')
                if state.get('finish_reason') is None:
                    raise ModelError('Chat Completions stream has no valid finish_reason')
                return
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                if not raw.endswith(b'\n' if isinstance(raw, bytes) else '\n'):
                    diagnostics['stream_end'] = 'eof'
                    raise IncompleteRead(b'') from None
                raise
            diagnostics['json_chunks'] += 1
            if isinstance(data, dict) and isinstance(data.get('id'), str):
                if data['id'] not in diagnostics['response_ids']:
                    diagnostics['response_ids'].append(data['id'])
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
                    if value:
                        diagnostics[field+'_delta_count'] += 1
                # Only set state[field] if we've seen any deltas for this field
                if parts:
                    state[field] = parts
            if choice.get('finish_reason') is not None:
                if not isinstance(choice['finish_reason'], str) or not choice['finish_reason']:
                    raise ModelError('Chat Completions stream has no valid finish_reason')
                state['finish_reason'] = choice['finish_reason']
        diagnostics['stream_end'] = 'eof'
        if not (state.get('finish_reason') is not None and isinstance(state.get('usage'), dict)):
            raise IncompleteRead(b'')

    def __call__(self, messages, timeout, max_tokens):
        c = self.config
        provider = c.get('provider', 'deepseek')
        key = os.environ[c['api_key_env']]
        body = {'model': c['model'], 'messages': messages, 'stream': True,
                'stream_options': {'include_usage': True}}

        # Provider-specific request body construction
        if provider == 'openai':
            # OpenAI reasoning models (GPT-6 Luna, o1, o3-mini)
            body['max_completion_tokens'] = c.get('max_completion_tokens', max_tokens)
            if 'reasoning_effort' in c:
                body['reasoning_effort'] = c['reasoning_effort']
            # temperature must be omitted (not null) for OpenAI reasoning models
        else:
            # DeepSeek and other providers
            body['temperature'] = c['temperature']
            body['max_tokens'] = max_tokens
            if 'thinking' in c:
                body['thinking'] = {'type': c['thinking']}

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
            diagnostics = dict(response_ids=[], http_status=None, response_headers={},
                               stream_end='not_started', done_received=False, transport_error=None,
                               accepted_after_transport_error=False, line_count=0, received_bytes=0,
                               sse_data_events=0, json_chunks=0, content_delta_count=0,
                               reasoning_content_delta_count=0, raw_sse_path=None, request_body_path=None,
                               credential_redactions=0, exception_partial_bytes=0)
            raw_sink = None
            def redact(data):
                diagnostics['credential_redactions'] += data.count(key.encode())
                return data.replace(key.encode(), b'[REDACTED_API_KEY]')
            def capture(raw):
                data = raw if isinstance(raw, bytes) else raw.encode('utf-8')
                diagnostics['received_bytes'] += len(data)
                if raw_sink is not None:
                    raw_sink.write(redact(data))
                    raw_sink.flush()
            try:
                if self.diagnostic_prefix is not None:
                    prefix = Path(self.diagnostic_prefix)
                    prefix.parent.mkdir(parents=True, exist_ok=True)
                    stem = prefix.with_name(f'{prefix.name}-attempt-{number:02d}')
                    request_path, raw_path = stem.with_suffix('.request.json'), stem.with_suffix('.sse')
                    with request_path.open('xb') as request_log:
                        request_log.write(redact(request.data))  # Never record request headers.
                    raw_sink = raw_path.open('xb')
                    diagnostics.update(request_body_path=str(request_path), raw_sse_path=str(raw_path))
                with self.transport(request, timeout=max(.001, deadline-self.clock())) as response:
                    diagnostics['http_status'] = getattr(response, 'status', None)
                    headers = getattr(response, 'headers', {}) or {}
                    diagnostics['response_headers'] = {name:headers[name].replace(key,'[REDACTED_API_KEY]')
                        for name in ('x-request-id','request-id','x-ds-request-id','x-ds-trace-id','content-type','date')
                        if headers.get(name) is not None}
                    diagnostics['stream_end'] = 'reading'
                    self._stream(response, state, deadline, diagnostics, capture)
            except Exception as exc:
                retryable = isinstance(exc, (ConnectionError, IncompleteRead, TimeoutError, URLError)) and not isinstance(exc, HTTPError)
                if diagnostics['stream_end'] != 'eof':
                    diagnostics['stream_end'] = 'transport_error' if retryable else 'http_error' if isinstance(exc,HTTPError) else 'error'
                diagnostics['exception_type'] = type(exc).__name__
                if isinstance(exc, HTTPError): diagnostics['http_status'] = exc.code
                if retryable: diagnostics['transport_error'] = type(exc).__name__
                if isinstance(exc, IncompleteRead) and exc.partial:
                    diagnostics['exception_partial_bytes'] = len(exc.partial)
                    capture(exc.partial)
                # A complete final chunk already includes the reply and usage;
                # losing only [DONE] must not cause another billable generation.
                if not (retryable and state.get('finish_reason') is not None and isinstance(state.get('usage'), dict)):
                    status = f', HTTP {exc.code}' if isinstance(exc, HTTPError) else ''
                    error = str(exc) if isinstance(exc, ModelError) else f'Chat Completions request failed ({type(exc).__name__}{status})'
                else:
                    diagnostics['accepted_after_transport_error'] = True
            finally:
                if raw_sink is not None:
                    raw_sink.close()
            diagnostics.update(finish_received=state.get('finish_reason') is not None,
                               usage_received=isinstance(state.get('usage'),dict))
            delay = (30, 120)[number-1] if error and retryable and number < 3 else 0
            if delay and self.clock()+delay >= deadline:
                delay = 0  # Retry backoff is part of the existing run time limit.
            usage = state.get('usage')
            for field in ('content', 'reasoning_content'):
                if field in state:  # Only join if the field was present in the stream
                    state[field] = ''.join(state[field])
                else:
                    state[field] = '' if field == 'content' else None
            cost = usage_cost(usage, c)
            attempt = dict(attempt=number, started_at=started_at, status='failed' if error else 'complete', error=error,
                           usage=usage, estimated_cost=cost, elapsed_seconds=self.clock()-tick,
                           retry_delay_seconds=delay, finish_reason=state.get('finish_reason'),
                           model=state.get('model'), system_fingerprint=state.get('system_fingerprint'),
                           stream_diagnostics=diagnostics,
                           content_characters=len(state.get('content') or ''),
                           reasoning_characters=len(state.get('reasoning_content') or ''))
            self.attempts.append(attempt)
            if self.attempt_logger:
                self.attempt_logger(attempt)
            if self.budget:
                self.budget.settle(cost)
            if not error:
                # Only set reasoning_content if the stream actually provided it
                if 'reasoning_content' in state:
                    self.reasoning_content = state['reasoning_content']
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
