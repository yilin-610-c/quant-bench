"""Minimal Chat Completions transport; no automatic retries or provider SDK."""
import json
import math
import os
import re
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from urllib.parse import urlsplit
from typing import NamedTuple


FIELDS = ('base_url', 'model', 'api_key_env', 'temperature', 'max_tokens',
          'input_price_per_million', 'output_price_per_million')


class ModelError(RuntimeError):
    """Sanitized transport diagnostic, safe to retain in researcher logs."""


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
    def __init__(self, config, *, allow_api=False, transport=urlopen):
        if not allow_api:
            raise ValueError('Real API calls require explicit --allow-api')
        self.config, self.transport = config, transport

    def __call__(self, messages, timeout, max_tokens):
        c = self.config
        key = os.environ[c['api_key_env']]
        body = {k: c[k] for k in ('model', 'temperature')}
        body.update(messages=messages, max_tokens=max_tokens, stream=False)
        if 'thinking' in c:
            body['thinking'] = {'type':c['thinking']}
        request = Request(c['base_url'].rstrip('/')+'/chat/completions',
                          data=json.dumps(body).encode(), headers={
                              'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
        # Never retain credentials or unfiltered provider errors in logs/feedback.
        try:
            with self.transport(request, timeout=timeout) as response:
                data = json.load(response)
            choices = data.get('choices') if isinstance(data, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ModelError('Chat Completions response has no valid choices')
            choice = choices[0]
            message = choice.get('message')
            if not isinstance(message, dict):
                raise ModelError('Chat Completions response has no valid message')
            if 'content' not in message or (message['content'] is not None and not isinstance(message['content'], str)):
                raise ModelError('Chat Completions response has no valid content field')
            usage = data.get('usage')
            return ModelReply(message['content'], usage if isinstance(usage, dict) else None,
                              choice.get('finish_reason'), data.get('model'), data.get('system_fingerprint'))
        except ModelError:
            raise
        except Exception as exc:
            status = f', HTTP {exc.code}' if isinstance(exc, HTTPError) else ''
            raise ModelError(f'Chat Completions request failed ({type(exc).__name__}{status})') from None


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def __call__(self, messages, timeout, max_tokens):
        return ModelReply(next(self.responses), dict(prompt_tokens=10, completion_tokens=10, total_tokens=20))
