"""Minimal Chat Completions transport; no automatic retries or provider SDK."""
import json
import math
import os
import re
from urllib.request import Request, urlopen
from urllib.parse import urlsplit


FIELDS = ('base_url', 'model', 'api_key_env', 'temperature', 'max_tokens',
          'input_price_per_million', 'output_price_per_million')


def load_config(path):
    config = json.loads(path.read_text())
    if set(config) != set(FIELDS):
        raise ValueError('Configuration must contain exactly: ' + ', '.join(FIELDS))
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
        request = Request(c['base_url'].rstrip('/')+'/chat/completions',
                          data=json.dumps(body).encode(), headers={
                              'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
        # Never retain credentials or unfiltered provider errors in logs/feedback.
        try:
            with self.transport(request, timeout=timeout) as response:
                data = json.load(response)
            return data['choices'][0]['message']['content'], data.get('usage')
        except Exception as exc:
            raise RuntimeError(f'Chat Completions request failed ({type(exc).__name__})') from None


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def __call__(self, messages, timeout, max_tokens):
        return next(self.responses), dict(prompt_tokens=10, completion_tokens=10, total_tokens=20)
