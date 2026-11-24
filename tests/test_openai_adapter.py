"""OpenAI adapter regression and compatibility tests."""
import json
import io
import pytest
from qkbench.agent.model import ChatModel, load_config, ModelError
from pathlib import Path


OPENAI_CONFIG = {
    'base_url': 'https://api.openai.com/v1',
    'model': 'gpt-6-luna',
    'api_key_env': 'OPENAI_API_KEY',
    'provider': 'openai',
    'temperature': None,
    'max_completion_tokens': 16000,
    'reasoning_effort': 'medium',
    'input_price_per_million': 0.10,
    'output_price_per_million': 0.50
}

DEEPSEEK_CONFIG = {
    'base_url': 'https://api.deepseek.com/v1',
    'model': 'deepseek-reasoner',
    'api_key_env': 'DEEPSEEK_API_KEY',
    'temperature': 1.0,
    'max_tokens': 8192,
    'thinking': 'enabled',
    'input_price_per_million': 0.55,
    'output_price_per_million': 2.19
}


def chunk(content=None, reasoning=None, finish=None, usage=None):
    return dict(model='test-model', system_fingerprint='fp-test', usage=usage,
                choices=[dict(delta=dict(content=content, reasoning_content=reasoning), finish_reason=finish)])


def stream(chunks, done=True):
    return io.BytesIO((': keep-alive\n\n'+''.join('data: '+json.dumps(c)+'\n\n' for c in chunks)
                       + ('data: [DONE]\n\n' if done else '')).encode())


def test_openai_config_validation_requires_null_temperature(tmp_path):
    """OpenAI reasoning models must not have temperature set."""
    config_path = tmp_path / 'invalid.json'
    invalid = OPENAI_CONFIG | {'temperature': 1.0}
    config_path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match='do not support temperature'):
        load_config(config_path)


def test_openai_config_validation_requires_max_completion_tokens(tmp_path):
    """OpenAI models need max_completion_tokens, not max_tokens."""
    config_path = tmp_path / 'invalid.json'
    invalid = OPENAI_CONFIG.copy()
    del invalid['max_completion_tokens']
    config_path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match='require max_completion_tokens'):
        load_config(config_path)


def test_openai_config_accepts_valid_reasoning_effort(tmp_path):
    """Valid reasoning_effort values should pass validation."""
    for effort in ('none', 'low', 'medium', 'high', 'xhigh', 'max'):
        config_path = tmp_path / f'{effort}.json'
        config = OPENAI_CONFIG | {'reasoning_effort': effort}
        config_path.write_text(json.dumps(config))
        loaded = load_config(config_path)
        assert loaded['reasoning_effort'] == effort


def test_openai_config_rejects_invalid_reasoning_effort(tmp_path):
    """Invalid reasoning_effort should fail validation."""
    config_path = tmp_path / 'invalid.json'
    invalid = OPENAI_CONFIG | {'reasoning_effort': 'ultra'}
    config_path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match='reasoning_effort must be'):
        load_config(config_path)


def test_openai_request_body_omits_temperature_uses_max_completion_tokens(monkeypatch):
    """OpenAI request must omit temperature, use max_completion_tokens and reasoning_effort."""
    monkeypatch.setenv('OPENAI_API_KEY', 'TEST_KEY')
    bodies = []
    def respond(request, **kwargs):
        bodies.append(json.loads(request.data))
        return stream([chunk(content='test'), chunk(finish='stop', usage={'prompt_tokens':10,'completion_tokens':5})])

    model = ChatModel(OPENAI_CONFIG, allow_api=True, transport=respond)
    model([{'role': 'user', 'content': 'test'}], 500, 8192)

    assert len(bodies) == 1
    body = bodies[0]
    assert 'temperature' not in body, "OpenAI request must not include temperature"
    assert body['max_completion_tokens'] == 16000, "Should use max_completion_tokens from config"
    assert body['reasoning_effort'] == 'medium', "Should include reasoning_effort"
    assert body['model'] == 'gpt-6-luna'
    assert 'max_tokens' not in body
    assert 'thinking' not in body


def test_openai_request_body_omits_reasoning_effort_when_not_configured(monkeypatch):
    """When reasoning_effort is not in config, it should be omitted from request."""
    monkeypatch.setenv('OPENAI_API_KEY', 'TEST_KEY')
    bodies = []
    config = OPENAI_CONFIG.copy()
    del config['reasoning_effort']

    def respond(request, **kwargs):
        bodies.append(json.loads(request.data))
        return stream([chunk(content='test'), chunk(finish='stop', usage={'prompt_tokens':10,'completion_tokens':5})])

    model = ChatModel(config, allow_api=True, transport=respond)
    model([{'role': 'user', 'content': 'test'}], 500, 8192)

    assert 'reasoning_effort' not in bodies[0], "reasoning_effort should be omitted when not configured"


def test_deepseek_request_body_unchanged_includes_temperature_and_thinking(monkeypatch):
    """DeepSeek requests must remain byte-identical: include temperature, max_tokens, thinking."""
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'TEST_KEY')
    bodies = []
    def respond(request, **kwargs):
        bodies.append(json.loads(request.data))
        return stream([chunk(content='test', reasoning='thought'),
                      chunk(finish='stop', usage={'prompt_tokens':10,'completion_tokens':5})])

    model = ChatModel(DEEPSEEK_CONFIG, allow_api=True, transport=respond)
    model([{'role': 'user', 'content': 'test'}], 500, 8192)

    assert len(bodies) == 1
    body = bodies[0]
    assert body['temperature'] == 1.0, "DeepSeek must include temperature"
    assert body['max_tokens'] == 8192, "DeepSeek uses max_tokens"
    assert body['thinking'] == {'type': 'enabled'}, "DeepSeek must include thinking"
    assert body['model'] == 'deepseek-reasoner'
    assert 'max_completion_tokens' not in body
    assert 'reasoning_effort' not in body


def test_openai_response_with_reasoning_tokens_in_usage(monkeypatch):
    """OpenAI usage includes completion_tokens_details.reasoning_tokens."""
    monkeypatch.setenv('OPENAI_API_KEY', 'TEST_KEY')
    usage = {
        'prompt_tokens': 1234,
        'completion_tokens': 5678,
        'total_tokens': 6912,
        'completion_tokens_details': {'reasoning_tokens': 4000}
    }

    def respond(request, **kwargs):
        return stream([chunk(content='answer'), chunk(finish='stop', usage=usage)])

    model = ChatModel(OPENAI_CONFIG, allow_api=True, transport=respond)
    reply = model([{'role': 'user', 'content': 'test'}], 500, 8192)

    assert reply.usage == usage
    assert reply.usage['completion_tokens_details']['reasoning_tokens'] == 4000
    assert reply.content == 'answer'


def test_openai_response_with_no_reasoning_content(monkeypatch):
    """OpenAI doesn't expose reasoning text, reasoning_content should be None."""
    monkeypatch.setenv('OPENAI_API_KEY', 'TEST_KEY')

    def respond(request, **kwargs):
        # OpenAI only sends content deltas, no reasoning_content
        return stream([chunk(content='answer'),
                      chunk(finish='stop', usage={'prompt_tokens':10,'completion_tokens':5})])

    model = ChatModel(OPENAI_CONFIG, allow_api=True, transport=respond)
    reply = model([{'role': 'user', 'content': 'test'}], 500, 8192)

    assert reply.content == 'answer'
    assert model.reasoning_content is None, "OpenAI doesn't expose reasoning text"


def test_openai_response_accepts_usage_only_final_chunk(monkeypatch):
    """OpenAI-style final chunk with empty choices and usage should be accepted."""
    monkeypatch.setenv('OPENAI_API_KEY', 'TEST_KEY')
    usage = {'prompt_tokens': 100, 'completion_tokens': 200,
             'completion_tokens_details': {'reasoning_tokens': 150}}

    def respond(request, **kwargs):
        return stream([
            chunk(content='result'),
            chunk(finish='stop'),
            {'choices': [], 'usage': usage}  # Usage-only chunk
        ])

    model = ChatModel(OPENAI_CONFIG, allow_api=True, transport=respond)
    reply = model([{'role': 'user', 'content': 'test'}], 500, 8192)

    assert reply.content == 'result'
    assert reply.usage == usage
    assert reply.finish_reason == 'stop'


def test_config_accepts_documentation_fields(tmp_path):
    """Config should accept documentation fields like _price_verification_date."""
    config_path = tmp_path / 'documented.json'
    documented = OPENAI_CONFIG | {
        '_price_verification_date': '2026-11-24',
        '_price_source': 'https://example.com',
        '_notes': 'Test notes'
    }
    config_path.write_text(json.dumps(documented))
    loaded = load_config(config_path)
    assert loaded['_price_verification_date'] == '2026-11-24'


def test_deepseek_config_without_provider_field_defaults_correctly(tmp_path, monkeypatch):
    """DeepSeek config without explicit provider field should work (backward compat)."""
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'TEST_KEY')
    config_path = tmp_path / 'legacy.json'
    legacy_config = DEEPSEEK_CONFIG.copy()
    # Old configs don't have 'provider' field
    config_path.write_text(json.dumps(legacy_config))
    loaded = load_config(config_path)

    bodies = []
    def respond(request, **kwargs):
        bodies.append(json.loads(request.data))
        return stream([chunk(content='ok'), chunk(finish='stop', usage={'prompt_tokens':5,'completion_tokens':3})])

    model = ChatModel(loaded, allow_api=True, transport=respond)
    model([{'role': 'user', 'content': 'test'}], 500, 8192)

    # Should use DeepSeek request format
    assert 'temperature' in bodies[0]
    assert 'max_tokens' in bodies[0]


def test_deepseek_request_body_exact_regression():
    """DeepSeek request body must be byte-identical to pre-OpenAI-adapter version.

    This is the critical regression test: existing DeepSeek configs must produce
    exactly the same request body after adding OpenAI support.
    """
    # Exact expected request body from before OpenAI adapter was added
    messages = [{'role': 'user', 'content': 'write kernel'}]
    expected_body_without_thinking = {
        'model': 'deepseek-reasoner',
        'temperature': 1.0,
        'messages': messages,
        'max_tokens': 4096,
        'stream': True,
        'stream_options': {'include_usage': True}
    }
    expected_body_with_thinking = expected_body_without_thinking | {
        'thinking': {'type': 'enabled'}
    }

    # Test config without 'thinking' field
    config_no_thinking = DEEPSEEK_CONFIG.copy()
    del config_no_thinking['thinking']

    import os
    os.environ['DEEPSEEK_API_KEY'] = 'TEST'

    bodies = []
    def capture(request, **kwargs):
        bodies.append(json.loads(request.data))
        return stream([chunk(content='x'), chunk(finish='stop', usage={'prompt_tokens':1,'completion_tokens':1})])

    # First: config without thinking
    model1 = ChatModel(config_no_thinking, allow_api=True, transport=capture)
    model1(messages, 500, 4096)
    assert bodies[0] == expected_body_without_thinking, \
        f"DeepSeek request body changed! Got: {json.dumps(bodies[0], sort_keys=True)}"

    # Second: config with thinking
    bodies.clear()
    model2 = ChatModel(DEEPSEEK_CONFIG, allow_api=True, transport=capture)
    model2(messages, 500, 4096)
    assert bodies[0] == expected_body_with_thinking, \
        f"DeepSeek request body with thinking changed! Got: {json.dumps(bodies[0], sort_keys=True)}"


def test_runner_handles_max_completion_tokens():
    """Agent runner should handle both max_tokens and max_completion_tokens."""
    from qkbench.agent.runner import run
    from qkbench.agent.model import FakeModel
    import tempfile

    # Test OpenAI config (max_completion_tokens)
    openai_config = OPENAI_CONFIG.copy()
    fake_model = FakeModel(['```python\ndef prepare(w,s):pass\ndef run(c,i,o):pass\ndef release(c):pass\n```'])

    with tempfile.TemporaryDirectory() as tmpdir:
        # Should not raise KeyError
        try:
            directory, summary = run(fake_model, lambda d: None, openai_config, output=tmpdir, rounds=1)
            assert 'run_id' in summary  # Basic sanity check
        except KeyError as e:
            pytest.fail(f"Runner raised KeyError with OpenAI config: {e}")

    # Test DeepSeek config (max_tokens) - backward compat
    deepseek_config = DEEPSEEK_CONFIG.copy()
    fake_model2 = FakeModel(['```python\ndef prepare(w,s):pass\ndef run(c,i,o):pass\ndef release(c):pass\n```'])

    with tempfile.TemporaryDirectory() as tmpdir:
        directory, summary = run(fake_model2, lambda d: None, deepseek_config, output=tmpdir, rounds=1)
        assert 'run_id' in summary

