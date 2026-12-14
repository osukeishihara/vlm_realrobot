"""The simulator's T3 request and strict answer parsing."""
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config/simulator_runtime.json'
INVALID = '__t3_invalid__'


def load_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def infer(png, config, url):
    encoded = base64.b64encode(png).decode('ascii')
    body = dict(config['request'])
    body['messages'] = [{
        'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + encoded}},
            {'type': 'text', 'text': config['prompt']},
        ],
    }]
    request = Request(url.rstrip('/') + '/v1/chat/completions',
                      data=json.dumps(body).encode('utf-8'),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=config['timeout_s']) as reply:
        result = json.load(reply)
    if result.get('usage', {}).get('prompt_tokens_details', {}).get('cached_tokens', 0):
        raise RuntimeError('Unexpected prefix cache reuse')
    raw = result['choices'][0]['message'].get('content')
    answer = raw.strip() if isinstance(raw, str) else ''
    return (answer if answer in ('はい', 'いいえ') else INVALID), result
