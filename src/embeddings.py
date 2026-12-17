"""The sole model-call boundary. Verify the event API contract before use."""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')


@dataclass(frozen=True)
class Config:
    url: str
    key: str
    model: str = ''
    dimensions: int | None = None
    instruction: str = 'Retrieve text based on user query.'
    mode: str = 'field'
    batch_size: int = 8

    @classmethod
    def from_env(cls):
        raw_dims = os.getenv('BHARATGEN_DIMENSIONS', '').strip()
        c = cls(os.getenv('BHARATGEN_EMBEDDINGS_URL', '').strip(),
                os.getenv('BHARATGEN_API_KEY', '').strip(),
                os.getenv('BHARATGEN_MODEL', '').strip(),
                int(raw_dims) if raw_dims else None,
                os.getenv('BHARATGEN_QUERY_INSTRUCTION', 'Retrieve text based on user query.'),
                os.getenv('BHARATGEN_INSTRUCTION_MODE', 'field'),
                int(os.getenv('BHARATGEN_BATCH_SIZE', '8')))
        if not c.url or not c.key:
            raise ValueError('Set BHARATGEN_EMBEDDINGS_URL and BHARATGEN_API_KEY in .env.')
        if not c.url.startswith('https://'):
            raise ValueError('Use the HTTPS event endpoint supplied by organizers.')
        if c.mode not in ('field', 'prefix', 'none') or c.batch_size < 1:
            raise ValueError('Invalid instruction mode or batch size.')
        return c


def normalize(v):
    a = np.asarray(v, dtype=np.float32)
    if a.ndim != 2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError('Embedding response must be a finite two-dimensional matrix.')
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('Zero-length embedding returned.')
    return a / norms


class ParamClient:
    """OpenAI-style embedding response adapter; change only here if event API differs."""
    def __init__(self, config):
        self.config = config

    def embed(self, texts, *, query=False):
        if not texts or any(not isinstance(x, str) or not x.strip() for x in texts):
            raise ValueError('Expected nonempty text strings.')
        c = self.config
        parts = []
        for start in range(0, len(texts), c.batch_size):
            chunk = texts[start:start+c.batch_size]
            payload = {'input': chunk}
            if c.model:
                payload['model'] = c.model
            if c.dimensions:
                payload['dimensions'] = c.dimensions
            if query and c.instruction:
                if c.mode == 'field':
                    payload['instruction'] = c.instruction
                elif c.mode == 'prefix':
                    payload['input'] = [f'{c.instruction}: {t}' for t in chunk]
            # The only network inference call in the product.
            try:
                r = requests.post(c.url, json=payload, headers={
                    'Authorization': f'Bearer {c.key}', 'Content-Type': 'application/json'
                }, timeout=40, allow_redirects=False)
            except requests.RequestException:
                raise RuntimeError('Param API connection failed. Check endpoint and network.') from None
            if r.status_code != 200:
                raise RuntimeError(f'Param API returned HTTP {r.status_code}. Check event API contract/key/quota.')
            try:
                rows = r.json()['data']
                rows = sorted(rows, key=lambda x: x['index'])
                if [x['index'] for x in rows] != list(range(len(chunk))):
                    raise ValueError('Bad indices')
                parts.extend(x['embedding'] for x in rows)
            except (ValueError, KeyError, TypeError):
                raise RuntimeError('Unexpected Param response schema. Check event documentation.') from None
        return normalize(parts)
