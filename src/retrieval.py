"""Deterministic cosine retrieval and a non-AI exact-token baseline."""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from src.embeddings import ROOT, Config, ParamClient, normalize

CARDS_PATH = ROOT / 'data' / 'cards.json'
CACHE = ROOT / '.cache'


def load_cards():
    cards = json.loads(CARDS_PATH.read_text(encoding='utf-8'))
    if not cards or len({c['id'] for c in cards}) != len(cards):
        raise ValueError('Empty corpus or duplicate IDs.')
    for c in cards:
        if not all(c.get(k) for k in ('id', 'title', 'body', 'source', 'url', 'category')):
            raise ValueError('Incomplete card.')
    return cards


def card_text(card):
    return f"{card['title']}\n{card['body']}"


def index_fingerprint(cards, config):
    material = json.dumps({'cards': cards, 'url': config.url, 'model': config.model,
                           'dimensions': config.dimensions, 'instruction': config.instruction,
                           'mode': config.mode, 'format': 1}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(material.encode()).hexdigest()


def load_index(cards, client, *, rebuild=False):
    fingerprint = index_fingerprint(cards, client.config)
    p = CACHE / f'{fingerprint}.npy'
    if p.exists() and not rebuild:
        x = normalize(np.load(p, allow_pickle=False))
        if len(x) != len(cards):
            raise ValueError('Index size mismatch; rebuild.')
        return x
    x = client.embed([card_text(c) for c in cards], query=False)
    CACHE.mkdir(exist_ok=True)
    np.save(p, x, allow_pickle=False)
    return x


def rank(cards, matrix, query_vector, k=3):
    q = normalize(np.asarray(query_vector).reshape(1, -1))[0]
    if matrix.shape != (len(cards), len(q)):
        raise ValueError('Query/index dimensions differ; check configuration and rebuild.')
    scores = np.clip(matrix @ q, -1.0, 1.0)
    indices = sorted(range(len(cards)), key=lambda i: (-float(scores[i]), cards[i]['id']))[:k]
    return [(cards[i], float(scores[i])) for i in indices]


def tokens(text):
    return set(re.findall(r'\w+', text.casefold(), flags=re.UNICODE))


def keyword_rank(cards, text, k=3):
    q = tokens(text)
    matches = [(c, len(q & tokens(card_text(c)))) for c in cards]
    return sorted((r for r in matches if r[1] > 0), key=lambda r: (-r[1], r[0]['id']))[:k]


def get_threshold():
    raw = os.getenv('MIN_SIMILARITY', '').strip()
    if not raw:
        return None
    t = float(raw)
    if not -1 <= t <= 1:
        raise ValueError('MIN_SIMILARITY must be between -1 and 1.')
    return t


def build():
    cards = load_cards()
    client = ParamClient(Config.from_env())
    return cards, client, load_index(cards, client)
