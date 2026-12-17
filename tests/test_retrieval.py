import csv
from unittest.mock import patch, Mock
import numpy as np
import pytest
from src.embeddings import Config, ParamClient, normalize, ROOT
from src.retrieval import load_cards, rank, keyword_rank
from evaluation.run import hit, rr


def test_rank_and_math():
    cards = [{'id':'a'},{'id':'b'},{'id':'c'}]
    mat = normalize([[1,0],[0,1],[-1,0]])
    assert [c['id'] for c,s in rank(cards,mat,[1,0])] == ['a','b','c']
    assert rank(cards,mat,[1,0])[0][1] == 1
    with pytest.raises(ValueError):
        rank(cards,mat,[1,0,0])


def test_dataset_ids_and_languages():
    cards = load_cards()
    ids = {c['id'] for c in cards}
    queries = list(csv.DictReader((ROOT/'evaluation/queries.csv').open(encoding='utf-8')))
    assert set(r['language'] for r in queries) == {'en','hi','te','mr'}
    assert all(set(filter(None,r['expected_ids'].split(';'))) <= ids for r in queries)
    assert all(c['url'].startswith('https://') for c in cards)


def test_keyword_and_metrics():
    assert keyword_rank(load_cards(),'zzzxqqq') == []
    assert hit(['b','a'],{'a'},2)
    assert not hit(['b','a'],{'a'},1)
    assert rr(['b','a'],{'a'}) == .5


def test_mock_api_payload_and_order():
    c = ParamClient(Config('https://example.invalid/v1/embeddings','fake-test-key', batch_size=2))
    response = Mock(status_code=200)
    response.json.return_value = {'data':[{'index':1,'embedding':[0,2]},{'index':0,'embedding':[2,0]}]}
    with patch('src.embeddings.requests.post',return_value=response) as post:
        assert np.allclose(c.embed(['a','b'],query=True), np.eye(2))
        assert post.call_args.kwargs['json']['instruction'] == c.config.instruction
        assert post.call_args.kwargs['json']['input'] == ['a','b']
        c.embed(['a','b'],query=False)
        assert 'instruction' not in post.call_args.kwargs['json']


def test_no_fallback_on_failed_api():
    c = ParamClient(Config('https://example.invalid/v1/embeddings','fake-test-key'))
    with patch('src.embeddings.requests.post',return_value=Mock(status_code=401)):
        with pytest.raises(RuntimeError,match='HTTP 401'):
            c.embed(['a'])
