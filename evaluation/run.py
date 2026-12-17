"""Run from root: python -m evaluation.run [--keyword-only]."""
import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from src.retrieval import build, get_threshold, keyword_rank, load_cards, rank
from src.embeddings import ROOT


def hit(ids, expected, k):
    return bool(set(ids[:k]) & expected)


def rr(ids, expected):
    return next((1 / i for i, x in enumerate(ids, 1) if x in expected), 0.0)


def aggregate(rows, method):
    eligible = [x for x in rows if x['expected_ids']]
    ood = [x for x in rows if not x['expected_ids']]
    return {'answerable_n': len(eligible), 'out_of_scope_n': len(ood),
            'hit_at_1': round(statistics.mean(x[f'{method}_hit1'] for x in eligible), 4) if eligible else None,
            'hit_at_3': round(statistics.mean(x[f'{method}_hit3'] for x in eligible), 4) if eligible else None,
            'mrr_at_3': round(statistics.mean(x[f'{method}_rr'] for x in eligible), 4) if eligible else None,
            'out_of_scope_abstained': sum(not x[f'{method}_ids'] for x in ood),
            'out_of_scope_abstention_rate': round(statistics.mean(not x[f'{method}_ids'] for x in ood), 4) if ood else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--keyword-only', action='store_true')
    args = p.parse_args()
    folder = ROOT / 'evaluation'
    queries = list(csv.DictReader((folder / 'queries.csv').open(encoding='utf-8')))
    cards = load_cards()
    threshold = None
    if not args.keyword_only:
        cards, client, matrix = build()
        threshold = get_threshold()
    results = []
    for query in queries:
        q = query['query']
        expected = set(filter(None, query['expected_ids'].split(';')))
        kw = keyword_rank(cards, q)
        row = dict(query, keyword_ids=[c['id'] for c, _ in kw])
        methods = ['keyword']
        if not args.keyword_only:
            started = time.perf_counter()
            vector = client.embed([q], query=True)[0]
            matches = rank(cards, matrix, vector)
            elapsed = (time.perf_counter()-started)*1000
            accepted = [(c,s) for c,s in matches if threshold is None or s >= threshold]
            row.update(semantic_ids=[c['id'] for c,_ in accepted],
                       semantic_raw_scores=[{'id':c['id'], 'score':round(s,6)} for c,s in matches],
                       semantic_latency_ms=round(elapsed,2))
            methods.append('semantic')
        for m in methods:
            ids = row[f'{m}_ids']
            row.update({f'{m}_hit1': hit(ids,expected,1), f'{m}_hit3': hit(ids,expected,3), f'{m}_rr': rr(ids,expected)})
        results.append(row)
        print(query['query_id'], {m: row[f'{m}_ids'] for m in methods}, flush=True)
    summary = {'mode': 'keyword_only' if args.keyword_only else 'live_param_api',
               'corpus_size': len(cards), 'threshold': threshold, 'total_queries': len(results), 'methods': {}}
    for m in methods:
        summary['methods'][m] = {'overall': aggregate(results,m), 'by_language': {lang:aggregate([r for r in results if r['language']==lang],m) for lang in sorted({r['language'] for r in results})}}
    if not args.keyword_only:
        summary['semantic_median_latency_ms'] = round(statistics.median(r['semantic_latency_ms'] for r in results),2)
    stem = 'keyword_only' if args.keyword_only else 'live_param'
    (folder / f'{stem}_outputs.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (folder / f'{stem}_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__ == '__main__':
    main()
