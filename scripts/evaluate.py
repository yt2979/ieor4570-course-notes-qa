#!/usr/bin/env python3
"""Evaluate fixed course QA cases. Default: offline retrieval, with no model/API calls.

Automatic checks cover observable structure and evidence membership, not semantic
correctness. Reference facts are silver candidates awaiting human review. Page
recall/precision/MRR/nDCG adapt the prior project's retrieval evaluation, using
unique (document, page) pairs instead of unstable content-hash source IDs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATUSES = {'answered', 'partial', 'insufficient_information'}


def load_dataset(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    samples = payload.get('samples')
    if not isinstance(samples, list) or not samples:
        raise ValueError('Dataset must contain a nonempty samples list.')
    ids = set()
    for sample in samples:
        if sample.get('id') in ids or not isinstance(sample.get('id'), str):
            raise ValueError('Dataset sample IDs must be unique strings.')
        ids.add(sample['id'])
        if sample.get('expected_status') not in STATUSES or sample.get('split') not in {'dev', 'held_out'}:
            raise ValueError('Each sample needs a valid expected_status and split.')
        if not isinstance(sample.get('question'), str) or not sample['question'].strip():
            raise ValueError('Each sample needs a question.')
        if not isinstance(sample.get('gold_evidence'), list):
            raise ValueError('Each sample needs a page evidence list.')
        if sample['expected_status'] in {'answered', 'partial'} and not sample['gold_evidence']:
            raise ValueError('Answerable samples need reference evidence pages.')
    return payload


def select_samples(samples, split='all', limit=24):
    return [s for s in samples if split == 'all' or s['split'] == split][:limit]


def _page(passage):
    return (passage['document'], int(passage['page']))


def _trace_evidence(result, corpus, documents):
    searched, read, ordered_pages = set(), set(), []
    allowed = set(documents) if documents is not None else None
    for call in result.get('trace', []):
        if not isinstance(call, dict):
            continue
        name, raw = call.get('name'), call.get('result')
        if name == 'search_materials':
            items = raw if isinstance(raw, list) else []
        elif name == 'read_passage' and isinstance(raw, dict) and 'error' not in raw:
            items = [raw]
        else:
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            pid = item.get('canonical_source_id',item.get('id'))
            canonical = corpus.passages.get(pid) if isinstance(pid, str) else None
            if canonical is None or (allowed is not None and canonical['document'] not in allowed):
                continue
            if name == 'search_materials':
                searched.add(pid)
            elif isinstance(call.get('args'), dict) and call['args'].get('source_id') in (pid,item.get('id')):
                read.add(pid)
            else:
                continue
            page = _page(canonical)
            if page not in ordered_pages:
                ordered_pages.append(page)
    return searched, read, ordered_pages


def _page_metrics(sample, pages):
    sets = [sample.get('gold_evidence', [])] + sample.get('valid_evidence_sets', [])
    references = [{_page(p) for p in evidence} for evidence in sets if evidence]
    if not references:
        return {'evidence_recall': None, 'page_precision': None, 'mrr': None, 'ndcg': None,
                'retrieved_page_count': len(pages), 'reference_page_count': 0}
    # Alternative complete reference sets are equally valid; do not union them.
    gold = max(references, key=lambda ref: (len(ref.intersection(pages)) / len(ref), -len(ref)))
    gains = [int(page in gold) for page in pages]
    matched = sum(gains)
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), len(pages)) + 1))
    return {'evidence_recall': matched / len(gold),
            'page_precision': matched / len(pages) if pages else 0.0,
            'mrr': next((1 / rank for rank, gain in enumerate(gains, 1) if gain), 0.0),
            'ndcg': dcg / ideal if ideal else 0.0,
            'retrieved_page_count': len(pages), 'reference_page_count': len(gold)}


def _analysis_metrics(result, citations, corpus, documents, question):
    """Inspect declared structure only; this cannot detect a semantically omitted aspect."""
    unavailable = {'declared_part_coverage': None, 'supported_part_fraction': None,
                   'required_document_coverage': None, 'declared_parts': 0, 'supported_parts': 0}
    if 'points' not in result and 'plan' not in result:
        return result.get('status') != 'partial', unavailable
    plan, points = result.get('plan'), result.get('points')
    aspects = plan.get('aspects') if isinstance(plan, dict) else None
    if not isinstance(aspects, list) or not 1 <= len(aspects) <= 4 or not isinstance(points, list):
        return False, unavailable
    aspect_ids = [a.get('id') for a in aspects if isinstance(a, dict)]
    point_ids = [p.get('aspect_id') for p in points if isinstance(p, dict)]
    valid_ids = all(isinstance(i, str) for i in aspect_ids + point_ids)
    if not valid_ids:
        return False, unavailable
    schema = (valid_ids and aspect_ids == [f'P{i}' for i in range(1, len(aspects) + 1)]
              and len(points) == len(aspects) and len(set(point_ids)) == len(points)
              and set(point_ids) == set(aspect_ids)) if valid_ids else False
    by_id = {p['aspect_id']: p for p in points if isinstance(p, dict) and isinstance(p.get('aspect_id'), str)}
    complete = sum(aspect_id in by_id for aspect_id in aspect_ids)
    supported, doc_hits, doc_total, declared_docs = 0, 0, 0, set()
    known_docs = {p['document'] for p in corpus.passages.values()}
    from analysis import make_plan, mentioned_documents
    try:
        inputs = [{**aspect, 'required_documents': aspect.get('search_targets', aspect.get('required_documents'))}
                  for aspect in aspects]
        normalized = make_plan(inputs, sorted(known_docs), required_documents=plan.get('named_documents', []))
        binding_keys = ('id', 'title', 'question', 'required_documents')
        binding_valid = all(all(normalized_aspect[key] == aspect.get(key) for key in binding_keys)
                            for normalized_aspect, aspect in zip(normalized['aspects'], aspects))
        schema = bool(schema and binding_valid
                      and set(mentioned_documents(question, sorted(known_docs))).issubset(normalized['named_documents']))
    except (ValueError, TypeError, KeyError):
        schema = False
    allowed = set(documents) if documents is not None else known_docs
    referenced = set()
    for aspect in aspects:
        if not isinstance(aspect, dict):
            schema = False
            continue
        required = aspect.get('required_documents')
        if not isinstance(required, list) or len(required) > 3 or not all(isinstance(d, str) and d in known_docs for d in required):
            schema = False
            required = []
        declared_docs.update(required)
        doc_total += len(required)
        point = by_id.get(aspect.get('id'), {})
        indices = point.get('citation_indices')
        valid_indices = (isinstance(indices, list) and all(type(i) is int and 1 <= i <= len(citations) for i in indices))
        text = point.get('text')
        schema = bool(schema and isinstance(text, str) and 0 < len(text.strip()) <= 1200
                      and point.get('required_documents') == required and point.get('title') == aspect.get('title')
                      and valid_indices)
        indices = indices if valid_indices else []
        referenced.update(indices)
        if point.get('status') == 'supported':
            supported += 1
            cited_docs = {corpus.passages.get(citations[i - 1].get('source_id'), {}).get('document')
                          for i in indices if isinstance(citations[i - 1], dict)
                          and isinstance(citations[i - 1].get('source_id'), str)}
            doc_hits += len(set(required).intersection(cited_docs))
            schema = bool(schema and 1 <= len(indices) <= 3 and set(required).issubset(cited_docs)
                          and point.get('reason') in (None, '', 'not_applicable'))
        elif point.get('status') == 'missing':
            reason = point.get('reason')
            schema = bool(schema and not indices and isinstance(reason, str)
                          and reason in {'not_found', 'not_selected', 'budget_limit'}
                          and (reason != 'not_selected' or any(d not in allowed for d in required)))
        else:
            schema = False
    named = plan.get('named_documents', [])
    schema = bool(schema and isinstance(named, list) and all(isinstance(d, str) and d in declared_docs for d in named)
                  and referenced == set(range(1, len(citations) + 1)))
    derived = 'answered' if supported == len(aspects) else ('partial' if supported else 'insufficient_information')
    schema = bool(schema and result.get('status') == derived)
    return schema, {'declared_part_coverage': complete / len(aspects),
                    'supported_part_fraction': supported / len(aspects),
                    'required_document_coverage': doc_hits / doc_total if doc_total else None,
                    'declared_parts': len(aspects), 'supported_parts': supported}


def score_result(sample, result, corpus, documents=None, retrieval_only=False):
    """Check canonical source membership; never grade prose with keyword overlap."""
    result = result if isinstance(result, dict) else {}
    status = result.get('status') if isinstance(result.get('status'), str) else None
    trace = result.get('trace', [])
    if not isinstance(trace, list):
        trace = []
    searched, read, pages = _trace_evidence({**result, 'trace': trace}, corpus, documents)
    citations = result.get('citations')
    typed = isinstance(citations, list) and len(citations) <= (12 if 'points' in result else 6) and all(
        isinstance(c, dict) and isinstance(c.get('source_id'), str)
        and isinstance(c.get('quote'), str) and 8 <= len(c['quote'].strip()) <= 700
        for c in citations)
    schema = (status in STATUSES
              and isinstance(result.get('answer'), str)
              and 0 < len(result['answer'].strip()) <= 6000 and typed
              and (bool(citations) if status in {'answered', 'partial'} else citations == []))
    citation_list = citations if isinstance(citations, list) else []
    analysis_valid, coverage = _analysis_metrics(result, citation_list, corpus, documents, sample['question'])
    schema = schema and analysis_valid
    source_checks, quote_checks, scope_checks, accepted = [], [], [], []
    allowed = set(documents) if documents is not None else None
    normalize = lambda value: ' '.join(value.split()).casefold()
    for citation in citation_list:
        citation = citation if isinstance(citation, dict) else {}
        pid, quote = citation.get('source_id'), citation.get('quote')
        canonical = corpus.passages.get(pid) if isinstance(pid, str) else None
        source_ok = canonical is not None and pid in searched
        scope_ok = canonical is not None and (allowed is None or canonical['document'] in allowed)
        quote_ok = (canonical is not None and isinstance(quote, str)
                    and 8 <= len(quote.strip()) <= 700
                    and normalize(quote) in normalize(canonical['text']))
        metadata_ok = canonical is not None and all(
            key not in citation or citation[key] == canonical[key] for key in ('document', 'page'))
        source_checks.append(source_ok)
        quote_checks.append(quote_ok)
        scope_checks.append(scope_ok)
        accepted.append(source_ok and scope_ok and quote_ok and metadata_ok and pid in read)
    usage = result.get('usage') if isinstance(result.get('usage'), dict) else {}
    def count_tokens(name):
        value = usage.get(name, 0)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0
    model_calls = result.get('model_calls', 0)
    model_calls = model_calls if type(model_calls) is int and model_calls >= 0 else 0
    status_match = result.get('status') == sample['expected_status']
    metrics = {**_page_metrics(sample, pages), **coverage, 'schema_valid': bool(schema), 'status_match': status_match,
               'citation_count': len(citation_list), 'accepted_citations': sum(accepted),
               'accepted_citation_precision': (sum(accepted) / len(accepted) if accepted else
                                               (0.0 if status in {'answered', 'partial'} else None)),
               'source_membership_all': all(source_checks), 'quote_membership_all': all(quote_checks),
               'no_out_of_scope_citations': all(scope_checks), 'tool_count': len(trace),
               'model_calls': model_calls,
               'input_tokens': count_tokens('input_tokens'), 'output_tokens': count_tokens('output_tokens'),
               'deterministic_pass': bool(schema and status_match and all(accepted))}
    if retrieval_only:
        for key in ('schema_valid', 'status_match', 'accepted_citation_precision',
                    'source_membership_all', 'quote_membership_all', 'no_out_of_scope_citations',
                    'deterministic_pass', 'declared_part_coverage', 'supported_part_fraction',
                    'required_document_coverage'):
            metrics[key] = None
    return metrics


def _redact(text):
    for name, value in os.environ.items():
        if any(word in name.upper() for word in ('SECRET', 'TOKEN', 'KEY', 'PASSWORD', 'CREDENTIAL')) and len(value) >= 4:
            text = text.replace(value, '[REDACTED]')
    text = re.sub(r'(?i)(bearer\s+)[^\s\"\'<>]+', r'\1[REDACTED]', text)
    return re.sub(r'(?i)((?:api[_-]?key|access[_-]?token|password|secret)\s*[=:]\s*)[^\s,;\"\'<>]+',
                  r'\1[REDACTED]', text)


def _safe_error(error):
    return {'type': type(error).__name__, 'message': _redact(str(error)),
            'traceback': _redact(''.join(traceback.format_exception(type(error), error, error.__traceback__)))}


def _safe_error_data(value):
    if isinstance(value, str):
        return _redact(value)
    if isinstance(value, list):
        return [_safe_error_data(item) for item in value]
    if isinstance(value, dict):
        return {key: _safe_error_data(item) for key, item in value.items()}
    return value


def corpus_version(corpus):
    manifest_version = getattr(corpus, 'manifest', {}).get('corpus_version')
    if manifest_version:
        return manifest_version
    canonical = json.dumps(sorted(corpus.passages.values(), key=lambda p: p['id']),
                           sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def evaluate_samples(samples, corpus, mode='offline_retrieval', agent_runner=None,
                     completion=None, documents=None, model=None, dataset_version='unknown', method='hybrid'):
    if mode not in {'offline_retrieval', 'live_agent'}:
        raise ValueError('Unknown evaluation mode.')
    if mode == 'live_agent' and agent_runner is None:
        from agent import run_agent
        agent_runner = run_agent
    results = []
    for sample in samples:
        started = time.perf_counter()
        error = None
        try:
            if mode == 'offline_retrieval':
                passages = corpus.search(sample['question'], documents=documents, limit=6, method=method)
                output = {'trace': [{'name': 'search_materials', 'args': {'query': sample['question']},
                                     'result': passages}], 'usage': {'input_tokens': 0, 'output_tokens': 0}}
            else:
                output = agent_runner(sample['question'], corpus, documents=documents, completion=completion)
                if not isinstance(output, dict):
                    raise TypeError('Agent output must be an object.')
        except Exception as exc:
            error = _safe_error(exc)
            output = _safe_error_data({'trace': getattr(exc, 'trace', []), 'usage': getattr(exc, 'usage', {}),
                                       'run_id': getattr(exc, 'run_id', None),
                                       'model_calls': getattr(exc, 'model_calls', 0),
                                       'raw_model_output': getattr(exc, 'raw_model_output', None),
                                       'corpus_version': corpus_version(corpus)})
        runtime = (time.perf_counter() - started) * 1000
        metrics = score_result(sample, output, corpus, documents=documents,
                               retrieval_only=mode == 'offline_retrieval')
        if error and mode == 'live_agent':
            metrics['deterministic_pass'] = False
            metrics['status_match'] = False
            metrics['schema_valid'] = False
        results.append({'id': sample['id'], 'question': sample['question'], 'split': sample['split'],
                        'tags': sample['tags'], 'expected_status': sample['expected_status'],
                        'reference_verified': sample.get('reference_verified', False),
                        'gold_evidence': sample['gold_evidence'], 'reference_facts': sample['reference_facts'],
                        'output': output, 'metrics': metrics, 'runtime_ms': round(runtime, 3), 'error': error})
    def mean(key):
        values = [r['metrics'][key] for r in results if r['metrics'].get(key) is not None]
        return sum(values) / len(values) if values else None
    citation_count = sum(r['metrics']['citation_count'] for r in results)
    accepted_citations = sum(r['metrics']['accepted_citations'] for r in results)
    summary = {'samples': len(results), 'errors': sum(r['error'] is not None for r in results),
               'reference_verified_samples': sum(r['reference_verified'] is True for r in results),
               'reference_unverified_samples': sum(r['reference_verified'] is not True for r in results),
               'status_match_rate': mean('status_match'), 'schema_valid_rate': mean('schema_valid'),
               'deterministic_pass_rate': mean('deterministic_pass'),
               'declared_part_coverage': mean('declared_part_coverage'),
               'supported_part_fraction': mean('supported_part_fraction'),
               'required_document_coverage': mean('required_document_coverage'),
               'answerable_evidence_recall': mean('evidence_recall'),
               'page_precision': mean('page_precision'), 'mrr': mean('mrr'), 'ndcg': mean('ndcg'),
               'accepted_citation_precision': accepted_citations / citation_count if citation_count else None,
               'input_tokens': sum(r['metrics']['input_tokens'] for r in results),
               'output_tokens': sum(r['metrics']['output_tokens'] for r in results),
               'tool_count': sum(r['metrics']['tool_count'] for r in results),
               'model_calls': sum(r['metrics']['model_calls'] for r in results),
               'runtime_ms': round(sum(r['runtime_ms'] for r in results), 3)}
    actual_methods=sorted({item.get('method','unknown') for row in results
                           for call in row['output'].get('trace',[]) if call.get('name')=='search_materials'
                           for item in (call.get('result') if isinstance(call.get('result'),list) else [])})
    return {'mode': mode, 'created_at': datetime.now(timezone.utc).isoformat(),
            'corpus_version': corpus_version(corpus), 'dataset_version': dataset_version,
            'dataset_reference_status': 'silver_pending_human_review',
            'dataset_usage': 'Historical cases are development material; split labels alone do not establish an untouched holdout.',
            'model': model or next((r['output'].get('model') for r in results if r['output'].get('model')), 'none'),
            'requested_retrieval_method': method if mode == 'offline_retrieval' else 'agent_configured',
            'retrieval_method': ','.join(actual_methods) or 'no_successful_search', 'documents': documents,
            'retrieval_status': corpus.status() if hasattr(corpus, 'status') else None,
            'metric_limits': 'Deterministic pass and accepted-citation precision do not establish factual correctness, claim support, or completeness. Human review is required. Page metrics use unverified silver reference pages; no keyword semantic scoring is performed.',
            'summary': summary, 'results': results}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Explicitly run the real agent; may incur API charges.')
    parser.add_argument('--limit', type=int, default=24, help='Number of fixed samples (1-24).')
    parser.add_argument('--split', choices=['all', 'dev', 'held_out'], default='all',
                        help='Filter stored labels only. Historical cases are development, not an untouched holdout.')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'evals' / 'dataset.json')
    parser.add_argument('--corpus', type=Path, default=ROOT / 'corpus')
    parser.add_argument('--method', choices=['hybrid', 'bm25'], default='bm25',
                        help='Offline retrieval method; live runs use the agent retrieval configuration.')
    parser.add_argument('--output', type=Path, help='Output JSON path; default output/evals/<UTC timestamp>.json')
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 24:
        parser.error('--limit must be between 1 and 24; live runs are capped at 24 samples.')
    return args


def main(argv=None):
    args = parse_args(argv)
    from core import Corpus
    # A saved dense index still needs paid/network query embeddings. The default
    # evaluation explicitly disables that adapter and uses its lexical fallback.
    corpus = Corpus.load(args.corpus, enable_dense=args.live)
    if not corpus.passages:
        raise SystemExit('Corpus is empty. Run ingestion before evaluation.')
    dataset = load_dataset(args.dataset)
    samples = select_samples(dataset['samples'], args.split, args.limit)
    report = evaluate_samples(samples, corpus, mode='live_agent' if args.live else 'offline_retrieval',
                              dataset_version=dataset['version'], method=args.method)
    output_path = args.output or ROOT / 'output' / 'evals' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    summary = report['summary']
    recall = summary['answerable_evidence_recall']
    recall_text = f'{recall:.3f}' if recall is not None else 'n/a'
    print(f"{report['mode']}: {summary['samples']} samples, {summary['errors']} errors; page recall={recall_text}; tokens={summary['input_tokens']} in/{summary['output_tokens']} out")
    if args.live:
        print(f"Status match={summary['status_match_rate']:.3f}; deterministic pass={summary['deterministic_pass_rate']:.3f} (human semantic review pending)")
    print(f'Results: {output_path}')
    return report


if __name__ == '__main__':
    main()
