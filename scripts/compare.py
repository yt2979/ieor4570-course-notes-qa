#!/usr/bin/env python3
"""Explicit paired live comparison. Raw evidence stays under private output/."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate import _safe_error, _safe_error_data, corpus_version, evaluate_samples, load_dataset, select_samples
from scripts.judge import JUDGE_MODEL, RUBRIC_FIELDS

FROZEN_FILES = ('agent.py', 'analysis.py', 'baseline.py', 'core.py', 'retrieval.py', 'embeddings.py',
                'scripts/evaluate.py', 'scripts/compare.py', 'scripts/judge.py', 'pyproject.toml')
FULL_PASS_DEFINITION = ('A successful generation with valid schema and point integrity, canonical source membership, '
                        'actual read membership, exact quotes, source metadata, selected scope, and all four valid '
                        'judge booleans true. This is independent of historical expected_status/status_match; '
                        'the judge assesses answer and point statuses against evidence available within effective scope.')
LIMITATIONS = ('This small silver suite is model-judged when explicitly enabled; human review is pending. '
               'Mechanical declared-part/document coverage and exact quotations do not establish semantic correctness. '
               'Model-judged full pass is independent of historical status_match; scope-aware status appropriateness '
               'is judged semantically while schema, provenance, read, quote, metadata, scope, and point guards remain required. '
               'The comparison combines retrieval and repair differences: the agent may plan, search repeatedly, and '
               'repair submissions, while ordinary RAG searches the full question once and cannot repair. '
               'It does not isolate the causal effect of planning. Historical 24 cases are development material, '
               'not an untouched holdout. Changes after inspecting a frozen suite require new cases for a new held-out claim.')


def code_fingerprints():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FROZEN_FILES}


def _mean(rows, key, *, failures_zero=False):
    values = []
    for row in rows:
        value = row['metrics'].get(key)
        if row['error'] and failures_zero:
            value = 0
        if isinstance(value, (int, float)):
            values.append(value)
    return sum(values) / len(values) if values else None


def _judgment_completed(pair):
    judgment = pair.get('judgment')
    if pair.get('judge_error') is not None or not isinstance(judgment, dict):
        return False
    rubrics = judgment.get('rubrics', {})
    return isinstance(rubrics, dict) and all(
        isinstance(rubrics.get(method), dict) and all(type(rubrics[method].get(field)) is bool for field in RUBRIC_FIELDS)
        for method in ('agent', 'baseline'))


def _full_pass(pair, method):
    row = pair['methods'][method]
    metrics = row['metrics']
    return bool(_judgment_completed(pair) and row['error'] is None
                and all(metrics.get(guard) is True for guard in (
                    'schema_valid', 'source_membership_all', 'quote_membership_all', 'no_out_of_scope_citations'))
                and metrics.get('accepted_citations') == metrics.get('citation_count')
                and all(pair['judgment']['rubrics'][method][field] is True for field in RUBRIC_FIELDS))


def _method_summary(results, method, judged):
    rows = [pair['methods'][method] for pair in results]
    total_citations = sum(row['metrics']['citation_count'] for row in rows)
    accepted = sum(row['metrics']['accepted_citations'] for row in rows)
    rates = {name: _mean(rows, key, failures_zero=True) for name, key in (
        ('status_match_rate', 'status_match'), ('schema_valid_rate', 'schema_valid'),
        ('deterministic_pass_rate', 'deterministic_pass'), ('quote_membership_rate', 'quote_membership_all'),
        ('source_membership_rate', 'source_membership_all'), ('scope_valid_rate', 'no_out_of_scope_citations'),
        ('declared_part_coverage', 'declared_part_coverage'), ('supported_part_fraction', 'supported_part_fraction'),
        ('required_document_coverage', 'required_document_coverage'))}
    statuses = {status: sum(row['output'].get('status') == status and not row['error'] for row in rows)
                for status in ('answered', 'partial', 'insufficient_information')}
    return {'samples': len(rows), 'errors': sum(row['error'] is not None for row in rows), 'statuses': statuses,
            **rates, 'accepted_citation_precision': accepted / total_citations if total_citations else None,
            'page_recall': _mean(rows, 'evidence_recall'), 'page_precision': _mean(rows, 'page_precision'),
            'mrr': _mean(rows, 'mrr'), 'ndcg': _mean(rows, 'ndcg'),
            'runtime_ms': round(sum(row['runtime_ms'] for row in rows), 3),
            'mean_runtime_ms': round(sum(row['runtime_ms'] for row in rows) / len(rows), 3) if rows else None,
            'input_tokens': sum(row['metrics']['input_tokens'] for row in rows),
            'output_tokens': sum(row['metrics']['output_tokens'] for row in rows),
            'tool_count': sum(row['metrics']['tool_count'] for row in rows),
            'model_calls': sum(row['metrics'].get('model_calls', 0) for row in rows),
            'model_judged_full_pass_rate': (sum(_full_pass(pair, method) for pair in results) / len(results)
                                             if results else None) if judged else None,
            'model_judged_rates': {field: sum(
                (pair.get('judgment') or {}).get('rubrics', {}).get(method, {}).get(field) is True
                for pair in results) / len(results) if results else None for field in RUBRIC_FIELDS} if judged else None}


def run_comparison(samples, corpus, *, runners=None, completion=None, documents=None, seed=4570,
                   judge=False, judge_runner=None, judge_completion=None, judge_model=JUDGE_MODEL,
                   generator_model=None, dataset_hash=None, dataset_version='unknown', frozen_code=None):
    """Pair the same cases/corpus; API access occurs only via supplied/default runners."""
    from agent import MODEL, MAX_TOOLS, MAX_ROUNDS, RUN_SECONDS, run_agent
    generator_model = generator_model or MODEL
    if judge and judge_model == generator_model:
        raise ValueError('Judge must use a different model from the generator.')
    if runners is None:
        from baseline import run_baseline
        runners = {'agent': run_agent, 'baseline': run_baseline}
    if set(runners) != {'agent', 'baseline'}:
        raise ValueError('Comparison needs agent and baseline runners.')
    if judge and judge_runner is None:
        from scripts.judge import judge_pair
        judge_runner = judge_pair
    frozen = frozen_code if frozen_code is not None else code_fingerprints()
    order = ['agent', 'baseline']
    random.Random(seed).shuffle(order)
    results = []
    for index, sample in enumerate(samples):
        actual_order = order if index % 2 == 0 else list(reversed(order))
        scope = sample.get('documents', documents)
        pair = {'id': sample['id'], 'expected_status': sample['expected_status'], 'order': actual_order[:],
                'documents': scope, 'methods': {}, 'judgment': None, 'judge_error': None, 'judge_failure': None}
        for method in actual_order:
            def checked_runner(question, current_corpus, documents=None, completion=None):
                output = runners[method](question, current_corpus, documents=documents, completion=completion)
                if isinstance(output, dict) and output.get('model', generator_model) != generator_model:
                    error = ValueError('Generation model differs from the frozen shared generator.')
                    error.trace, error.usage = output.get('trace', []), output.get('usage', {})
                    error.model_calls = output.get('model_calls', 0)
                    raise error
                return output
            report = evaluate_samples([sample], corpus, mode='live_agent', agent_runner=checked_runner,
                                      completion=completion, documents=scope, model=generator_model,
                                      dataset_version=dataset_version)
            pair['methods'][method] = report['results'][0]
        if judge:
            judged_outputs = {method: {**row['output'], **({'error': row['error']} if row['error'] else {})}
                              for method, row in pair['methods'].items()}
            try:
                pair['judgment'] = judge_runner(sample, judged_outputs, corpus, seed=seed + index,
                                                completion=judge_completion, model=judge_model,
                                                generator_model=generator_model, documents=scope)
            except Exception as error:
                pair['judge_error'] = _safe_error(error)
                pair['judge_failure'] = _safe_error_data({
                    'usage': getattr(error, 'usage', {}), 'runtime_ms': getattr(error, 'runtime_ms', 0),
                    'raw_model_output': getattr(error, 'raw_model_output', None),
                    'private_input': getattr(error, 'private_input', None)})
        results.append(pair)
    judge_runs = [pair['judgment'] or pair['judge_failure'] or {} for pair in results]
    paired_full_pass = [(_full_pass(pair, 'agent'), _full_pass(pair, 'baseline')) for pair in results] if judge else []
    return {'mode': 'paired_live_comparison', 'created_at': datetime.now(timezone.utc).isoformat(),
            'dataset_version': dataset_version,
            'dataset_sha256': dataset_hash or hashlib.sha256(json.dumps(samples, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            'dataset_reference_status': 'silver_pending_human_review', 'corpus_version': corpus_version(corpus),
            'generation': {'model': generator_model, 'max_tokens': {'agent': 2500, 'baseline': 2500},
                           'retrieval': 'hybrid', 'top_k_per_search': 6,
                           'agent_max_tool_calls': MAX_TOOLS, 'agent_max_model_rounds': MAX_ROUNDS,
                           'agent_time_limit_seconds': RUN_SECONDS, 'baseline_max_model_calls': 1},
            'judge_model': judge_model if judge else None,
            'review_type': 'model_judged_silver_not_human' if judge else 'mechanical_checks_only',
            'seed': seed, 'frozen_code_sha256': frozen, 'code_unchanged_during_run': frozen == code_fingerprints(),
            'limitations': LIMITATIONS,
            'summary': {'pairs': len(results), 'judge_errors': sum(pair['judge_error'] is not None for pair in results),
                        'judged_pairs': len(results) if judge else 0,
                        'completed_judgments': sum(_judgment_completed(pair) for pair in results) if judge else 0,
                        'full_pass_denominator': len(results) if judge else 0,
                        'full_pass_denominator_policy': 'all_requested_pairs_including_generation_and_judge_failures',
                        'model_judged_full_pass_definition': FULL_PASS_DEFINITION,
                        'paired_full_pass_counts': {
                            'agent_only': sum(a and not b for a, b in paired_full_pass),
                            'baseline_only': sum(b and not a for a, b in paired_full_pass),
                            'both': sum(a and b for a, b in paired_full_pass),
                            'neither': sum(not a and not b for a, b in paired_full_pass)} if judge else None,
                        'judge_input_tokens': sum(run.get('usage', {}).get('input_tokens', 0) for run in judge_runs),
                        'judge_output_tokens': sum(run.get('usage', {}).get('output_tokens', 0) for run in judge_runs),
                        'judge_runtime_ms': round(sum(run.get('runtime_ms', 0) for run in judge_runs), 3),
                        'methods': {method: _method_summary(results, method, judge) for method in ('agent', 'baseline')}},
            'results': results}


def safe_summary(report):
    """Publishable metrics only: never answers, source text, traces, or rationales."""
    keys = ('mode', 'created_at', 'dataset_version', 'dataset_sha256', 'dataset_reference_status', 'corpus_version',
            'generation', 'judge_model', 'review_type', 'seed', 'frozen_code_sha256', 'code_unchanged_during_run',
            'limitations', 'summary')
    safe = {key: report[key] for key in keys}
    safe['cases'] = []
    for pair in report['results']:
        methods = {}
        for method, row in pair['methods'].items():
            rubric = (pair.get('judgment') or {}).get('rubrics', {}).get(method)
            status = row['output'].get('status')
            status = status if isinstance(status, str) and status in {'answered', 'partial', 'insufficient_information'} else 'invalid'
            methods[method] = {'status': status if not row['error'] else 'error',
                               'runtime_ms': row['runtime_ms'], 'metrics': row['metrics'],
                               'error_type': row['error']['type'] if row['error'] else None,
                               'model_judged_full_pass': _full_pass(pair, method) if report['judge_model'] is not None else None,
                               'model_judged': {field: rubric.get(field) for field in RUBRIC_FIELDS} if rubric else None}
        safe['cases'].append({'id': pair['id'], 'expected_status': pair['expected_status'], 'methods': methods,
                              'judge_error_type': pair['judge_error']['type'] if pair['judge_error'] else None})
    return safe


def _private_path(path, private_root):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(private_root).resolve()):
        raise ValueError('Raw reports and freeze manifests must stay in the private output directory.')
    return path


def _write_json(path, value, private=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    if private:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(encoded)
        path.chmod(0o600)
    else:
        path.write_text(encoded, encoding='utf-8')


def save_reports(report, output_path, summary_path=None, *, private_root=ROOT / 'output'):
    output_path = _private_path(output_path, private_root)
    summary_path = Path(summary_path) if summary_path else output_path.with_name(output_path.stem + '.summary.json')
    if output_path == summary_path.resolve():
        raise ValueError('Raw report and summary need separate paths.')
    _write_json(output_path, report, private=True)
    _write_json(summary_path, safe_summary(report))
    return output_path, summary_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True, help='Explicit frozen dataset path; no implicit challenge dataset.')
    parser.add_argument('--live', action='store_true', help='Explicitly authorize both real generators; incurs API charges.')
    parser.add_argument('--judge', action='store_true', help='Also run the distinct blinded model judge; incurs API charges.')
    parser.add_argument('--judge-model', default=JUDGE_MODEL)
    parser.add_argument('--seed', type=int, default=4570)
    parser.add_argument('--limit', type=int, help='Use the first N selected cases, at most 100.')
    parser.add_argument('--split', choices=('all', 'dev', 'held_out'), default='all')
    parser.add_argument('--documents', nargs='*', default=None)
    parser.add_argument('--corpus', type=Path, default=ROOT / 'corpus')
    parser.add_argument('--output', type=Path, help='Private raw JSON path under output/.')
    parser.add_argument('--summary', type=Path, help='Safe summary JSON, suitable for review after the run.')
    args = parser.parse_args(argv)
    if args.limit is not None and not 1 <= args.limit <= 100:
        parser.error('--limit must be between 1 and 100.')
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.live:
        raise SystemExit('Paired generation requires explicit --live. Add --judge only when model judging is authorized.')
    from agent import MODEL
    from core import Corpus
    if args.judge and args.judge_model == MODEL:
        raise SystemExit('Judge must use a different model from the generator.')
    output = _private_path(args.output or ROOT / 'output' / 'comparisons' /
                           (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json'), ROOT / 'output')
    # Freeze all implementation hashes before opening the explicit dataset or executing either method.
    frozen = code_fingerprints()
    dataset_hash = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    dataset = load_dataset(args.dataset)
    if hashlib.sha256(args.dataset.read_bytes()).hexdigest() != dataset_hash:
        raise SystemExit('Dataset changed while loading; aborting before generation.')
    samples = select_samples(dataset['samples'], args.split, args.limit or len(dataset['samples']))
    if not samples:
        raise SystemExit('No cases matched the requested split.')
    _write_json(output.with_name(output.stem + '.freeze.json'),
                {'created_at': datetime.now(timezone.utc).isoformat(), 'dataset_sha256': dataset_hash,
                 'frozen_code_sha256': frozen, 'generator_model': MODEL, 'judge_model': args.judge_model if args.judge else None,
                 'generation_max_tokens': {'agent': 2500, 'baseline': 2500}, 'seed': args.seed}, private=True)
    corpus = Corpus.load(args.corpus, enable_dense=True)
    if not corpus.passages:
        raise SystemExit('Corpus is empty.')
    report = run_comparison(samples, corpus, documents=args.documents, seed=args.seed, judge=args.judge,
                            judge_model=args.judge_model, dataset_hash=dataset_hash,
                            dataset_version=dataset.get('version', 'unknown'), frozen_code=frozen)
    raw_path, summary_path = save_reports(report, output, args.summary)
    print(f"Compared {report['summary']['pairs']} pairs. Review type: {report['review_type']}.")
    print(f'Private raw results: {raw_path}\nSafe summary: {summary_path}')
    return report


if __name__ == '__main__':
    main()
