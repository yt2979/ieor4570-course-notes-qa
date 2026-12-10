"""Paired comparison never drops failed cases or silently enables a judge/API."""
import importlib
import json
from pathlib import Path

import pytest

from test_eval import SmallCorpus, answer, pointwise_answer, sample


def compare_module():
    assert (Path(__file__).resolve().parents[1] / 'scripts' / 'compare.py').exists(), 'Paired comparator is missing.'
    return importlib.import_module('scripts.compare')


def runners(calls):
    def make(method):
        def run(question, corpus, documents=None, completion=None):
            calls.append((question, method, id(corpus), documents))
            if method == 'baseline' and question == 'fail':
                raise RuntimeError('private failure details')
            return answer(corpus)
        return run
    return {method: make(method) for method in ('agent', 'baseline')}


def test_seeded_orders_alternate_with_same_corpus_scope_and_errors_in_denominator():
    m, calls, corpus = compare_module(), [], SmallCorpus()
    report = m.run_comparison([sample(question='ok'), sample(id='bad', question='fail')], corpus,
                              runners=runners(calls), seed=17, documents=['Tool Calling'],
                              generator_model='injected-test', dataset_hash='synthetic-hash')
    assert [entry[1] for entry in calls[:2]] == list(reversed([entry[1] for entry in calls[2:]]))
    assert {entry[2] for entry in calls} == {id(corpus)}
    assert all(entry[3] == ['Tool Calling'] for entry in calls)
    assert report['summary']['methods']['agent']['samples'] == 2
    baseline = report['summary']['methods']['baseline']
    assert baseline['samples'] == 2 and baseline['errors'] == 1
    assert baseline['status_match_rate'] == 0.5 and baseline['schema_valid_rate'] == 0.5
    assert baseline['deterministic_pass_rate'] == 0.5
    assert report['generation']['max_tokens'] == {'agent': 2500, 'baseline': 2500}
    assert report['generation']['model'] == 'injected-test'
    assert report['dataset_sha256'] == 'synthetic-hash'
    assert 'agent.py' in report['frozen_code_sha256'] and 'scripts/judge.py' in report['frozen_code_sha256']
    assert report['judge_model'] is None
    assert report['code_unchanged_during_run'] is True


def test_safe_summary_has_metrics_but_no_answers_reference_facts_sources_or_private_errors(tmp_path):
    m, calls = compare_module(), []
    report = m.run_comparison([sample(question='fail')], SmallCorpus(), runners=runners(calls), generator_model='injected-test')
    safe = m.safe_summary(report)
    encoded = json.dumps(safe)
    for sensitive in ('software surrounding the model', 'A harness surrounds a model.', 'private failure details',
                      'reference_facts', 'traceback', 'gold_evidence', 'citations', 'trace'):
        # Metric keys may describe citations; raw source/citation containers may not occur.
        if sensitive in {'citations', 'trace'}:
            assert f'"{sensitive}":' not in encoded
        else:
            assert sensitive not in encoded
    assert safe['cases'][0]['methods']['baseline']['error_type'] == 'RuntimeError'
    raw_path, summary_path = tmp_path / 'private' / 'raw.json', tmp_path / 'safe.json'
    m.save_reports(report, raw_path, summary_path, private_root=tmp_path / 'private')
    assert json.loads(raw_path.read_text())['results'][0]['methods']['agent']['output']['answer']
    assert json.loads(summary_path.read_text()) == safe
    with pytest.raises(ValueError, match='private'):
        m.save_reports(report, tmp_path / 'outside.json', private_root=tmp_path / 'private')


def test_judge_is_explicit_and_judge_failures_stay_in_denominator():
    m, calls, judge_calls = compare_module(), [], []
    def judge(case, outputs, corpus, **kwargs):
        judge_calls.append((case['id'], kwargs['seed']))
        if case['id'] == 'bad':
            error = RuntimeError('judge failure')
            error.usage = {'input_tokens': 11, 'output_tokens': 5}
            error.runtime_ms = 12.3
            error.raw_model_output = {'content': 'Private malformed judge reply'}
            error.private_input = {'source': 'Private canonical text'}
            raise error
        return {'model': kwargs['model'], 'review_type': 'model_judged_silver_not_human',
                'usage': {'input_tokens': 4, 'output_tokens': 3}, 'runtime_ms': 1.2,
                'rubrics': {method: {field: True for field in m.RUBRIC_FIELDS} for method in outputs}}
    cases = [sample(), sample(id='bad')]
    m.run_comparison(cases, SmallCorpus(), runners=runners(calls), judge_runner=judge, generator_model='injected-test')
    assert judge_calls == []
    report = m.run_comparison(cases, SmallCorpus(), runners=runners(calls), judge=True, judge_runner=judge,
                              generator_model='injected-test')
    assert len(judge_calls) == 2 and report['summary']['judge_errors'] == 1
    assert report['summary']['methods']['agent']['model_judged_rates']['facts_correct'] == 0.5
    assert report['judge_model'] == 'vertex_ai/gemini-3.5-flash'
    assert report['summary']['judge_input_tokens'] == 15 and report['summary']['judge_output_tokens'] == 8
    assert report['summary']['judge_runtime_ms'] == 13.5
    assert report['results'][1]['judge_failure']['raw_model_output']['content'] == 'Private malformed judge reply'
    assert 'Private canonical text' not in json.dumps(m.safe_summary(report))
    assert 'small silver suite' in report['limitations']
    assert 'retrieval and repair' in report['limitations']


def test_cli_requires_explicit_dataset_and_live_for_execution():
    m = compare_module()
    with pytest.raises(SystemExit):
        m.parse_args([])
    args = m.parse_args(['--dataset', '/tmp/synthetic.json'])
    assert args.live is False and args.judge is False
    with pytest.raises(SystemExit):
        m.main(['--dataset', '/tmp/synthetic.json'])


def test_generation_model_mismatch_is_counted_as_error():
    m = compare_module()
    report = m.run_comparison([sample()], SmallCorpus(), runners=runners([]), generator_model='different')
    assert report['summary']['methods']['agent']['errors'] == 1
    assert report['summary']['methods']['baseline']['errors'] == 1


def test_safe_summary_never_serializes_an_untyped_status_payload():
    m = compare_module()
    report = m.run_comparison([sample()], SmallCorpus(), runners=runners([]), generator_model='injected-test')
    report['results'][0]['methods']['agent']['output']['status'] = ['PRIVATE SOURCE TEXT']
    safe = m.safe_summary(report)
    assert safe['cases'][0]['methods']['agent']['status'] == 'invalid'
    assert 'PRIVATE SOURCE TEXT' not in json.dumps(safe)


def test_full_pass_pairs_require_all_rubrics_and_valid_generation_with_all_pairs_denominator():
    m = compare_module()
    cases = [sample(id=name, question=name) for name in ('agent-only', 'baseline-only', 'both', 'neither', 'judge-fail', 'bad-generation')]
    def make_runner(method):
        def run(question, corpus, documents=None, completion=None):
            count = 3 if method == 'agent' else 1
            if question == 'bad-generation':
                if method == 'baseline':
                    error = RuntimeError('Generation failed after one attempt.')
                    error.model_calls = count
                    raise error
                return answer(corpus, model_calls=count, citations=[{'source_id': 'tc-1', 'quote': 'fabricated support text'}])
            return answer(corpus, model_calls=count)
        return run
    def judge(case, outputs, corpus, **kwargs):
        if case['id'] == 'judge-fail':
            raise RuntimeError('Judge failed.')
        rubrics = {method: {field: True for field in m.RUBRIC_FIELDS} for method in outputs}
        failures = {'agent-only': {'baseline': 'uncertainty_appropriate'},
                    'baseline-only': {'agent': 'facts_correct'}, 'both': {},
                    'neither': {'agent': 'all_requested_parts_addressed', 'baseline': 'citations_support_claims'},
                    'bad-generation': {}}[case['id']]
        for method, field in failures.items():
            rubrics[method][field] = False
        return {'rubrics': rubrics}
    report = m.run_comparison(cases, SmallCorpus(), runners={method: make_runner(method) for method in ('agent', 'baseline')},
                              generator_model='injected-test', judge=True, judge_runner=judge)
    summary = report['summary']
    assert summary['judged_pairs'] == 6 and summary['completed_judgments'] == 5 and summary['judge_errors'] == 1
    assert summary['full_pass_denominator'] == 6
    assert summary['paired_full_pass_counts'] == {'agent_only': 1, 'baseline_only': 1, 'both': 1, 'neither': 3}
    assert summary['methods']['agent']['model_judged_full_pass_rate'] == 2 / 6
    assert summary['methods']['baseline']['model_judged_full_pass_rate'] == 2 / 6
    assert summary['methods']['agent']['model_calls'] == 18
    assert summary['methods']['baseline']['model_calls'] == 6
    safe = m.safe_summary(report)
    assert safe['cases'][-1]['methods']['agent']['model_judged_full_pass'] is False
    assert safe['cases'][-1]['methods']['baseline']['model_judged_full_pass'] is False


def test_unjudged_report_keeps_new_semantic_metrics_unavailable():
    m = compare_module()
    report = m.run_comparison([sample()], SmallCorpus(), runners=runners([]), generator_model='injected-test')
    assert report['summary']['judged_pairs'] == 0 and report['summary']['completed_judgments'] == 0
    assert report['summary']['full_pass_denominator'] == 0
    assert report['summary']['paired_full_pass_counts'] is None
    assert report['summary']['methods']['agent']['model_judged_full_pass_rate'] is None


def test_judge_receives_same_effective_case_scope_as_generators():
    m, generation_calls, scopes = compare_module(), [], []
    def judge(case, outputs, corpus, **kwargs):
        scopes.append(kwargs['documents'])
        return {'rubrics': {method: {field: True for field in m.RUBRIC_FIELDS} for method in outputs}}
    cases = [sample(documents=['Retrieval Augmented Generation']), sample(id='global-scope')]
    m.run_comparison(cases, SmallCorpus(), runners=runners(generation_calls), documents=['Tool Calling'],
                     generator_model='injected-test', judge=True, judge_runner=judge)
    assert scopes == [['Retrieval Augmented Generation'], ['Tool Calling']]
    assert all(call[3] == scopes[index // 2] for index, call in enumerate(generation_calls))


def test_scoped_valid_partial_can_full_pass_independent_of_unscoped_expected_status():
    m = compare_module()
    def run(question, corpus, documents=None, completion=None):
        result = pointwise_answer(corpus)
        result['plan']['named_documents'] = ['Tool Calling', 'Retrieval Augmented Generation']
        result['plan']['aspects'][1].update(title='Retrieval', question='What does retrieval provide?',
                                          required_documents=['Retrieval Augmented Generation'])
        result['points'][1].update(title='Retrieval', text='The requested retrieval lecture was not selected.',
                                   reason='not_selected', required_documents=['Retrieval Augmented Generation'])
        result['answer'] = 'A harness surrounds a model. The retrieval lecture was not selected.'
        return result
    def judge(case, outputs, corpus, **kwargs):
        return {'rubrics': {method: {field: True for field in m.RUBRIC_FIELDS} for method in outputs}}
    report = m.run_comparison([sample(question='Compare Tool Calling and Retrieval Augmented Generation.')],
                              SmallCorpus(), runners={'agent': run, 'baseline': run}, documents=['Tool Calling'],
                              generator_model='injected-test', judge=True, judge_runner=judge)
    for method in ('agent', 'baseline'):
        metrics = report['results'][0]['methods'][method]['metrics']
        assert metrics['schema_valid'] is True and metrics['status_match'] is False
        assert metrics['deterministic_pass'] is False
        assert report['summary']['methods'][method]['model_judged_full_pass_rate'] == 1.0
    assert report['summary']['paired_full_pass_counts']['both'] == 1
    definition = report['summary']['model_judged_full_pass_definition']
    assert 'independent' in definition and 'status_match' in definition and 'read' in definition


@pytest.mark.parametrize('invalid_guard', ['schema', 'read', 'metadata', 'point_integrity'])
def test_all_true_judgment_cannot_bypass_mechanical_guards(invalid_guard):
    m = compare_module()
    def run(question, corpus, documents=None, completion=None):
        result = answer(corpus)
        if invalid_guard == 'schema':
            result['answer'] = ''
        elif invalid_guard == 'read':
            result['trace'] = result['trace'][:1]
        elif invalid_guard == 'metadata':
            result['citations'][0]['document'] = 'Wrong lecture'
        else:
            result = pointwise_answer(corpus)
            result['points'] = result['points'][:1]
        return result
    def judge(case, outputs, corpus, **kwargs):
        return {'rubrics': {method: {field: True for field in m.RUBRIC_FIELDS} for method in outputs}}
    report = m.run_comparison([sample()], SmallCorpus(), runners={'agent': run, 'baseline': run},
                              generator_model='injected-test', judge=True, judge_runner=judge)
    assert report['summary']['paired_full_pass_counts']['neither'] == 1
    assert report['summary']['methods']['agent']['model_judged_full_pass_rate'] == 0.0
