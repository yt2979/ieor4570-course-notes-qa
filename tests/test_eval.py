"""Evaluation metrics are deterministic checks, not semantic answer grading."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def evaluation_module():
    path = ROOT / 'scripts' / 'evaluate.py'
    assert path.exists(), 'The offline evaluation runner has not been implemented.'
    spec = importlib.util.spec_from_file_location('evaluate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SmallCorpus:
    def __init__(self):
        self.passages = {
            'tc-1': {'id': 'tc-1', 'document': 'Tool Calling', 'page': 7,
                     'text': 'The harness is software surrounding the model.'},
            'tc-2': {'id': 'tc-2', 'document': 'Tool Calling', 'page': 7,
                     'text': 'Another chunk from the same harness page.'},
            'rag-1': {'id': 'rag-1', 'document': 'Retrieval Augmented Generation', 'page': 5,
                      'text': 'Retrieval puts relevant knowledge into the context.'},
        }

    def search(self, question, documents=None, limit=6, method='hybrid'):
        return [p for p in self.passages.values()
                if documents is None or p['document'] in documents][:limit]


def sample(**changes):
    return {'id': 'sample', 'question': 'What is a harness?', 'expected_status': 'answered',
            'gold_evidence': [{'document': 'Tool Calling', 'page': 7}],
            'reference_facts': ['A harness surrounds a model.'],
            'reference_verified': False, 'tags': ['direct'], 'split': 'dev', **changes}


def answer(corpus, **changes):
    passage = corpus.passages['tc-1']
    return {'status': 'answered', 'answer': 'A harness surrounds a model.',
            'citations': [{'source_id': 'tc-1', 'quote': 'software surrounding the model',
                           'document': 'Tool Calling', 'page': 7}],
            'trace': [{'name': 'search_materials', 'args': {'query': 'harness'}, 'result': [passage]},
                      {'name': 'read_passage', 'args': {'source_id': 'tc-1'}, 'result': passage},
                      {'name': 'submit_answer', 'args': {}, 'result': {'status': 'answered'}}],
            'usage': {'input_tokens': 11, 'output_tokens': 7}, 'model': 'injected-test', **changes}


def test_scorer_accepts_source_member_with_exact_quote_and_read():
    m = evaluation_module()
    corpus = SmallCorpus()
    metrics = m.score_result(sample(), answer(corpus), corpus)
    assert metrics['deterministic_pass'] is True
    assert metrics['accepted_citation_precision'] == 1.0
    assert metrics['evidence_recall'] == 1.0
    assert metrics['tool_count'] == 3
    assert metrics['input_tokens'] == 11
    assert metrics['output_tokens'] == 7
    assert 'semantic_accuracy' not in metrics


def test_scorer_rejects_fabricated_source_and_invalid_quote():
    m = evaluation_module()
    corpus = SmallCorpus()
    fake = answer(corpus, citations=[{'source_id': 'invented', 'quote': 'software surrounding the model'}])
    assert m.score_result(sample(), fake, corpus)['accepted_citation_precision'] == 0
    assert m.score_result(sample(), fake, corpus)['deterministic_pass'] is False
    wrong_quote = answer(corpus, citations=[{'source_id': 'tc-1', 'quote': 'The model executes the tool itself.'}])
    metrics = m.score_result(sample(), wrong_quote, corpus)
    assert metrics['quote_membership_all'] is False
    assert metrics['deterministic_pass'] is False


def test_scorer_requires_retrieved_read_and_in_scope_citations():
    m = evaluation_module()
    corpus = SmallCorpus()
    result = answer(corpus)
    result['trace'] = result['trace'][:1]
    assert m.score_result(sample(), result, corpus)['accepted_citation_precision'] == 0
    out_of_scope = m.score_result(sample(), answer(corpus), corpus, documents=['Retrieval Augmented Generation'])
    assert out_of_scope['no_out_of_scope_citations'] is False
    assert out_of_scope['deterministic_pass'] is False
    unsearched = answer(corpus, trace=[])
    assert m.score_result(sample(), unsearched, corpus)['source_membership_all'] is False


def test_wrong_status_and_always_refuse_do_not_pass_answerable_cases():
    m = evaluation_module()
    corpus = SmallCorpus()
    refusal = answer(corpus, status='insufficient_information', answer='No information.', citations=[])
    metrics = m.score_result(sample(), refusal, corpus)
    assert metrics['schema_valid'] is True
    assert metrics['status_match'] is False
    assert metrics['deterministic_pass'] is False
    absent = sample(expected_status='insufficient_information', gold_evidence=[], tags=['absent_fact'])
    assert m.score_result(absent, refusal, corpus)['deterministic_pass'] is True


def test_schema_rejects_empty_answer_and_untyped_citation():
    m = evaluation_module()
    corpus = SmallCorpus()
    assert m.score_result(sample(), answer(corpus, answer=''), corpus)['schema_valid'] is False
    assert m.score_result(sample(), answer(corpus, citations=['tc-1']), corpus)['schema_valid'] is False


def test_page_accounting_unions_all_searches_reads_and_deduplicates_pages():
    m = evaluation_module()
    corpus = SmallCorpus()
    result = answer(corpus)
    result['trace'].insert(1, {'name': 'search_materials', 'args': {'query': 'rag'},
                               'result': [corpus.passages['tc-2'], corpus.passages['rag-1']]})
    case = sample(gold_evidence=[{'document': 'Tool Calling', 'page': 7},
                                 {'document': 'Retrieval Augmented Generation', 'page': 5}])
    metrics = m.score_result(case, result, corpus)
    assert metrics['evidence_recall'] == 1.0
    assert metrics['retrieved_page_count'] == 2
    assert metrics['page_precision'] == 1.0
    assert metrics['mrr'] == 1.0
    assert metrics['ndcg'] == 1.0


def test_evidence_can_match_one_complete_alternative_set():
    m = evaluation_module()
    corpus = SmallCorpus()
    case = sample(gold_evidence=[{'document': 'Retrieval Augmented Generation', 'page': 5}],
                  valid_evidence_sets=[[{'document': 'Tool Calling', 'page': 7}]])
    assert m.score_result(case, answer(corpus), corpus)['evidence_recall'] == 1.0


def test_offline_mode_runs_without_agent_and_reports_answer_metrics_unavailable():
    m = evaluation_module()
    report = m.evaluate_samples([sample()], SmallCorpus(), mode='offline_retrieval')
    assert report['mode'] == 'offline_retrieval'
    assert report['summary']['samples'] == 1
    assert report['summary']['errors'] == 0
    assert report['results'][0]['metrics']['evidence_recall'] == 1.0
    assert report['results'][0]['metrics']['status_match'] is None
    assert report['results'][0]['metrics']['deterministic_pass'] is None
    assert report['summary']['status_match_rate'] is None
    assert report['summary']['input_tokens'] == 0
    assert report['dataset_reference_status'] == 'silver_pending_human_review'


def test_live_errors_remain_in_denominator_and_redact_credentials(monkeypatch):
    m = evaluation_module()
    monkeypatch.setenv('TEST_API_KEY', 'private-test-credential')
    def fail(question, corpus, documents=None, completion=None):
        raise RuntimeError('API_KEY=private-test-credential failed; Bearer abc123')
    report = m.evaluate_samples([sample(), sample(id='second')], SmallCorpus(), mode='live_agent', agent_runner=fail)
    assert report['summary']['samples'] == 2
    assert report['summary']['errors'] == 2
    assert report['summary']['deterministic_pass_rate'] == 0
    assert report['summary']['status_match_rate'] == 0
    assert len(report['results']) == 2
    text = json.dumps(report)
    assert 'private-test-credential' not in text
    assert 'Bearer abc123' not in text
    assert report['results'][0]['error']['type'] == 'RuntimeError'
    assert 'traceback' in report['results'][0]['error']


def test_cli_caps_explicit_live_runs_and_filters_fixed_samples():
    m = evaluation_module()
    with pytest.raises(SystemExit):
        m.parse_args(['--live', '--limit', '25'])
    assert m.parse_args([]).live is False
    cases = [sample(id='one', split='dev'), sample(id='two', split='held_out')]
    assert [s['id'] for s in m.select_samples(cases, 'held_out', 1)] == ['two']


def test_dataset_has_24_silver_cases_and_required_category_coverage():
    m = evaluation_module()
    dataset = m.load_dataset(ROOT / 'evals' / 'dataset.json')
    cases = dataset['samples']
    assert len(cases) == 24
    assert len({s['id'] for s in cases}) == 24
    for tag, minimum in [('direct', 8), ('cross_lecture', 6), ('absent_fact', 4),
                         ('false_premise_or_ambiguity', 3), ('paraphrase', 3)]:
        assert sum(tag in s['tags'] for s in cases) >= minimum
    assert {s['split'] for s in cases} == {'dev'}
    assert all(s['reference_verified'] is False for s in cases)
    assert all(s['gold_evidence'] for s in cases if s['expected_status'] == 'answered')
    assert dataset['reference_status'] == 'silver_pending_human_review'


def test_malformed_live_output_is_counted_as_an_error():
    m = evaluation_module()
    def malformed(question, corpus, documents=None, completion=None):
        return ['invalid response shape']
    report = m.evaluate_samples([sample()], SmallCorpus(), mode='live_agent', agent_runner=malformed)
    assert report['summary']['errors'] == 1
    assert report['summary']['schema_valid_rate'] == 0
    assert report['summary']['deterministic_pass_rate'] == 0


def test_error_trace_also_redacts_credentials(monkeypatch):
    m = evaluation_module()
    monkeypatch.setenv('TEST_API_KEY', 'credential-inside-trace')
    def fail(question, corpus, documents=None, completion=None):
        exc = RuntimeError('failed')
        exc.trace = [{'name': 'search_materials', 'args': {'query': 'credential-inside-trace'},
                      'result': {'error': 'Authorization: Bearer trace-secret'}}]
        raise exc
    report = m.evaluate_samples([sample()], SmallCorpus(), mode='live_agent', agent_runner=fail)
    encoded = json.dumps(report)
    assert 'credential-inside-trace' not in encoded
    assert 'Bearer trace-secret' not in encoded


def test_default_cli_disables_network_backed_dense_embeddings(monkeypatch, tmp_path):
    m = evaluation_module()
    class OfflineCorpus(SmallCorpus):
        @classmethod
        def load(cls, directory, *, enable_dense=True):
            assert enable_dense is False, 'Offline evaluation must never call an embedding API.'
            return cls()
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, 'core', SimpleNamespace(Corpus=OfflineCorpus))
    report = m.main(['--limit', '1', '--output', str(tmp_path / 'report.json')])
    assert report['summary']['errors'] == 0
    assert (tmp_path / 'report.json').exists()


def test_corpus_version_uses_the_ingestion_manifest_when_available():
    m = evaluation_module()
    corpus = SmallCorpus()
    corpus.manifest = {'corpus_version': 'source-version-123'}
    assert m.corpus_version(corpus) == 'source-version-123'


def test_summary_citation_precision_counts_citations_rather_than_samples():
    m = evaluation_module()
    corpus = SmallCorpus()
    def injected(question, corpus, documents=None, completion=None):
        if question == 'valid':
            return answer(corpus)
        return answer(corpus, citations=[{'source_id': 'tc-1', 'quote': 'invented supporting quotation'}] * 4)
    report = m.evaluate_samples([sample(question='valid'), sample(id='bad', question='invalid')], corpus,
                                mode='live_agent', agent_runner=injected)
    assert report['summary']['accepted_citation_precision'] == 0.2


@pytest.mark.parametrize('bad_status', [[], {}])
def test_invalid_status_types_fail_schema_without_crashing(bad_status):
    m = evaluation_module()
    corpus = SmallCorpus()
    metrics = m.score_result(sample(), answer(corpus, status=bad_status), corpus)
    assert metrics['schema_valid'] is False
    assert metrics['deterministic_pass'] is False


def test_live_report_does_not_claim_cli_method_changed_agent_retrieval():
    m = evaluation_module()
    corpus = SmallCorpus()
    def injected(question, corpus, documents=None, completion=None):
        return answer(corpus)
    report = m.evaluate_samples([sample()], corpus, mode='live_agent', agent_runner=injected, method='bm25')
    assert report['requested_retrieval_method'] == 'agent_configured'
    assert report['retrieval_method'] == 'unknown'


def pointwise_answer(corpus, **changes):
    result = answer(corpus)
    result.update({'status': 'partial', 'answer': 'A harness surrounds a model. Personal records are missing.',
                   'plan': {'aspects': [
                       {'id': 'P1', 'title': 'Harness', 'question': 'What is a harness?', 'required_documents': ['Tool Calling']},
                       {'id': 'P2', 'title': 'Personal grade', 'question': 'What is my grade?', 'required_documents': []}],
                            'named_documents': ['Tool Calling']},
                   'points': [
                       {'aspect_id': 'P1', 'title': 'Harness', 'text': 'A harness surrounds a model.',
                        'status': 'supported', 'reason': None, 'citation_indices': [1], 'required_documents': ['Tool Calling']},
                       {'aspect_id': 'P2', 'title': 'Personal grade', 'text': 'Personal records are missing.',
                        'status': 'missing', 'reason': 'not_found', 'citation_indices': [], 'required_documents': []}]})
    result.update(changes)
    return result


def test_partial_status_accepts_supported_and_missing_points_and_reports_declared_coverage():
    m, corpus = evaluation_module(), SmallCorpus()
    metrics = m.score_result(sample(expected_status='partial'), pointwise_answer(corpus), corpus)
    assert metrics['schema_valid'] is True
    assert metrics['deterministic_pass'] is True
    assert metrics['declared_part_coverage'] == 1.0
    assert metrics['supported_part_fraction'] == 0.5
    assert metrics['required_document_coverage'] == 1.0


def test_omitted_point_or_required_document_fails_pointwise_schema():
    m, corpus = evaluation_module(), SmallCorpus()
    result = pointwise_answer(corpus)
    result['points'] = result['points'][:1]
    assert m.score_result(sample(expected_status='partial'), result, corpus)['schema_valid'] is False
    result = pointwise_answer(corpus)
    result['plan']['aspects'][0]['required_documents'] = ['Retrieval Augmented Generation']
    result['points'][0]['required_documents'] = ['Retrieval Augmented Generation']
    metrics = m.score_result(sample(expected_status='partial'), result, corpus)
    assert metrics['required_document_coverage'] == 0.0
    assert metrics['deterministic_pass'] is False


def test_dataset_loader_accepts_partial_reference_cases(tmp_path):
    m = evaluation_module()
    path = tmp_path / 'synthetic.json'
    path.write_text(json.dumps({'samples': [sample(expected_status='partial')]}))
    assert m.load_dataset(path)['samples'][0]['expected_status'] == 'partial'


@pytest.mark.parametrize('change', [
    lambda result: result['plan']['aspects'][0].update(id=[]),
    lambda result: result['points'][1].update(reason={}),
    lambda result: result['citations'][0].update(source_id=[]),
    lambda result: result['plan']['aspects'][0].update(question=''),
    lambda result: result['points'][0].update(reason='not_found'),
])
def test_malformed_nested_pointwise_outputs_fail_without_crashing(change):
    m, corpus = evaluation_module(), SmallCorpus()
    result = pointwise_answer(corpus)
    change(result)
    metrics = m.score_result(sample(expected_status='partial'), result, corpus)
    assert metrics['schema_valid'] is False


@pytest.mark.parametrize('bad_status', [[], {}])
def test_untyped_status_with_empty_citations_is_safe(bad_status):
    m, corpus = evaluation_module(), SmallCorpus()
    assert m.score_result(sample(), answer(corpus, status=bad_status, citations=[]), corpus)['schema_valid'] is False


def test_pointwise_named_lecture_cannot_be_erased_from_actual_question():
    m, corpus = evaluation_module(), SmallCorpus()
    result = pointwise_answer(corpus)
    result['plan']['named_documents'] = []
    result['plan']['aspects'][0]['required_documents'] = []
    result['points'][0]['required_documents'] = []
    metrics = m.score_result(sample(question='Explain Tool Calling.', expected_status='partial'), result, corpus)
    assert metrics['schema_valid'] is False


def test_failed_requests_keep_run_id_and_raw_generation_privately():
    m = evaluation_module()
    def fail(question, corpus, documents=None, completion=None):
        error = RuntimeError('Structured response rejected.')
        error.run_id = 'request-123'
        error.raw_model_output = {'content': 'broken model response'}
        error.usage = {'input_tokens': 3, 'output_tokens': 2}
        raise error
    report = m.evaluate_samples([sample()], SmallCorpus(), mode='live_agent', agent_runner=fail)
    result = report['results'][0]
    assert result['output']['run_id'] == 'request-123'
    assert result['output']['raw_model_output'] == {'content': 'broken model response'}
    assert result['metrics']['output_tokens'] == 2


def test_model_calls_count_successful_and_failed_attempts_in_summary():
    m = evaluation_module()
    def run(question, corpus, documents=None, completion=None):
        if question == 'failed':
            error = RuntimeError('Generation failed after three attempts.')
            error.model_calls = 3
            raise error
        return answer(corpus, model_calls=7)
    report = m.evaluate_samples([sample(), sample(id='failed', question='failed')], SmallCorpus(),
                                mode='live_agent', agent_runner=run)
    assert report['summary']['model_calls'] == 10
    assert [row['metrics']['model_calls'] for row in report['results']] == [7, 3]
    assert report['results'][1]['output']['model_calls'] == 3


@pytest.mark.parametrize('value', [True, -1, 1.5, '3', {}, None])
def test_model_call_metric_ignores_invalid_noninteger_counts(value):
    m, corpus = evaluation_module(), SmallCorpus()
    assert m.score_result(sample(), answer(corpus, model_calls=value), corpus)['model_calls'] == 0


def test_plan_search_targets_are_informational_not_binding_document_requirements():
    from analysis import make_plan
    m, corpus = evaluation_module(), SmallCorpus()
    plan = make_plan([{'title': 'Harness', 'question': 'What is a harness?', 'required_documents': ['Tool Calling']}],
                     ['Tool Calling', 'Retrieval Augmented Generation'])
    assert plan['aspects'][0]['search_targets'] == ['Tool Calling']
    assert plan['aspects'][0]['required_documents'] == []
    output = answer(corpus, plan=plan, points=[{'aspect_id': 'P1', 'title': 'Harness', 'text': 'A harness surrounds a model.',
                                              'status': 'supported', 'reason': None, 'citation_indices': [1],
                                              'required_documents': []}])
    metrics = m.score_result(sample(), output, corpus)
    assert metrics['schema_valid'] is True and metrics['deterministic_pass'] is True
