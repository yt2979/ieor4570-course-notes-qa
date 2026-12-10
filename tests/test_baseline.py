"""The ordinary RAG baseline has one retrieval and no repair opportunity."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace as S

import pytest

from core import Corpus


def baseline_module():
    assert (Path(__file__).resolve().parents[1] / 'baseline.py').exists(), 'One-pass RAG is missing.'
    return importlib.import_module('baseline')


def reply(parts):
    return S(choices=[S(message=S(tool_calls=[S(function=S(
        name='submit_analysis', arguments=json.dumps({'parts': parts}))) ]))],
        usage=S(prompt_tokens=11, completion_tokens=7, prompt_tokens_details=S(cached_tokens=3)))


def part(**changes):
    return {'title': 'Tools', 'question': 'What defines a tool?', 'required_documents': ['Tool Calling'],
            'status': 'supported', 'text': 'A tool defines its name and schema.',
            'citations': [{'source_id': 'S1', 'quote_index': 1}], **changes}


class TrackedCorpus(Corpus):
    def __init__(self):
        super().__init__([
            {'id': 'tool', 'document': 'Tool Calling', 'page': 1,
             'text': 'Tools have a name and a parameter schema.'},
            {'id': 'rag', 'document': 'Retrieval Augmented Generation', 'page': 2,
             'text': 'Retrieval supplies selected knowledge as context.'},
        ], manifest={'corpus_version': 'fixture-version'})
        self.searches, self.reads = [], []

    def search(self, query, documents=None, limit=6, method='hybrid'):
        self.searches.append((query, documents, limit, method))
        return [dict(p) for p in self.passages.values() if documents is None or p['document'] in documents][:limit]

    def read(self, source_id, retrieved):
        self.reads.append(source_id)
        return super().read(source_id, retrieved)


def test_one_full_question_retrieval_reads_every_result_and_generates_once():
    m = baseline_module()
    corpus, calls = TrackedCorpus(), []
    def complete(**kwargs):
        calls.append(kwargs)
        return reply([part()])
    result = m.run_baseline('What defines a tool?', corpus, completion=complete)
    assert corpus.searches == [('What defines a tool?', None, 6, 'hybrid')]
    assert corpus.reads == ['tool', 'rag']
    assert len(calls) == 1
    assert result['model_calls'] == 1
    schema = calls[0]['tools'][0]['function']['parameters']['properties']['parts']['items']
    assert schema['properties']['citations']['items']['properties']['source_id']['enum'] == ['S1', 'S2']
    assert calls[0]['max_tokens'] == 2500
    assert calls[0]['model'] == m.MODEL
    assert calls[0]['vertex_project'] == m.PROJECT
    assert result['status'] == 'answered'
    assert result['points'][0]['aspect_id'] == 'P1'
    assert result['citations'][0]['source_id'] == 'tool'
    assert result['usage'] == {'input_tokens': 11, 'output_tokens': 7, 'cached_input_tokens': 3}
    assert result['corpus_version'] == 'fixture-version' and result['run_id']
    assert [row['name'] for row in result['trace']] == ['search_materials', 'read_passage', 'read_passage', 'submit_analysis']
    payload = json.loads(calls[0]['messages'][-1]['content'])
    assert payload['evidence'][0]['quote_options'][0]['text'] == corpus.passages['tool']['text']


def test_scope_is_passed_and_out_of_scope_citation_cannot_be_repaired():
    m = baseline_module()
    corpus, calls = TrackedCorpus(), []
    def complete(**kwargs):
        calls.append(kwargs)
        return reply([part(citations=[{'source_id': 'rag', 'quote_index': 1}])])
    with pytest.raises(m.BaselineUnavailable) as caught:
        m.run_baseline('Tool definition?', corpus, documents=['Tool Calling'], completion=complete)
    assert corpus.searches[0][1] == ['Tool Calling']
    assert corpus.reads == ['tool']
    assert len(calls) == 1
    assert caught.value.usage['output_tokens'] == 7
    assert 'error' in caught.value.trace[-1]['result']


def test_explicit_named_lecture_cannot_disappear_from_declared_parts():
    m = baseline_module()
    with pytest.raises(m.BaselineUnavailable):
        m.run_baseline('Compare Tool Calling and Retrieval Augmented Generation.', TrackedCorpus(),
                       completion=lambda **kwargs: reply([part()]))


def test_service_failure_is_an_error_with_actual_trace_not_a_fake_refusal():
    m = baseline_module()
    def fail(**kwargs):
        raise RuntimeError('unavailable')
    with pytest.raises(m.BaselineUnavailable) as caught:
        m.run_baseline('What defines a tool?', TrackedCorpus(), completion=fail)
    assert caught.value.run_id
    assert caught.value.model_calls == 1
    assert [row['name'] for row in caught.value.trace][:3] == ['search_materials', 'read_passage', 'read_passage']


def test_baseline_preserves_safe_embedding_failure_details(monkeypatch):
    from embeddings import EmbeddingError
    m, corpus = baseline_module(), TrackedCorpus()
    error = EmbeddingError('secret credential')
    error.code, error.http_status, error.attempts, error.retryable = 'http_error', 429, 3, True
    def fail(*args, **kwargs): raise error
    monkeypatch.setattr(corpus, 'search', fail)
    with pytest.raises(m.BaselineUnavailable) as caught:
        m.run_baseline('What defines a tool?', corpus, completion=lambda **kwargs: reply([part()]))
    result = caught.value.trace[-1]['result']
    assert result.get('service_error') == {'code': 'http_error', 'http_status': 429, 'attempts': 3, 'retryable': True}
    assert 'secret' not in json.dumps(result)
    assert caught.value.model_calls == 0


def test_missing_point_can_return_a_valid_unavailable_answer_without_fabrication():
    m = baseline_module()
    result = m.run_baseline('What is my personal grade?', TrackedCorpus(), completion=lambda **kwargs: reply([
        part(title='Personal grade', question='What is my personal grade?', required_documents=[],
             status='missing', reason='not_found', text='Personal grades are absent from these materials.', citations=[])]))
    assert result['status'] == 'insufficient_information'
    assert result['citations'] == []


def test_excluded_named_lecture_is_an_explicit_missing_part_with_no_scope_leak():
    m = baseline_module()
    corpus = TrackedCorpus()
    result = m.run_baseline('Compare Tool Calling and Retrieval Augmented Generation.', corpus,
                           documents=['Tool Calling'], completion=lambda **kwargs: reply([
        part(), part(title='Retrieval', question='How does retrieval work?',
                     required_documents=['Retrieval Augmented Generation'], status='missing', reason='not_selected',
                     text='The requested retrieval lecture was not selected.', citations=[])]))
    assert result['status'] == 'partial'
    assert corpus.reads == ['tool']
    assert result['points'][1]['reason'] == 'not_selected'
    assert all(citation['document'] == 'Tool Calling' for citation in result['citations'])


def test_invalid_json_retains_raw_generation_and_usage_for_private_failure_artifact():
    m = baseline_module()
    malformed = reply([part()])
    malformed.choices[0].message.tool_calls[0].function.arguments = '{broken model JSON'
    with pytest.raises(m.BaselineUnavailable) as caught:
        m.run_baseline('What defines a tool?', TrackedCorpus(), completion=lambda **kwargs: malformed)
    assert caught.value.raw_model_output['tool_calls'][0]['arguments'] == '{broken model JSON'
    assert caught.value.usage['input_tokens'] == 11
    assert caught.value.model_calls == 1


@pytest.mark.parametrize('failure_stage', ['search', 'read'])
def test_source_failure_before_generation_reports_zero_model_attempts(monkeypatch, failure_stage):
    m, corpus = baseline_module(), TrackedCorpus()
    def fail(*args, **kwargs):
        raise RuntimeError('Canonical source service failed.')
    monkeypatch.setattr(corpus, failure_stage, fail)
    with pytest.raises(m.BaselineUnavailable) as caught:
        m.run_baseline('What defines a tool?', corpus, completion=lambda **kwargs: pytest.fail('Must not generate.'))
    assert caught.value.model_calls == 0


def test_named_lectures_filter_one_full_question_search_and_applied_scope_is_recorded():
    m, corpus, calls = baseline_module(), TrackedCorpus(), []
    question = 'In Tool Calling, what defines a tool?'
    def complete(**kwargs):
        calls.append(kwargs)
        return reply([part()])
    result = m.run_baseline(question, corpus, completion=complete)
    assert corpus.searches == [(question, ['Tool Calling'], 6, 'hybrid')]
    assert corpus.reads == ['tool'] and len(calls) == 1 and result['model_calls'] == 1
    assert result['search_documents'] == ['Tool Calling']
    assert result['trace'][0]['args']['documents'] == ['Tool Calling']
    payload = json.loads(calls[0]['messages'][1]['content'])
    assert payload['search_documents'] == ['Tool Calling']
    protocol = calls[0]['messages'][0]['content'].lower()
    assert 'that part' in protocol and 'union' in protocol


def test_all_named_documents_excluded_searches_empty_intersection_without_scope_expansion():
    m, corpus, calls = baseline_module(), TrackedCorpus(), []
    question = 'In Tool Calling, what defines a tool?'
    def complete(**kwargs):
        calls.append(kwargs)
        return reply([part(status='missing', reason='not_selected', text='Tool Calling was not selected.', citations=[])])
    result = m.run_baseline(question, corpus, documents=['Retrieval Augmented Generation'], completion=complete)
    assert corpus.searches == [(question, [], 6, 'hybrid')]
    assert corpus.reads == [] and len(calls) == 1
    assert result['status'] == 'insufficient_information' and result['search_documents'] == []


def test_long_full_question_reaches_single_search_unchanged():
    m, corpus, calls = baseline_module(), TrackedCorpus(), []
    question = 'Explain Tool Calling: ' + 'name and parameter schema ' * 55
    assert 1000 < len(question) < 3000
    def complete(**kwargs):
        calls.append(kwargs)
        return reply([part()])
    result = m.run_baseline(question, corpus, completion=complete)
    assert corpus.searches == [(question, ['Tool Calling'], 6, 'hybrid')]
    assert len(calls) == 1 and result['model_calls'] == 1


def test_two_named_lectures_are_supported_by_separate_parts_in_one_generation():
    m, corpus, calls = baseline_module(), TrackedCorpus(), []
    question = 'Compare Tool Calling and Retrieval Augmented Generation.'
    def complete(**kwargs):
        calls.append(kwargs)
        return reply([part(), part(title='Retrieval', question='What does retrieval provide?',
                                  required_documents=['Retrieval Augmented Generation'],
                                  text='Retrieval supplies selected knowledge as context.',
                                  citations=[{'source_id': 'S2', 'quote_index': 1}])])
    result = m.run_baseline(question, corpus, completion=complete)
    assert corpus.searches == [(question, ['Tool Calling', 'Retrieval Augmented Generation'], 6, 'hybrid')]
    assert len(calls) == 1 and corpus.reads == ['tool', 'rag']
    assert result['status'] == 'answered'
    assert [point['required_documents'] for point in result['points']] == [['Tool Calling'], ['Retrieval Augmented Generation']]
