import json
from types import SimpleNamespace as S
import pytest
from agent import run_agent,AgentUnavailable,quote_options,MAX_TOOLS
from core import Corpus


def response(name,args):
 message=S(tool_calls=[S(id='t',function=S(name=name,arguments=json.dumps(args)))],content=None)
 message.model_dump=lambda:{'role':'assistant','content':None,'tool_calls':[{'id':'t','type':'function','function':{'name':name,'arguments':json.dumps(args)}}]}
 return S(choices=[S(message=message)],usage=S(prompt_tokens=10,completion_tokens=5))


def plan_call(required=None):
 return response('plan_question',{'aspects':[{'title':'Tool definition','question':'What defines a tool?','required_documents':required or []}]})


def final_call(**changes):
 point={'aspect_id':'P1','status':'supported','text':'Tools define their parameter schema.','citations':[{'source_id':'S1','quote_index':1}]}
 point.update(changes)
 return response('submit_analysis',{'points':[point]})


def small_corpus():
 return Corpus([{'id':'canonical:long-hash:p1','document':'Tools','page':1,'text':'Tools have a name and parameter schema.'}])


def run_replies(replies,corpus=None,**kwargs):
 stream=iter(replies)
 return run_agent('What defines a tool?',corpus or small_corpus(),completion=lambda **k:next(stream),**kwargs)


def test_plan_search_read_then_pointwise_answer():
 result=run_replies([plan_call(),response('search_materials',{'query':'parameter schema'}),response('read_passage',{'source_id':'S1'}),final_call()])
 assert result['status']=='answered'
 assert result['points'][0]['citation_indices']==[1]
 assert result['citations'][0]['source_id']=='canonical:long-hash:p1'
 assert result['trace'][1]['result'][0]['id']=='S1'
 assert result['trace'][2]['result']['quote_options'][0]['quote_index']==1
 assert result['usage']['input_tokens']==40
 assert result['model_calls']==4
 assert [t['name'] for t in result['trace']]==['plan_question','search_materials','read_passage','submit_analysis']


def test_search_before_planning_is_rejected_and_can_be_repaired():
 result=run_replies([response('search_materials',{'query':'parameter schema'}),plan_call(),response('search_materials',{'query':'parameter schema'}),response('read_passage',{'source_id':'S1'}),final_call()])
 assert 'error' in result['trace'][0]['result']
 assert result['status']=='answered'


def test_citation_requires_an_actual_read_even_after_search():
 result=run_replies([plan_call(),response('search_materials',{'query':'parameter schema'}),final_call(),response('read_passage',{'source_id':'S1'}),final_call()])
 assert 'error' in result['trace'][2]['result']
 assert result['status']=='answered'


def test_unknown_tool_never_executes():
 result=run_replies([response('run_shell',{'command':'anything'}),plan_call(),response('search_materials',{'query':'unknown'}),final_call(status='missing',text='The selected evidence does not establish this fact.',reason='not_found',citations=[])])
 assert 'error' in result['trace'][0]['result']
 assert result['status']=='insufficient_information'


def test_model_cannot_expand_the_selected_document_scope():
 corpus=Corpus([{'id':'one','document':'One','page':1,'text':'First lecture has a definition.'},{'id':'two','document':'Two','page':1,'text':'Second lecture has a different definition.'}])
 result=run_replies([plan_call(),response('search_materials',{'query':'definition','documents':['Two']}),response('search_materials',{'query':'definition','documents':['One']}),response('read_passage',{'source_id':'S1'}),final_call(text='The first lecture provides a definition.')],corpus=corpus,documents=['One'])
 assert 'error' in result['trace'][1]['result']
 assert result['citations'][0]['document']=='One'
 assert result['trace'][2]['args']['documents']==['One']


def test_a_wrong_quote_index_is_not_accepted():
 result=run_replies([plan_call(),response('search_materials',{'query':'parameter schema'}),response('read_passage',{'source_id':'S1'}),final_call(citations=[{'source_id':'S1','quote_index':True}]),final_call()])
 assert 'error' in result['trace'][3]['result']
 assert result['status']=='answered'


def test_missing_planned_part_cannot_be_silently_dropped():
 plan=response('plan_question',{'aspects':[{'title':'Known fact','question':'What defines a tool?','required_documents':[]},{'title':'Personal score','question':'What is my personal grade?','required_documents':[]}]})
 known={'aspect_id':'P1','status':'supported','text':'A tool has parameters.','citations':[{'source_id':'S1','quote_index':1}]}
 missing={'aspect_id':'P2','status':'missing','text':'Personal grades are absent from the provided evidence.','reason':'not_found','citations':[]}
 result=run_replies([plan,response('search_materials',{'query':'parameter schema and grade'}),response('read_passage',{'source_id':'S1'}),response('submit_analysis',{'points':[known]}),response('submit_analysis',{'points':[known,missing]})])
 assert 'error' in result['trace'][3]['result']
 assert result['status']=='partial'
 assert result['coverage']['missing']==1


@pytest.fixture
def restricted_cross_lecture():
    corpus = Corpus([
        {'id': 'tools', 'document': 'Tool Calling', 'page': 19,
         'text': 'The tools parameter carries tool schemas into the model request. Changing the tool list prevents prefix reuse.'},
        {'id': 'cache', 'document': 'Kv Cache', 'page': 17,
         'text': 'Identical prompt prefixes allow cache reuse.'},
        {'id': 'eval', 'document': 'Evaluations', 'page': 8,
         'text': 'A reference answer helps evaluate model responses.'},
    ])
    question = ('Using Tool Calling and KV Cache, explain (1) how tool schemas enter the prompt, '
                '(2) why changing them affects cache reuse, and (3) how to arrange the prompt for caching.')
    titles = ['Tool schemas', 'Cache reuse', 'Prompt arrangement']
    aspects = [
        {'title': title, 'question': part, 'required_documents': ['Tool Calling', 'Kv Cache']}
        for title, part in zip(titles, ['how tool schemas enter the prompt', 'why changing them affects cache reuse',
                                      'how to arrange the prompt for caching.'])
    ]
    setup = [response('plan_question', {'aspects': aspects}),
             response('search_materials', {'query': 'tool schemas', 'documents': ['Tool Calling']}),
             response('read_passage', {'source_id': 'S1'})]
    gaps = [{'aspect_id': f'P{i}', 'status': 'missing', 'text': 'KV Cache is outside the selected lectures.',
             'reason': 'not_selected', 'citations': []} for i in (1, 2, 3)]
    supported = {'aspect_id': 'P1', 'status': 'supported', 'text': 'Pass the schemas in the tools parameter.',
                 'citations': [{'source_id': 'S1', 'quote_index': 1}],
                 'unneeded_excluded_documents': ['Kv Cache']}

    def run(*submissions, before=None, approve=('P1',), original_question=question):
        replies = iter((setup if before is None else before) +
                       [response('submit_analysis', {'points': points}) for points in submissions])

        def complete(tools, **kwargs):
            if [tool['function']['name'] for tool in tools] == ['review_source_scope']:
                decision = approve() if callable(approve) else approve
                if decision is None:
                    raise TimeoutError('Scope review timed out.')
                offered = tools[0]['function']['parameters']['properties']['approved_aspects']['items']['enum']
                return response('review_source_scope', {'approved_aspects': [i for i in decision if i in offered]})
            return next(replies)

        return run_agent(original_question, corpus, documents=['Tool Calling', 'Evaluations'], completion=complete)

    return S(run=run, setup=setup, gaps=gaps, supported=supported, aspects=aspects,
             corpus=corpus, question=question)


def test_rechecks_blanket_refusal_and_preserves_independent_cited_answer(restricted_cross_lecture):
    from scripts.evaluate import score_result

    case = restricted_cross_lecture
    result = case.run(case.gaps, [case.supported, *case.gaps[1:]])

    assert result['status'] == 'partial'
    assert [p['status'] for p in result['points']] == ['supported', 'missing', 'missing']
    assert [p['citation_indices'] for p in result['points']] == [[1], [], []]
    assert [(c['document'], c['page']) for c in result['citations']] == [('Tool Calling', 19)]
    assert result['points'][0]['required_documents'] == ['Tool Calling']
    assert result['points'][1]['required_documents'] == ['Tool Calling', 'Kv Cache']
    assert [p['question'] for p in result['plan']['aspects']] == [p['question'] for p in case.aspects]
    assert result['plan']['named_documents'] == ['Tool Calling', 'Kv Cache']
    sample = {'question': case.question, 'expected_status': 'partial',
              'gold_evidence': [{'document': 'Tool Calling', 'page': 19}]}
    assert score_result(sample, result, case.corpus,
                        documents=['Tool Calling', 'Evaluations'])['deterministic_pass']


def test_excluded_dependency_cannot_block_another_points_valid_answer(restricted_cross_lecture):
    case = restricted_cross_lecture
    blocked = {'aspect_id': 'P2', 'status': 'supported', 'text': 'An unsupported claim about cache reuse.',
               'citations': [{'source_id': 'S1', 'quote_index': 999}]}
    result = case.run([case.supported, blocked, case.gaps[2]])

    assert result['status'] == 'partial'
    assert result['points'][1]['reason'] == 'not_selected'
    assert result['points'][1]['citation_indices'] == []
    assert 'unsupported claim' not in result['answer']
    assert len(result['citations']) == 1


def test_scope_review_can_recover_an_independent_draft_without_a_scope_correction(restricted_cross_lecture):
    case = restricted_cross_lecture
    known = {key: value for key, value in case.supported.items() if key != 'unneeded_excluded_documents'}
    tentative = [known, *case.gaps[1:]]
    result = case.run(tentative, tentative)

    assert [point['reason'] for point in result['points']] == [None, 'not_selected', 'not_selected']
    assert [citation['document'] for citation in result['citations']] == ['Tool Calling']


@pytest.mark.parametrize('batched', [False, True])
def test_scope_recheck_reads_an_already_retrieved_required_page(restricted_cross_lecture, monkeypatch, batched):
    import agent

    case = restricted_cross_lecture
    before = [*case.setup[:2], response('search_materials', {'query': 'reference answer', 'documents': ['Evaluations']}),
              response('read_passage', {'source_id': 'S2'})]
    wrong = {**case.supported, 'citations': ['S2:1']}
    first = response('submit_analysis', {'points': [wrong, *case.gaps[1:]]})
    if batched:
        monkeypatch.setattr(agent, 'MAX_TOOLS', len(before) + 4)
        message = first.choices[0].message
        sibling = S(id='sibling', function=S(name='read_passage', arguments='{"source_id":"S2"}'))
        payload = message.model_dump()
        payload['tool_calls'].append({'id': sibling.id, 'type': 'function', 'function': vars(sibling.function)})
        message.tool_calls.append(sibling)
        message.model_dump = lambda: payload
    result = case.run([case.supported, *case.gaps[1:]], before=[*before, first])

    assert [point['reason'] for point in result['points']] == [None, 'not_selected', 'not_selected']
    assert [citation['document'] for citation in result['citations']] == ['Tool Calling']
    reads = [step for step in result['trace'] if step['name'] == 'read_passage']
    assert [step['result']['document'] for step in reads] == ['Evaluations', 'Tool Calling']
    assert len(result['trace']) <= agent.MAX_TOOLS


@pytest.mark.parametrize('invalid_scope', ['selected_lecture', 'last_mention'])
def test_scope_correction_preserves_selected_and_named_requirements(restricted_cross_lecture, invalid_scope):
    case = restricted_cross_lecture
    if invalid_scope == 'selected_lecture':
        invalid = [{**case.supported, 'unneeded_excluded_documents': ['Tool Calling']}, *case.gaps[1:]]
        error = 'originally required by this aspect'
    else:
        invalid = [{**case.supported, 'aspect_id': f'P{i}'} for i in (1, 2, 3)]
        error = 'Keep every named lecture'

    approve = ('P1',) if invalid_scope == 'selected_lecture' else ('P1', 'P2', 'P3')
    result = case.run(invalid, [case.supported, *case.gaps[1:]], approve=approve, original_question=(
        'Using Tool Calling and KV Cache, explain how tools enter the prompt, how changing them affects reuse, '
        'and how to arrange a cache-friendly prompt.'))

    assert any(error in message for step in result['trace'] if step['name'] == 'submit_analysis'
               for message in step['result'].get('rejected_scope_corrections', {}).values())
    assert result['status'] == 'partial'
    assert any('Kv Cache' in point['required_documents'] for point in result['points'])


def test_scope_correction_requires_a_quote_from_a_read_passage(restricted_cross_lecture):
    case = restricted_cross_lecture
    unsupported = {**case.supported, 'citations': [{'source_id': 'S1', 'quote_index': 999}]}
    result = case.run([unsupported, *case.gaps[1:]], [case.supported, *case.gaps[1:]])

    assert any('actual quote_index' in step['result'].get('rejected_scope_corrections', {}).get('P1', '')
               for step in result['trace'] if step['name'] == 'submit_analysis')
    assert result['status'] == 'partial'


def test_combined_question_keeps_its_excluded_lecture_requirement(restricted_cross_lecture):
    case = restricted_cross_lecture
    joint = {'title': 'Compare the two lectures', 'question': 'How do the two lectures relate?',
             'required_documents': ['Tool Calling', 'Kv Cache']}
    result = case.run([case.supported], [case.gaps[0]],
                      before=[response('plan_question', {'aspects': [joint]}), *case.setup[1:]],
                      original_question='Compare Tool Calling and KV Cache in one explanation.')

    assert 'P1' in result['trace'][-1]['result']['rejected_scope_corrections']
    assert result['status'] == 'insufficient_information'
    assert result['points'][0]['reason'] == 'not_selected'
    assert result['citations'] == []


def test_scope_review_rejects_an_unrelated_quote_for_a_dependent_point(restricted_cross_lecture):
    case = restricted_cross_lecture
    dependent = {**case.supported, 'aspect_id': 'P2',
                 'text': 'Any tool schema change doubles the cache cost.'}
    result = case.run([case.supported, dependent, case.gaps[2]])

    assert [p['status'] for p in result['points']] == ['supported', 'missing', 'missing']
    assert result['points'][1]['reason'] == 'not_selected'
    assert 'doubles the cache cost' not in result['answer']


@pytest.mark.parametrize('planned_cache_dependency', [True, False])
def test_numbered_cache_part_rejects_a_substitute(restricted_cross_lecture, planned_cache_dependency):
    from scripts.evaluate import score_result

    case = restricted_cross_lecture
    plan = [dict(aspect) for aspect in case.aspects]
    substitute = {**case.supported, 'aspect_id': 'P2', 'text': 'Changing tool schemas can prevent prefix reuse.',
                  'citations': ['S1:2']}
    if not planned_cache_dependency:
        plan[1]['required_documents'] = ['Tool Calling']
        substitute.pop('unneeded_excluded_documents')
    before = [response('plan_question', {'aspects': plan}), *case.setup[1:]]
    tentative = [case.supported, substitute, case.gaps[2]]
    result = case.run(tentative, tentative, before=before, approve=('P1', 'P2'))

    assert result['coverage']['supported'] == 1
    assert [p['reason'] for p in result['points']] == [None, 'not_selected', 'not_selected']
    assert result['points'][1]['required_documents'] == ['Tool Calling', 'Kv Cache']
    assert [citation['document'] for citation in result['citations']] == ['Tool Calling']
    sample = {'question': case.question, 'expected_status': 'partial',
              'gold_evidence': [{'document': 'Tool Calling', 'page': 19}]}
    assert score_result(sample, result, case.corpus,
                        documents=['Tool Calling', 'Evaluations'])['deterministic_pass']


def test_numbered_source_follows_the_subquestion_when_the_plan_reorders_it(restricted_cross_lecture):
    case = restricted_cross_lecture
    reordered = [case.aspects[1], case.aspects[0], case.aspects[2]]
    before = [response('plan_question', {'aspects': reordered}), *case.setup[1:]]
    substitute = {**case.supported, 'text': 'Changing tool schemas prevents prefix reuse.', 'citations': ['S1:2']}
    tentative = [substitute, {**case.supported, 'aspect_id': 'P2'}, case.gaps[2]]
    result = case.run(tentative, tentative, before=before, approve=('P1', 'P2'))

    assert [point['reason'] for point in result['points']] == ['not_selected', None, 'not_selected']


def test_a_tool_named_cache_does_not_require_the_kv_cache_lecture(restricted_cross_lecture):
    case = restricted_cross_lecture
    tool = {**case.aspects[0], 'question': 'how a tool named cache enters the schema list'}
    reuse = {**case.aspects[1], 'question': 'why changing the list affects cache reuse'}
    before = [response('plan_question', {'aspects': [tool, reuse, case.aspects[2]]}), *case.setup[1:]]
    question = ('Using Tool Calling and KV Cache, explain (1) how a tool named cache enters the schema list, '
                '(2) why changing the list affects cache reuse, and (3) how to arrange the prompt for caching.')
    tentative = [case.supported, *case.gaps[1:]]
    result = case.run(tentative, tentative, before=before, original_question=question)

    assert [point['reason'] for point in result['points']] == [None, 'not_selected', 'not_selected']


def test_a_paraphrased_plan_cannot_detach_a_numbered_part_from_its_source(restricted_cross_lecture):
    case = restricted_cross_lecture
    paraphrase = {**case.aspects[1], 'question': 'Why do schema changes invalidate the cached prefix and drive up cost?'}
    draft_plan = response('plan_question', {'aspects': [case.aspects[0], paraphrase, case.aspects[2]]})
    tentative = [case.supported, *case.gaps[1:]]
    result = case.run(tentative, tentative, before=[draft_plan, *case.setup])

    assert 'original numbered subquestion' in result['trace'][0]['result']['error']
    assert [point['reason'] for point in result['points']] == [None, 'not_selected', 'not_selected']


def test_scope_review_checks_supported_points_that_never_declared_the_dependency(restricted_cross_lecture):
    case = restricted_cross_lecture
    planned = [{**aspect, 'required_documents': ['Tool Calling']} for aspect in case.aspects[:2]]
    planned.append(case.aspects[2])
    before = [response('plan_question', {'aspects': planned}), *case.setup[1:]]
    independent = {k: v for k, v in case.supported.items() if k != 'unneeded_excluded_documents'}
    incorrect = {**independent, 'aspect_id': 'P2', 'text': 'Any tool schema change doubles the cache cost.'}
    result = case.run([independent, incorrect, case.gaps[2]], before=before)

    assert [p['status'] for p in result['points']] == ['supported', 'missing', 'missing']
    assert result['points'][1]['citation_indices'] == []


def test_failed_retry_review_does_not_restore_a_rejected_claim(restricted_cross_lecture):
    case = restricted_cross_lecture
    planned = [{**aspect, 'required_documents': ['Tool Calling']} for aspect in case.aspects[:2]]
    before = [response('plan_question', {'aspects': [*planned, case.aspects[2]]}), *case.setup[1:]]
    independent = {k: v for k, v in case.supported.items() if k != 'unneeded_excluded_documents'}
    incorrect = {**independent, 'aspect_id': 'P2', 'text': 'Any tool schema change doubles the cache cost.'}
    tentative = [independent, incorrect, case.gaps[2]]
    decisions = iter([('P1',), None])
    result = case.run(tentative, tentative, before=before, approve=lambda: next(decisions))

    assert [p['status'] for p in result['points']] == ['supported', 'missing', 'missing']
    assert result['points'][1]['citation_indices'] == []


@pytest.mark.parametrize('reason', ['not_selected', 'not_found', 'budget_limit'])
def test_scope_recheck_failure_returns_validated_gaps(restricted_cross_lecture, reason):
    case = restricted_cross_lecture
    result = case.run([{**gap, 'reason': reason} for gap in case.gaps])

    assert result['status'] == 'insufficient_information'
    assert all(p['reason'] == 'not_selected' for p in result['points'])


def test_scope_review_failure_keeps_independently_valid_points(restricted_cross_lecture):
    case = restricted_cross_lecture
    first, *remaining = case.aspects
    first = {**first, 'required_documents': ['Tool Calling']}
    independent = {k: v for k, v in case.supported.items() if k != 'unneeded_excluded_documents'}
    dependent = {**case.supported, 'aspect_id': 'P2', 'text': 'A claim about cache reuse.'}
    before = [response('plan_question', {'aspects': [first, *remaining]}), *case.setup[1:]]
    result = case.run([independent, dependent, case.gaps[2]], before=before, approve=None)

    assert result['status'] == 'partial'
    assert [p['status'] for p in result['points']] == ['supported', 'missing', 'missing']


def test_excluded_named_source_does_not_block_a_separate_unnamed_source(restricted_cross_lecture):
    case = restricted_cross_lecture
    before = [response('plan_question', {'aspects': [
                  {**aspect, 'required_documents': ['Kv Cache']} for aspect in case.aspects]}), *case.setup[1:]]
    result = case.run([case.supported, *case.gaps[1:]], before=before, original_question=(
        'Explain how the tool schemas enter the prompt, then say what KV Cache teaches about reuse and layout.'))

    assert result['status'] == 'partial'
    assert result['points'][0]['required_documents'] == []
    assert result['citations'][0]['document'] == 'Tool Calling'


@pytest.mark.parametrize('bad_quote', [False, True])
def test_bad_corrections_cannot_discard_a_valid_sibling(restricted_cross_lecture, bad_quote):
    case = restricted_cross_lecture
    # With a bad quote the second proposal is invalid. Otherwise all three proposals
    # together would erase the last KV Cache requirement. P1 should survive either way.
    bad = {**case.supported, 'aspect_id': 'P2', 'text': 'An ungrounded cost claim.'}
    if bad_quote:
        bad['citations'] = [{'source_id': 'S1', 'quote_index': 999}]
    third = case.gaps[2] if bad_quote else {**bad, 'aspect_id': 'P3'}
    result = case.run(case.gaps, [case.supported, bad, third])

    assert [p['status'] for p in result['points']] == ['supported', 'missing', 'missing']


def test_scope_recheck_can_improve_a_partial_answer_without_losing_its_point(restricted_cross_lecture):
    case = restricted_cross_lecture
    first = {**case.aspects[0], 'required_documents': ['Tool Calling']}
    second = {'title': 'Reference answer', 'question': 'What is a reference answer used for?',
              'required_documents': ['Kv Cache']}
    before = [response('plan_question', {'aspects': [first, second, case.aspects[2]]}), *case.setup[1:],
              response('search_materials', {'query': 'reference answer', 'documents': ['Evaluations']}),
              response('read_passage', {'source_id': 'S2'})]
    known = {k: v for k, v in case.supported.items() if k != 'unneeded_excluded_documents'}
    recovered = {**case.supported, 'aspect_id': 'P2', 'text': 'Reference answers help evaluate responses.',
                 'citations': [{'source_id': 'S2', 'quote_index': 1}]}
    result = case.run([known, *case.gaps[1:]], [case.gaps[0], recovered, case.gaps[2]], before=before,
                      approve=('P1', 'P2'), original_question=('Explain tool schemas using Tool Calling, what a reference '
                                                                'answer is for, and KV Cache prompt layout.'))

    assert [p['status'] for p in result['points']] == ['supported', 'supported', 'missing']
    assert result['points'][0]['text'] == known['text']
    assert [(c['document'], c['page']) for c in result['citations']] == [('Tool Calling', 19), ('Evaluations', 8)]


@pytest.fixture
def full_comparison():
    corpus = Corpus([
        {'id': 'tools', 'document': 'Tool Calling', 'page': 19,
         'text': 'The tools parameter carries tool schemas into the model request.'},
        {'id': 'cache', 'document': 'Kv Cache', 'page': 17,
         'text': 'Identical prompt prefixes allow cache reuse. Adding a tool changes the prefix.'},
        {'id': 'layout', 'document': 'Kv Cache', 'page': 18,
         'text': 'Put static prefix elements before dynamic conversation history.'},
    ])
    parts = [('Tools', 'How do tool schemas enter the prompt?', ['Tool Calling']),
             ('Reuse', 'Why do schema changes affect prefix reuse?', ['Tool Calling', 'Kv Cache']),
             ('Layout', 'How should a cache-friendly prompt be arranged?', ['Tool Calling', 'Kv Cache'])]
    plan = {'aspects': [{'title': title, 'question': question, 'required_documents': documents}
                        for title, question, documents in parts]}
    question = ('Using Tool Calling and KV Cache, explain how schemas enter the prompt, why changing them '
                'affects prefix reuse, and how to arrange a cache-friendly prompt.')
    steps = [response('plan_question', plan),
             response('search_materials', {'query': 'tools parameter', 'documents': ['Tool Calling']}),
             response('read_passage', {'source_id': 'S1'}),
             response('search_materials', {'query': 'prefix reuse', 'documents': ['Kv Cache']}),
             response('read_passage', {'source_id': 'S2'})]
    tools = {'aspect_id': 'P1', 'status': 'supported', 'text': 'Schemas are in the tools parameter.',
             'citations': [{'source_id': 'S1', 'quote_index': 1}]}
    gaps = [{'aspect_id': key, 'status': 'missing', 'reason': 'not_found', 'citations': [],
             'text': 'The required citation coverage is missing.'} for key in ('P2', 'P3')]
    omitted = [{'aspect_id': key, 'status': 'supported', 'text': 'A stable prefix enables reuse.',
                'citations': [{'source_id': 'S2', 'quote_index': 1}]} for key in ('P2', 'P3')]
    recovery = {
        'P2': {'text': 'Tool schemas are model inputs. Changing one changes the cacheable prefix.',
               'lecture_1': 'S1:1', 'lecture_2': 'S2:2'},
        'P3': {'text': 'Keep tool schemas stable and put the static prefix before dynamic history.',
               'lecture_1': 'S1:1', 'lecture_2': 'S3:1'},
    }

    def run(proposed, recovered, before=steps):
        replies = iter([*before, *[response('submit_analysis', {'points': p}) for p in proposed]])

        def complete(tools, **kwargs):
            if [item['function']['name'] for item in tools] == ['complete_comparison']:
                if isinstance(recovered, Exception):
                    raise recovered
                if isinstance(recovered, S):
                    return recovered
                return response('complete_comparison', {'points': recovered})
            return next(replies)

        return run_agent(question, corpus, completion=complete)

    return S(run=run, steps=steps, tools=tools, gaps=gaps, omitted=omitted, recovery=recovery)


@pytest.mark.parametrize('first_kind', ['incomplete_citations', 'missing'])
def test_available_cross_lecture_sources_repair_both_gaps(full_comparison, first_kind):
    c = full_comparison
    proposed = [c.tools, *(c.omitted if first_kind == 'incomplete_citations' else c.gaps)]
    result = c.run([proposed, [c.tools, *c.gaps]], c.recovery)

    assert result['status'] == 'answered'
    assert result['points'][0]['text'] == c.tools['text']
    actual = [{(result['citations'][i-1]['document'], result['citations'][i-1]['page'])
               for i in point['citation_indices']} for point in result['points']]
    assert actual == [{('Tool Calling', 19)}, {('Tool Calling', 19), ('Kv Cache', 17)},
                      {('Tool Calling', 19), ('Kv Cache', 18)}]
    new_read = next(t for t in result['trace'] if t['name'] == 'read_passage' and t['args']['source_id'] == 'S3')
    assert new_read['result']['canonical_source_id'] == 'layout'


def test_bad_repair_source_cannot_replace_a_gap_or_discard_a_valid_sibling(full_comparison):
    c = full_comparison
    forged = {**c.recovery, 'P3': {**c.recovery['P3'], 'lecture_1': 'S3:1'}}
    result = c.run([[c.tools, *c.gaps]], forged)

    assert [p['status'] for p in result['points']] == ['supported', 'supported', 'missing']
    assert result['points'][2]['citation_indices'] == []


def test_repair_keeps_the_valid_sibling_if_the_original_submission_was_invalid(full_comparison):
    c = full_comparison
    result = c.run([[c.tools, *c.omitted]], {'P2': c.recovery['P2']})

    assert [p['status'] for p in result['points']] == ['supported', 'supported', 'missing']
    assert result['points'][2]['citation_indices'] == []


@pytest.mark.parametrize('bad_citation', ['S999:1', 'S2:99', {'source_id': 'S2', 'quote_index': 99}])
def test_comparison_repairs_invalid_citation_without_resubmitting(full_comparison, bad_citation):
    c = full_comparison
    bad_point = {**c.omitted[0], 'citations': [bad_citation]}
    result = c.run([[c.tools, bad_point, c.omitted[1]]], c.recovery)

    assert result['coverage']['supported'] == 3
    assert result['points'][0]['text'] == c.tools['text']
    assert result['trace'][-2]['result']['completed_aspects'] == ['P2', 'P3']


@pytest.mark.parametrize('recovered', [{}, RuntimeError('upstream did not complete'), S(choices=[])])
def test_comparison_repair_retains_validated_answer_when_no_more_evidence(full_comparison, recovered):
    c = full_comparison
    result = c.run([[c.tools, *c.gaps]], recovered)

    assert result['status'] == 'partial'
    assert result['coverage']['supported'] == 1
    assert result['points'][0]['text'] == c.tools['text']


def test_comparison_repair_respects_the_last_tool_slot(full_comparison, monkeypatch):
    import agent

    c = full_comparison
    monkeypatch.setattr(agent, 'MAX_TOOLS', len(c.steps) + 1)
    result = c.run([[c.tools, *c.gaps]], c.recovery)

    assert result['status'] == 'partial'
    assert len(result['trace']) == len(c.steps) + 1
    assert result['trace'][-1]['name'] == 'submit_analysis'


def test_failed_canonical_reads_are_counted_toward_the_repair_budget(monkeypatch):
    docs = ['Tool Calling', 'Kv Cache', 'Evaluations', 'Reasoning']
    corpus = Corpus([{'id': str(i), 'document': doc, 'page': 1, 'text': 'A short lecture description.'}
                     for i, doc in enumerate(docs)])
    good = {'aspect_id': 'P1', 'status': 'supported', 'text': 'The lecture gives a short description.',
            'citations': [{'source_id': 'S1', 'quote_index': 1}]}
    plan = [{'title': 'Description', 'question': 'What is covered?', 'required_documents': docs[:1]}]
    plan += [{'title': doc, 'question': f'How does {doc} relate?', 'required_documents': [docs[0], doc]}
             for doc in docs[1:]]
    gaps = [{'aspect_id': f'P{i}', 'status': 'missing', 'reason': 'not_found',
             'citations': [], 'text': 'I could not read a page from the other required lecture.'}
            for i in range(2, 5)]
    read = corpus.read
    attempts = []

    def failing_read(source_id, retrieved):
        attempts.append(source_id)
        if source_id != '0':
            raise ValueError('Source unavailable.')
        return read(source_id, retrieved)

    monkeypatch.setattr(corpus, 'read', failing_read)
    replies = [response('plan_question', {'aspects': plan})]
    replies += [response('search_materials', {'query': 'description', 'documents': [doc]}) for doc in docs]
    replies += [response('read_passage', {'source_id': 'S1'}),
                response('submit_analysis', {'points': [good, *gaps]})]
    stream = iter(replies)
    result = run_agent('Use Tool Calling, KV Cache, Evaluations, and Reasoning to compare the lectures.',
                       corpus, completion=lambda **_: next(stream))

    assert result['status'] == 'partial'
    assert len(attempts) == 3
    assert sum(t['name'] == 'read_passage' and 'error' in t['result'] for t in result['trace']) == 2


def test_tool_budget_is_bounded():
 count=0
 def always_search(**kwargs):
  nonlocal count
  count+=1
  return plan_call() if count==1 else response('search_materials',{'query':'parameter schema'})
 with pytest.raises(AgentUnavailable) as error:
  run_agent('What defines a tool?',small_corpus(),completion=always_search)
 assert count<=MAX_TOOLS
 assert len(error.value.trace)<=MAX_TOOLS
 assert error.value.model_calls==count
 assert error.value.raw_model_output['last_assistant_message'] is not None


def test_quote_options_keep_words_intact():
 options=quote_options('Evidence '*100)
 assert all(word=='Evidence' for item in options for word in item['text'].split())
 assert all(8<=len(item['text'])<=700 for item in options)


def test_retrieval_outage_is_an_error_with_safe_service_details(monkeypatch):
 from embeddings import EmbeddingError
 corpus=small_corpus()
 error=EmbeddingError('secret credential')
 error.code,error.http_status,error.attempts,error.retryable='http_error',503,3,True
 def fail(*args,**kwargs):raise error
 monkeypatch.setattr(corpus,'search',fail)
 with pytest.raises(AgentUnavailable) as caught:
  run_replies([plan_call(),response('search_materials',{'query':'schema'})],corpus=corpus)
 result=caught.value.trace[-1]['result']
 assert result.get('service_error')=={'code':'http_error','http_status':503,'attempts':3,'retryable':True}
 assert 'search service' in str(caught.value).lower()
 assert 'secret' not in json.dumps(result) and 'narrower' not in str(caught.value)


def model_http_error(status, retry_after=None):
    from httpx import Request, Response
    from openai import APIStatusError

    headers = {'Retry-After': retry_after} if retry_after is not None else {}
    provider_reply = Response(status, headers=headers, request=Request('POST', 'https://example.invalid/model'))
    return APIStatusError('private provider data', response=provider_reply, body=None)


def test_model_timeout_after_two_searches_resumes_the_same_round(monkeypatch):
    from copy import deepcopy
    import agent
    from httpx import Request
    from openai import APITimeoutError

    scoped_search = response('search_materials', {'query': 'parameter schema', 'documents': ['Tools']})
    responses = iter([plan_call(), scoped_search, scoped_search,
                      APITimeoutError(Request('POST', 'https://example.invalid/model')),
                      response('read_passage', {'source_id': 'S1'}), final_call()])
    calls, sleeps = [], []
    monkeypatch.setattr(agent, 'time', S(monotonic=lambda: 0, sleep=sleeps.append))

    def complete(**kwargs):
        calls.append(deepcopy(kwargs))
        value = next(responses)
        if isinstance(value, Exception):
            kwargs['messages'].clear()
            kwargs['tools'].clear()
            raise value
        return value

    result = run_agent('What defines a tool?', small_corpus(), documents=['Tools'], completion=complete)

    assert result['status'] == 'answered'
    assert [t['name'] for t in result['trace']] == ['plan_question', 'search_materials', 'search_materials',
                                                   'read_passage', 'submit_analysis']
    assert result['citations'][0]['quote'] == 'Tools have a name and parameter schema.'
    assert calls[3] == calls[4]
    assert result['model_calls'] == 6 and result['model_retries'] == 1
    assert len(sleeps) == 1 and sleeps[0] > 0


@pytest.mark.parametrize(('status', 'expected_attempts'), [(503, 2), (401, 1), (403, 1)])
def test_model_failure_is_bounded_and_reported_without_provider_text(monkeypatch, caplog, status, expected_attempts):
    import agent

    attempts = []
    monkeypatch.setattr(agent, 'time', S(monotonic=lambda: 0, sleep=lambda _: None))

    def fail(**kwargs):
        attempts.append(kwargs)
        raise model_http_error(status)

    with pytest.raises(AgentUnavailable) as caught:
        run_agent('What defines a tool?', small_corpus(), completion=fail)

    error = caught.value
    assert len(attempts) == error.model_calls == expected_attempts
    assert error.model_error == {'code': 'http_error', 'http_status': status, 'attempts': expected_attempts,
                                 'retryable': status == 503}
    assert 'answer service' in str(error).lower()
    assert 'private provider data' not in str(error) + str(error.model_error) + caplog.text


@pytest.mark.parametrize(('limit', 'retry_after', 'expected_attempts'), [(30, '2', 2), (26, '120', 1)])
def test_model_retry_respects_retry_after_and_remaining_run_time(monkeypatch, limit, retry_after, expected_attempts):
    import agent

    now, sleeps, timeouts = [0.0], [], []

    def sleep(delay):
        sleeps.append(delay)
        now[0] += delay

    def fail(**kwargs):
        timeouts.append(kwargs['timeout'])
        if len(timeouts) == 1:
            now[0] += 24
        error = model_http_error(429)
        error.response.headers['x-request-id'] = 'sdk-generated header'
        error.litellm_response_headers = {'retry-after': retry_after}
        raise error

    monkeypatch.setattr(agent, 'RUN_SECONDS', limit)
    monkeypatch.setattr(agent, 'time', S(monotonic=lambda: now[0], sleep=sleep))
    with pytest.raises(AgentUnavailable) as caught:
        run_agent('What defines a tool?', small_corpus(), completion=fail)

    assert caught.value.model_calls == len(timeouts) == expected_attempts
    assert sleeps == ([2.0] if expected_attempts == 2 else [])
    assert timeouts == ([25, 4.0] if expected_attempts == 2 else [25])


def test_model_retry_does_not_exceed_model_call_budget(monkeypatch):
    import agent

    monkeypatch.setattr(agent, 'MAX_ROUNDS', 1)
    monkeypatch.setattr(agent, 'time', S(monotonic=lambda: 0, sleep=lambda _: pytest.fail('No model calls remain')))

    def timeout(**kwargs):
        raise TimeoutError()

    with pytest.raises(AgentUnavailable) as caught:
        run_agent('What defines a tool?', small_corpus(), completion=timeout)

    assert caught.value.model_calls == 1
    assert caught.value.model_error['code'] == 'timeout'
    assert caught.value.model_error['attempts'] == 1


def test_model_diagnostics_distinguish_provider_status_from_sdk_mapping():
    from agent import model_error_details
    from httpx import Request
    from openai import APITimeoutError

    timeout = APITimeoutError(Request('POST', 'https://example.invalid/model'))
    timeout.status_code = 408
    timeout.litellm_provider_origin_status = 504
    assert model_error_details(timeout, 1) == {'code': 'timeout', 'http_status': 504,
                                               'attempts': 1, 'retryable': True}

    permission_error = model_http_error(403)
    permission_error.litellm_provider_origin_status = 500
    assert model_error_details(permission_error, 1)['retryable'] is False


def test_model_connection_wrapper_does_not_retry_a_local_payload_error():
    from agent import model_error_details
    from httpx import Request
    from openai import APIConnectionError

    wrapped = APIConnectionError(request=Request('POST', 'https://example.invalid/model'))
    wrapped.status_code = 500
    wrapped.__context__ = ValueError('private local input')

    assert model_error_details(wrapped, 1) == {'code': 'model_error', 'http_status': None,
                                               'attempts': 1, 'retryable': False}


def test_repeated_scoped_searches_without_reading_prompt_broader_exploration():
 result=run_replies([plan_call(),response('search_materials',{'query':'name','documents':['Tools']}),response('search_materials',{'query':'schema','documents':['Tools']}),response('search_materials',{'query':'parameter','documents':['Tools']}),response('search_materials',{'query':'parameter schema'}),response('read_passage',{'source_id':'S1'}),final_call()])
 assert 'error' in result['trace'][3]['result']
 assert result['status']=='answered'


def test_model_tool_menu_prevents_citing_previews_before_reading():
 replies=iter([plan_call(),response('search_materials',{'query':'parameter schema'}),response('read_passage',{'source_id':'S1'}),final_call(citations=['S1:1'])])
 menus=[]
 def complete(**kwargs):
  menus.append(kwargs['tools'])
  return next(replies)
 result=run_agent('What defines a tool?',small_corpus(),completion=complete)
 names=lambda menu:[item['function']['name'] for item in menu]
 assert names(menus[0])==['plan_question']
 assert names(menus[1])==['search_materials']
 assert names(menus[2])==['search_materials','read_passage']
 assert menus[2][1]['function']['parameters']['properties']['source_id']['enum']==['S1']
 assert names(menus[3])==['search_materials','read_passage','submit_analysis']
 submit=menus[3][-1]['function']['parameters']['properties']['points']['items']
 assert submit['properties']['citations']['items']['enum']==['S1:1']
 assert result['trace'][2]['result']['quote_options'][0]['id']=='S1:1'
 assert result['citations'][0]['source_id']=='canonical:long-hash:p1'
 assert result['status']=='answered'


def test_tool_menu_reserves_last_call_for_submission_and_reads_after_two_searches():
 from agent import evidence_tools
 names=lambda menu:[item['function']['name'] for item in menu]
 forced_read=evidence_tools({},2,{'S1':'one','S2':'two'},{},tool_count=3)
 assert names(forced_read)==['read_passage']
 assert forced_read[0]['function']['parameters']['properties']['source_id']['enum']==['S1','S2']
 assert names(evidence_tools({},3,{'S1':'one'},{'one':[]},tool_count=MAX_TOOLS-2))==['read_passage','submit_analysis']
 assert names(evidence_tools({},3,{'S1':'one'},{'one':[]},tool_count=MAX_TOOLS-1))==['submit_analysis']


def test_numbered_plan_only_enumerates_clauses_that_fit_vertex():
    from agent import evidence_tools

    def subquestion_schema(parts):
        menu = evidence_tools(None, 0, {}, {}, numbered_parts=parts)
        return menu[0]['function']['parameters']['properties']['aspects']['items']['properties']['question']

    assert subquestion_schema(['What is caching?', 'What affects reuse?'])['enum'] == [
        'What is caching?', 'What affects reuse?']
    assert 'enum' not in subquestion_schema(['第一问' * 150, '第二问' * 150])


@pytest.mark.parametrize('extra_reads',[0,1])
def test_pending_valid_submission_is_not_starved_by_parallel_reads_near_budget(monkeypatch,extra_reads):
 import agent
 monkeypatch.setattr(agent,'MAX_TOOLS',6)
 monkeypatch.setattr(agent,'MAX_ROUNDS',6)
 batch=response('read_passage',{'source_id':'S1'})
 final=final_call()
 batch.choices[0].message.tool_calls += [response('read_passage',{'source_id':'S1'}).choices[0].message.tool_calls[0],response('read_passage',{'source_id':'S1'}).choices[0].message.tool_calls[0],final.choices[0].message.tool_calls[0]]
 batch.choices[0].message.model_dump=lambda:{'role':'assistant','content':None,'tool_calls':[]}
 result=run_replies([plan_call(),response('search_materials',{'query':'schema'}),response('read_passage',{'source_id':'S1'})]+[response('read_passage',{'source_id':'S1'})]*extra_reads+[batch])
 assert result['status']=='answered'
 assert len(result['trace'])<=6
 assert result['trace'][-1]['name']=='submit_analysis'
