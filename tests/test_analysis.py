import pytest
from analysis import make_plan,mentioned_documents,resolve_points,validate_analysis

DOCS=['Tool Calling','Kv Cache','Other Agent Frameworks','Agent Frameworks','Evaluations']
EVIDENCE={
 'tools':{'id':'tools','document':'Tool Calling','page':15,'text':'A tool definition includes a name, description, and parameter schema.'},
 'cache':{'id':'cache','document':'Kv Cache','page':13,'text':'Keep static content first and dynamic content last for prefix caching.'},
}

def plan():
 return make_plan([
  {'title':'Tool definition','question':'What is defined?','required_documents':['Tool Calling']},
  {'title':'Cache behavior','question':'How is a prefix reused?','required_documents':['KV Cache']},
 ],DOCS,['Tool Calling','Kv Cache'])

def points():
 return [
  {'aspect_id':'P1','status':'supported','text':'Tool definitions specify names and parameters.','citations':[{'source_id':'tools','quote':'name, description, and parameter schema'}]},
  {'aspect_id':'P2','status':'supported','text':'Keep the shared static prefix before dynamic content.','citations':[{'source_id':'cache','quote':'Keep static content first and dynamic content last'}]},
 ]

def test_plan_assigns_ids_and_preserves_explicit_lecture_requirements():
 p=plan()
 assert [x['id'] for x in p['aspects']]==['P1','P2']
 assert p['aspects'][1]['required_documents']==['Kv Cache']
 with pytest.raises(ValueError,match='named|required|include'):
  make_plan([{'title':'One','question':'One?','required_documents':['Tool Calling']}],DOCS,['Tool Calling','Kv Cache'])
 with pytest.raises(ValueError):
  make_plan([{'title':'One','question':'One?','required_documents':['nonexistent']}],DOCS)


def test_mentioned_lectures_use_longest_title_and_word_boundaries():
 assert set(mentioned_documents('Use Tool Calling and KV-cache to explain tools.',DOCS))=={'Tool Calling','Kv Cache'}
 assert mentioned_documents('In Other Agent Frameworks, how do runners work?',DOCS)==['Other Agent Frameworks']
 assert mentioned_documents('How does evaluationsomething work?',DOCS)==[]


def test_pointwise_sources_and_status_come_from_validated_parts():
 r=validate_analysis(points(),plan(),EVIDENCE)
 assert r['status']=='answered'
 assert [p['citation_indices'] for p in r['points']]==[[1],[2]]
 assert r['coverage']['supported']==2
 assert r['coverage']['mechanical_only'] is True
 assert r['citations'][1]['page']==13


def test_missing_part_is_visible_and_derives_partial_without_a_fake_citation():
 ps=points();ps[1]={'aspect_id':'P2','status':'missing','text':'Kv Cache was not selected.','reason':'not_selected','citations':[]}
 r=validate_analysis(ps,plan(),{'tools':EVIDENCE['tools']},selected_documents=['Tool Calling'])
 assert r['status']=='partial'
 assert r['coverage']['missing']==1
 assert r['points'][1]['citation_indices']==[]
 with pytest.raises(ValueError,match='select|scope'):
  validate_analysis(ps,plan(),EVIDENCE,selected_documents=DOCS)


def test_all_missing_derives_abstention_and_no_citations():
 ps=[{'aspect_id':p['id'],'status':'missing','text':'No source establishes the requested fact.','reason':'not_found','citations':[]} for p in plan()['aspects']]
 r=validate_analysis(ps,plan(),{})
 assert r['status']=='insufficient_information'
 assert r['citations']==[]


def test_omitted_or_duplicate_part_cannot_be_silently_accepted():
 for invalid in [points()[:1],[points()[0],points()[0]]]:
  with pytest.raises(ValueError):validate_analysis(invalid,plan(),EVIDENCE)


def test_each_supported_part_must_cite_its_declared_lecture():
 ps=points();ps[1]['citations']=ps[0]['citations']
 with pytest.raises(ValueError,match='lecture|document'):
  validate_analysis(ps,plan(),EVIDENCE)


def test_missing_part_cannot_smuggle_background_citations():
 ps=points();ps[1].update(status='missing',reason='not_found')
 with pytest.raises(ValueError):validate_analysis(ps,plan(),EVIDENCE)


def test_flat_citations_are_deduplicated_with_consistent_point_indices():
 p=make_plan([{'title':'A','question':'A?','required_documents':[]},{'title':'B','question':'B?','required_documents':[]}],DOCS)
 ps=[{**points()[0],'aspect_id':f'P{i}'} for i in (1,2)]
 r=validate_analysis(ps,p,EVIDENCE)
 assert len(r['citations'])==1
 assert [x['citation_indices'] for x in r['points']]==[[1],[1]]


def test_selectable_quotes_resolve_handles_and_reject_bad_indices():
 quotes={'tools':[{'quote_index':1,'text':'name, description, and parameter schema'}]}
 p=[{'aspect_id':'P1','status':'supported','text':'Named parameters.','citations':[{'source_id':'S1','quote_index':1}]}]
 r=resolve_points(p,{'S1':'tools'},quotes)
 assert r[0]['citations'][0]['source_id']=='tools'
 assert r[0]['citations'][0]['quote']=='name, description, and parameter schema'
 for index in (True,0,-1,2):
  p[0]['citations'][0]['quote_index']=index
  with pytest.raises(ValueError):resolve_points(p,{'S1':'tools'},quotes)


def test_common_course_acronyms_count_as_named_lectures():
 docs=['Retrieval Augmented Generation','In Context Learning','Model Context Protocol']
 assert set(mentioned_documents('How do RAG and ICL relate?',docs))=={'Retrieval Augmented Generation','In Context Learning'}
 assert mentioned_documents('What does MCP standardize?',docs)==['Model Context Protocol']


def test_inferred_lecture_hint_does_not_become_a_user_requirement():
 p=make_plan([{'title':'Caching','question':'Why keep a prefix stable?','required_documents':['Tool Calling']}],DOCS)
 assert p['aspects'][0]['required_documents']==[]
 assert p['aspects'][0]['search_targets']==['Tool Calling']
 r=validate_analysis([{'aspect_id':'P1','status':'supported','text':'Keep static content first.','citations':[{'source_id':'cache','quote':'Keep static content first'}]}],p,EVIDENCE)
 assert r['status']=='answered'


def test_generic_llm_reference_does_not_require_a_specific_introductory_deck():
 assert mentioned_documents('How does an LLM reuse cached context?',['Large Language Models'])==[]
 assert mentioned_documents('According to Large Language Models, what is attention?',['Large Language Models'])==['Large Language Models']


def test_citation_source_menu_copies_schema_and_keeps_only_read_handles():
 from analysis import citation_source_menu, POINT_SCHEMA
 selected=citation_source_menu(POINT_SCHEMA,['S2','S4'])
 assert selected['properties']['citations']['items']['properties']['source_id']['enum']==['S2','S4']
 assert 'enum' not in POINT_SCHEMA['properties']['citations']['items']['properties']['source_id']
 assert citation_source_menu(POINT_SCHEMA,[])==POINT_SCHEMA
