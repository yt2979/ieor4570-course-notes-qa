import pytest
from core import Corpus, validate_answer

@pytest.fixture
def corpus():
    return Corpus([{'id':'a:p1:c1','document':'Tools','page':1,'text':'A tool schema specifies its name, description, and parameter JSON schema.'},{'id':'b:p2:c1','document':'Retrieval','page':2,'text':'Retrieval augmented generation retrieves relevant passages before generating a grounded answer.'}])

def test_search_retrieves_and_scopes(corpus):
    assert corpus.search('tool parameter schema')[0]['id']=='a:p1:c1'
    assert corpus.search('tool parameter schema', documents=['Retrieval'])==[]

def test_read_requires_retrieved_id(corpus):
    with pytest.raises(ValueError):
        corpus.read('a:p1:c1',set())

def test_unknown_quote_and_citation_are_rejected(corpus):
    evidence={'a:p1:c1': corpus.passages['a:p1:c1']}
    with pytest.raises(ValueError):
        validate_answer({'status':'answered','answer':'Wrong','citations':[{'source_id':'unknown','quote':'fake'}]}, evidence)
    with pytest.raises(ValueError):
        validate_answer({'status':'answered','answer':'Wrong','citations':[{'source_id':'a:p1:c1','quote':'fabricated words'}]}, evidence)

def test_answer_requires_evidence(corpus):
    with pytest.raises(ValueError):
        validate_answer({'status':'answered','answer':'Unsupported','citations':[]},{})

def test_valid_quote_and_abstention(corpus):
    evidence={'a:p1:c1':corpus.passages['a:p1:c1']}
    result=validate_answer({'status':'answered','answer':'A tool schema includes parameter definitions.','citations':[{'source_id':'a:p1:c1','quote':'parameter JSON schema'}]},evidence)
    assert result['citations'][0]['document']=='Tools'
    assert validate_answer({'status':'insufficient_information','answer':'Not in these materials.','citations':[]},{})['status']=='insufficient_information'

def test_load_reads_only_passage_file_and_canonical_text(tmp_path):
    import json
    (tmp_path/'pages').mkdir()
    path=tmp_path/'pages'/'p1.txt'
    path.write_text('Verified text from a real source page.')
    passages=[{'id':'p1','document':'Tools','page':1,'text':path.read_text(),'path':'pages/p1.txt','corpus_version':'v1'}]
    (tmp_path/'lectures.json').write_text(json.dumps(passages))
    (tmp_path/'manifest.json').write_text(json.dumps({'corpus_version':'v1','total_documents':1}))
    loaded=Corpus.load(tmp_path)
    assert loaded.read('p1',{'p1'})['text']==path.read_text()
    path.write_text('The source was replaced after indexing.')
    with pytest.raises(ValueError):
        loaded.read('p1',{'p1'})

def test_canonical_source_path_must_stay_inside_corpus(tmp_path):
    import json
    (tmp_path/'lectures.json').write_text(json.dumps([{'id':'bad','document':'Bad','page':1,'text':'secret','path':'../outside.txt'}]))
    with pytest.raises(ValueError):
        loaded=Corpus.load(tmp_path)
        loaded.read('bad',{'bad'})

def test_citation_id_is_a_scalar_string(corpus):
    with pytest.raises(ValueError):
        validate_answer({'status':'answered','answer':'Bad','citations':[{'source_id':['a:p1:c1'],'quote':'parameter JSON schema'}]},corpus.passages)


def test_full_public_question_length_is_supported_for_one_pass_retrieval(corpus):
    assert corpus.search('tool parameter schema '+('explain '*200))
    with pytest.raises(ValueError):corpus.search('a'*3001)
