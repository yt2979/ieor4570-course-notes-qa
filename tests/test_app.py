from fastapi.testclient import TestClient
from app import app
client=TestClient(app)

def test_health_and_material_inventory():
    assert client.get('/health').status_code==200
    docs=client.get('/api/documents').json()['documents']
    assert any(d['name']=='Tool Calling' for d in docs)

def test_empty_question_rejected():
    assert client.post('/api/ask',json={'question':'   '}).status_code==422

def test_unknown_document_rejected():
    assert client.post('/api/ask',json={'question':'What is a tool?','documents':['not-a-document']}).status_code==422


def test_exhausted_model_retry_returns_a_safe_service_error(monkeypatch):
    from types import SimpleNamespace
    from httpx import HTTPStatusError, Request, Response
    import agent
    import app as application

    monkeypatch.setattr(agent, 'time', SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    upstream_request = Request('POST', 'https://example.invalid/model')

    def fail(**kwargs):
        raise HTTPStatusError('private provider response', request=upstream_request,
                              response=Response(503, request=upstream_request))

    def unavailable(question, corpus, documents=None):
        return agent.run_agent(question, corpus, documents=documents, completion=fail)

    monkeypatch.setattr(application, 'run_agent', unavailable)
    response = client.post('/api/ask', json={'question': 'Explain Tool Calling.'})

    assert response.status_code == 503
    assert response.json()['detail']['model_error'] == {
        'code': 'http_error', 'http_status': 503, 'attempts': 2, 'retryable': True,
    }
    assert 'answer service' in response.json()['detail']['message'].lower()
    assert 'private provider response' not in response.text


def test_original_pdf_is_inline_and_allowlisted(monkeypatch,tmp_path):
    import app as application
    payload=b'%PDF-1.4\nOriginal lecture bytes\n%%EOF\n'
    pdf=tmp_path/'tools.pdf';pdf.write_bytes(payload)
    monkeypatch.setattr(application,'PDF_ROOT',tmp_path,raising=False)
    monkeypatch.setattr(application,'MATERIALS',{'tools':{'path':pdf,'filename':'tools.pdf'}},raising=False)
    response=client.get('/api/materials/tools.pdf')
    assert response.status_code==200
    assert response.content==payload
    assert response.headers['content-type']=='application/pdf'
    assert response.headers['content-disposition'].startswith('inline;')
    assert 'no-store' in response.headers['cache-control']
    partial=client.get('/api/materials/tools.pdf',headers={'Range':'bytes=0-3'})
    assert partial.status_code==206
    assert partial.content==b'%PDF'
    assert client.get('/api/materials/unknown.pdf').status_code==404


def test_original_pdf_cannot_escape_allowed_directory(monkeypatch,tmp_path):
    import app as application
    directory=tmp_path/'pdfs';directory.mkdir()
    private=tmp_path/'private.txt';private.write_text('must not be served')
    link=directory/'tools.pdf';link.symlink_to(private)
    monkeypatch.setattr(application,'PDF_ROOT',directory,raising=False)
    monkeypatch.setattr(application,'MATERIALS',{'tools':{'path':link,'filename':'tools.pdf'}},raising=False)
    assert client.get('/api/materials/tools.pdf').status_code==404


def test_citations_expose_original_filename_and_page_link(monkeypatch):
    import app as application
    monkeypatch.setattr(application,'run_agent',lambda *a,**k:{'status':'answered','answer':'A harness executes tools.','citations':[{'document':'Tool Calling','page':7,'quote':'software surrounding the model'}]})
    response=client.post('/api/ask',json={'question':'What is a harness?'})
    assert response.status_code==200
    source=response.json()['citations'][0]
    assert source['filename']=='tool-calling.pdf'
    assert source['pdf_url']=='/api/materials/tool-calling.pdf#page=7'


def test_point_references_use_stable_page_numbers_across_duplicate_quotes(monkeypatch):
    import app as application
    payload={'status':'answered','answer':'Two related points.','points':[
      {'aspect_id':'P1','title':'Tools','status':'supported','text':'Tool definitions.','citation_indices':[1,2]},
      {'aspect_id':'P2','title':'Caching','status':'supported','text':'Stable prefixes.','citation_indices':[3]},
    ],'citations':[
      {'document':'Tool Calling','page':7,'quote':'software surrounding the model'},
      {'document':'Tool Calling','page':7,'quote':'interact with the environment'},
      {'document':'Kv Cache','page':13,'quote':'shared static prefix'},
    ]}
    monkeypatch.setattr(application,'run_agent',lambda *a,**k:payload)
    data=client.post('/api/ask',json={'question':'Compare tools and caching.'}).json()
    assert [c['reference_number'] for c in data['citations']]==[1,1,2]
    assert data['points'][0]['citation_indices']==[1,2]
    assert data['citations'][2]['pdf_url'].endswith('kv-cache.pdf#page=13')
