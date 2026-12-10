"""HTTP boundary for a request-isolated course-document agent."""
from collections import Counter,deque
from pathlib import Path
from threading import BoundedSemaphore,Lock
import time
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from core import Corpus
from agent import run_agent,AgentUnavailable,MODEL

ROOT=Path(__file__).parent
CORPUS=Corpus.load(ROOT/'corpus')
DOCUMENTS=Counter(p['document'] for p in CORPUS.passages.values())
SOURCE_DOCS={doc['title']:doc for doc in CORPUS.manifest['docs']}
PDF_ROOT=ROOT/'corpus'/'pdfs'
MATERIALS={doc['id']:{'path':ROOT/'corpus'/doc['pdf_path'],'filename':doc['filename']}
           for doc in SOURCE_DOCS.values()}
app=FastAPI(title='Course Notes Q&A')
slots=BoundedSemaphore(2)
rate_lock=Lock()
requests=deque()

class Ask(BaseModel):
    question:str=Field(min_length=1,max_length=3000)
    documents:list[str]|None=Field(default=None,max_length=20)

@app.get('/')
def home():
    return FileResponse(ROOT/'static'/'index.html')

@app.get('/health')
def health():
    return {'status':'ok','passages':len(CORPUS.passages),'documents':len(DOCUMENTS),'model':MODEL,'retrieval':CORPUS.status(),'pages':CORPUS.manifest.get('total_pages'),'text_only':True}

@app.get('/api/documents')
def documents():
    return {'documents':[{'name':name,'passages':count,'filename':SOURCE_DOCS[name]['filename'],'pages':SOURCE_DOCS[name]['pages'],'pdf_url':f"/api/materials/{SOURCE_DOCS[name]['id']}.pdf"} for name,count in sorted(DOCUMENTS.items())],'manifest':{'corpus_version':CORPUS.manifest.get('corpus_version'),'total_pages':CORPUS.manifest.get('total_pages'),'total_documents':len(DOCUMENTS)},'retrieval':CORPUS.status()}

@app.get('/api/materials/{document_id}.pdf')
def original_pdf(document_id:str):
    source=MATERIALS.get(document_id)
    if source is None:
        raise HTTPException(404,'Lecture PDF not found.')
    path=Path(source['path']).resolve()
    if not path.is_relative_to(PDF_ROOT.resolve()) or path.suffix.lower()!='.pdf' or not path.is_file():
        raise HTTPException(404,'Lecture PDF not found.')
    return FileResponse(path,media_type='application/pdf',filename=source['filename'],
                        content_disposition_type='inline',headers={'Cache-Control':'private, no-store'})

@app.post('/api/ask')
def ask(request:Ask):
    question=request.question.strip()
    if not question: raise HTTPException(422,'Enter a question containing text.')
    if request.documents is not None and (not request.documents or any(d not in DOCUMENTS for d in request.documents)):
        raise HTTPException(422,'Select at least one available course document.')
    if not slots.acquire(blocking=False): raise HTTPException(429,'Two questions are running. Try again after one finishes.')
    try:
        with rate_lock:
            now=time.monotonic()
            while requests and now-requests[0]>3600: requests.popleft()
            if len(requests)>=120: raise HTTPException(429,'Hourly demo capacity reached. Try again later.')
            requests.append(now)
        start=time.monotonic()
        try:
            result=run_agent(question,CORPUS,documents=request.documents)
        except AgentUnavailable as exc:
            detail={'message':str(exc),'trace':exc.trace,'run_id':exc.run_id,'usage':exc.usage}
            if exc.model_error:detail['model_error']=exc.model_error
            raise HTTPException(503,detail) from None
        result['elapsed_seconds']=round(time.monotonic()-start,2)
        page_numbers={}
        for citation in result['citations']:
            source=SOURCE_DOCS[citation['document']]
            citation['filename']=source['filename']
            citation['pdf_url']=f"/api/materials/{source['id']}.pdf#page={citation['page']}"
            key=(source['id'],citation['page'])
            if key not in page_numbers:page_numbers[key]=len(page_numbers)+1
            citation['reference_number']=page_numbers[key]
        return result
    finally:
        slots.release()
