"""Trusted corpus access and deterministic answer-submission checks."""
import json
from pathlib import Path


class Corpus:
    def __init__(self, passages, *, root=None, index_dir=None, embed_query=None, manifest=None):
        from retrieval import HybridRetriever
        if not isinstance(passages,list):
            raise ValueError('Passage corpus must be a list.')
        self.root=Path(root).resolve() if root else None
        self.manifest=manifest or {}
        self.passages={}
        for passage in passages:
            if not isinstance(passage,dict) or not isinstance(passage.get('id'),str):
                raise ValueError('Each passage needs a string source ID.')
            if passage['id'] in self.passages:
                raise ValueError('Duplicate source IDs are not allowed.')
            if not isinstance(passage.get('text'),str) or not isinstance(passage.get('document'),str):
                raise ValueError('Passages need canonical text and a document title.')
            if not isinstance(passage.get('page'),int) or passage['page']<1:
                raise ValueError('Source pages must be positive integers.')
            if self.root:
                self._source_path(passage)
            self.passages[passage['id']]=passage
        self.retriever=HybridRetriever(passages,index_dir=index_dir,embed_query=embed_query)

    @classmethod
    def load(cls,directory,*,enable_dense=True):
        root=Path(directory).resolve()
        passages=json.loads((root/'lectures.json').read_text())
        manifest_path=root/'manifest.json'
        manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        index_dir=root/'index'
        embed_query=None
        if enable_dense and (index_dir/'index.faiss').exists() and (index_dir/'metadata.json').exists():
            from embeddings import VertexEmbeddingClient
            client=VertexEmbeddingClient()
            embed_query=lambda query:client.embed([query],task_type='RETRIEVAL_QUERY')[0]
        return cls(passages,root=root,index_dir=index_dir if index_dir.exists() else None,embed_query=embed_query,manifest=manifest)

    def _source_path(self,passage):
        relative=passage.get('path')
        if not isinstance(relative,str) or Path(relative).is_absolute():
            raise ValueError('Corpus sources need a relative canonical path.')
        target=(self.root/relative).resolve()
        if not target.is_relative_to(self.root/'pages'):
            raise ValueError('Source path must remain inside the canonical course pages directory.')
        return target

    def search(self,query,documents=None,limit=6,method='hybrid'):
        if not isinstance(query,str) or not query.strip() or len(query)>3000:
            raise ValueError('Search query must contain 1-3000 characters.')
        return self.retriever.search(query,documents=documents,limit=limit,method=method)

    def read(self,source_id,retrieved):
        if not isinstance(source_id,str) or source_id not in retrieved or source_id not in self.passages:
            raise ValueError('Read a source_id returned by search_materials in this request.')
        passage=dict(self.passages[source_id])
        if self.root:
            try:
                actual=self._source_path(passage).read_text()
            except OSError:
                raise ValueError('The source file is unavailable. Rebuild the course corpus.') from None
            if actual!=passage['text']:
                raise ValueError('The source changed after indexing. Rebuild before using it as evidence.')
            passage['text']=actual
        return passage

    def status(self):
        return {**self.retriever.status(),'corpus_version':self.manifest.get('corpus_version','unversioned')}


def validate_answer(answer,evidence):
    if not isinstance(answer,dict) or not isinstance(answer.get('status'),str) or answer['status'] not in {'answered','insufficient_information'}:
        raise ValueError('Return status answered or insufficient_information.')
    text=answer.get('answer')
    if not isinstance(text,str) or not text.strip() or len(text)>6000:
        raise ValueError('Answer must contain 1-6000 characters.')
    citations=answer.get('citations')
    if not isinstance(citations,list) or len(citations)>6:
        raise ValueError('Return a citations list with at most six entries.')
    if answer['status']=='insufficient_information':
        return {'status':answer['status'],'answer':text.strip(),'citations':[]}
    if not citations:
        raise ValueError('An answered response needs a supporting citation from a passage you read.')
    checked=[]
    for citation in citations:
        if not isinstance(citation,dict):
            raise ValueError('Each citation needs source_id and an exact quote.')
        source_id=citation.get('source_id')
        quote=citation.get('quote')
        if not isinstance(source_id,str) or source_id not in evidence:
            raise ValueError('Read the source with read_passage before citing its actual source_id.')
        if not isinstance(quote,str) or not 8<=len(quote.strip())<=700:
            raise ValueError('Quote 8-700 characters of exact supporting text.')
        normalized=lambda value:' '.join(value.split()).casefold()
        if normalized(quote) not in normalized(evidence[source_id]['text']):
            raise ValueError('The quote is not in the source. Copy a short exact phrase from read_passage; do not add backslashes or paraphrase it.')
        source=evidence[source_id]
        checked.append({'source_id':source_id,'quote':quote.strip(),'document':source['document'],'page':source['page'],'text':source['text'],'path':source.get('path'),'corpus_version':source.get('corpus_version')})
    return {'status':'answered','answer':text.strip(),'citations':checked}
