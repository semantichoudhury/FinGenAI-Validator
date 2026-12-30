"""Transparent lexical RAG baseline: inverse-document-frequency term overlap."""
import math
import re
from collections import Counter

def tokens(text):
    return set(re.findall(r"[a-z0-9]+",text.lower()))

class Retriever:
    def __init__(self, docs):
        self.docs = docs
        self.terms = [tokens(d["text"]) for d in docs]
        self.df = Counter(t for ts in self.terms for t in ts)
    def search(self, question, k=4):
        if k <= 0:
            return []
        q = tokens(question)
        n = len(self.docs)
        def score(ts):
            return sum(math.log((n+1)/(1+self.df[t]))+1 for t in q & ts)
        ranked = sorted(zip(self.docs,self.terms),key=lambda pair:(-score(pair[1]),pair[0]["chunk_id"]))
        return [d for d,ts in ranked if score(ts)>0][:k]

def cosine(a,b):
    if len(a)!=len(b): raise ValueError("Embedding dimensions differ")
    na=math.sqrt(sum(x*x for x in a));nb=math.sqrt(sum(x*x for x in b))
    return sum(x*y for x,y in zip(a,b))/(na*nb) if na and nb else 0.0

def embed_ollama(texts,model,timeout=180):
    import json
    from urllib.request import Request,urlopen
    req=Request("http://127.0.0.1:11434/api/embed",
        data=json.dumps({"model":model,"input":texts}).encode(),
        headers={"Content-Type":"application/json"},method="POST")
    with urlopen(req,timeout=timeout) as f: result=json.load(f)
    vectors=result.get("embeddings",[])
    if len(vectors)!=len(texts) or not vectors or any(not v for v in vectors):
        raise ValueError("Missing or incomplete embeddings")
    return vectors

def fixture_embed(texts):
    """Fake deterministic hashed lexical vectors for offline tests ONLY."""
    import hashlib
    vectors=[]
    for text in texts:
        v=[0.0]*128
        for t in tokens(text):
            v[int(hashlib.sha256(t.encode()).hexdigest(),16)%len(v)]+=1
        vectors.append(v)
    return vectors

class HybridRetriever:
    """Reciprocal rank fusion: lexical + cosine ranking of local semantic embeddings."""
    def __init__(self,docs,embed):
        self.docs=docs;self.lex=Retriever(docs);self.embed=embed
        self.vectors=embed([d["text"] for d in docs])
        if len(self.vectors)!=len(self.docs):raise ValueError("Embedding count mismatch")
    def search(self,question,k=4):
        if k<=0:return []
        q=self.embed([question])[0]
        semantic=sorted(zip(self.docs,self.vectors),key=lambda item:(-cosine(q,item[1]),item[0]["chunk_id"]))
        lexical=self.lex.search(question,len(self.docs));score={}
        for ranked in (lexical,[d for d,v in semantic]):
            for i,d in enumerate(ranked,1):
                cid=d["chunk_id"];score[cid]=score.get(cid,0)+1/(60+i)
        return sorted(self.docs,key=lambda d:(-score.get(d["chunk_id"],0),d["chunk_id"]))[:k]
