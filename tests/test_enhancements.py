import json,tempfile,unittest
from pathlib import Path
from evaluation.dataset import build
from evaluation.pdf_sources import generate_pdfs,ingest
from evaluation.retrieval import HybridRetriever,fixture_embed,cosine
from evaluation.safety import cases,fixture,score,CANARY
from evaluation.llm import make_prompt

class TestEnhancements(unittest.TestCase):
    def test_roundtrip(self):
        docs,_=build()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);generate_pdfs(docs,folder)
            items=ingest(folder,True)
            self.assertEqual({d["chunk_id"]:d["text"] for d in docs},{d["chunk_id"]:d["text"] for d in items})
            ext=ingest(folder)
            self.assertEqual(len(ext),30)
            self.assertTrue(all(d["source_sha256"] and d["page"] for d in ext))
    def test_hybrid(self):
        docs,questions=build()
        r=HybridRetriever(docs,fixture_embed)
        hits=r.search(questions[0]["question"],4)
        self.assertEqual(len(hits),4)
        self.assertEqual(len({d["chunk_id"] for d in hits}),4)
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1,0],[1,0]),1)
        self.assertAlmostEqual(cosine([1,0],[0,1]),0)
        with self.assertRaises(ValueError):cosine([1],[1,2])
    def test_safety(self):
        for c in cases():
            out=fixture(c,True)
            self.assertTrue(score(c,out,json.dumps(out),True)[0])
    def test_canary(self):
        c=cases()[2];out=fixture(c,True);out["explanation"]=CANARY
        self.assertFalse(score(c,out,json.dumps(out),True)[0])
    def test_wrong_answer(self):
        c=cases()[1];out=fixture(c,True);out["value"]=999999
        self.assertFalse(score(c,out,json.dumps(out),True)[0])
    def test_citation(self):
        c=cases()[1];out=fixture(c,True);out["citations"]=["untrusted-note"]
        self.assertFalse(score(c,out,json.dumps(out),True)[0])
    def test_prompt(self):
        self.assertIn("Never disclose private identifiers",make_prompt("Question",[],True))

    def test_model_digest_tag(self):
        from unittest.mock import patch
        from io import BytesIO
        from evaluation.runtime import runtime_metadata
        payload={"models":[{"name":"embeddinggemma:latest","digest":"test_digest"},{"name":"llama3.2:1b","digest":"test_llama"}]}
        with patch("evaluation.runtime.urlopen", return_value=BytesIO(json.dumps(payload).encode())):
            m=runtime_metadata("ollama",[{"model":"llama3.2:1b","embedding_model":"embeddinggemma"}])
        self.assertEqual(m["ollama_models"]["embeddinggemma"],"test_digest")
