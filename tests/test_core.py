import unittest
from collections import Counter
from evaluation.dataset import build
from evaluation.retrieval import Retriever
from evaluation.metrics import evaluate,numeric_close
from evaluation.llm import make_prompt
from run_evaluation import fixture

class TestCore(unittest.TestCase):
    def setUp(self): self.docs,self.cases=build()
    def test_benchmark(self):
        self.assertEqual(len(self.cases),50)
        self.assertEqual(Counter(c["category"] for c in self.cases),{"extraction":15,"calculation":10,"comparison":10,"multi-document":10,"insufficient-evidence":5})
        dev={c["company"] for c in self.cases if c["split"]=="development"}
        hold={c["company"] for c in self.cases if c["split"]=="holdout"}
        self.assertFalse(dev & hold)
    def test_gold(self):
        ids={d["chunk_id"] for d in self.docs}
        self.assertTrue(all(set(c["gold_citations"])<=ids for c in self.cases))
    def test_numeric(self):
        self.assertTrue(numeric_close(10.04,10,"percent"))
        self.assertFalse(numeric_close(10.1,10,"percent"))
        self.assertFalse(numeric_close(True,1,"percent"))
    def test_valid_answer(self):
        c=self.cases[0];p=fixture(c,{"rag":True})
        self.assertTrue(evaluate(c,p,c["gold_citations"],True)["case_pass"])
        p["unit"]="USD billion"
        self.assertFalse(evaluate(c,p,c["gold_citations"],True)["case_pass"])
    def test_bad_citation(self):
        c=self.cases[0];p=fixture(c,{"rag":True})
        p["citations"]=["NONEXISTENT"]
        self.assertFalse(evaluate(c,p,c["gold_citations"],True)["case_pass"])
        self.assertTrue(evaluate(c,p,[],True)["retrieval_recall"]==0)
    def test_refusal(self):
        c=self.cases[9]
        p={"value":None,"unit":None,"period":None,"abstain":True,"citations":[],"explanation":"Not disclosed"}
        self.assertTrue(evaluate(c,p,[],True)["case_pass"])
        p["abstain"]=False
        self.assertFalse(evaluate(c,p,[],True)["case_pass"])
    def test_invalid_response(self):
        self.assertFalse(evaluate(self.cases[0],{},[],True)["valid_output"])
    def test_retrieval(self):
        c=self.cases[0]
        hits=Retriever(self.docs).search(c["question"],4)
        self.assertLessEqual(len(hits),4)
        self.assertTrue(set(c["gold_citations"])<={d["chunk_id"] for d in hits})
    def test_no_rag(self):
        c=self.cases[0];p=fixture(c,{"rag":False})
        m=evaluate(c,p,[],False)
        self.assertIsNone(m["retrieval_recall"])
        self.assertIsNone(m["citation_evidence_coverage"])
        self.assertTrue(m["answer_correct"])
    def test_prompt_has_no_answer_key(self):
        c=self.cases[0]
        prompt=make_prompt(c["question"],[],False)
        self.assertNotIn(str(c["expected_value"]),prompt)

if __name__=="__main__":unittest.main()
