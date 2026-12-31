import unittest
from pathlib import Path
from o2w import load_source
try:
    from fastapi.testclient import TestClient
    from o2w.api import app
except ImportError:
    TestClient=None

@unittest.skipIf(TestClient is None,"Install api extra")
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.api=TestClient(app)
        self.doc=load_source(Path(__file__).resolve().parents[1]/"examples"/"supply_chain.json")
        self.q={"op":"count","start":"s1","path":["supplies","used_in","ordered_in"]}

    def test_batch_and_edit(self):
        response=self.api.post("/v1/query",json={"ontology":self.doc,"queries":[self.q]})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["results"][0]["answer"],2)
        response=self.api.post("/v1/compare",json={"ontology":self.doc,"queries":[self.q],"patch":{"remove":[["used_in","c1","p2"]]}})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["queries"][0]["after"],1)
        self.assertTrue(response.json()["rules_unchanged"])

    def test_invalid_input(self):
        self.assertEqual(self.api.post("/v1/query",json={}).status_code,422)
        self.assertEqual(self.api.get("/health").json()["status"],"ok")
