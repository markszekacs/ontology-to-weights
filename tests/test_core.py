import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from o2w import Engine, O2WError, load_source

ROOT=Path(__file__).resolve().parents[1]
EX=ROOT/"examples"

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.engine=Engine.from_document(load_source(EX/"supply_chain.json"))
        self.q={"op":"count","start":"s1","path":["supplies","used_in","ordered_in"]}

    def test_exact_path_and_inverse(self):
        self.assertEqual(self.engine.run(self.q)["answer"],2)
        q={"op":"select","start":"o2","path":["^ordered_in","^used_in","^supplies"]}
        self.assertEqual(self.engine.run(q)["answer"],["s1","s2"])

    def test_fact_edit_independent_and_historical(self):
        e=self.engine.patch(remove=[["used_in","c1","p2"]])
        self.assertIs(e.rules,self.engine.rules)
        self.assertNotEqual(e.snapshot,self.engine.snapshot)
        self.assertEqual(e.run(self.q)["answer"],1)
        self.assertEqual(self.engine.run(self.q)["answer"],2)
        self.assertTrue(list(self.engine.compare(e,[self.q]))[0]["changed"])

    def test_rule_edit_independent(self):
        e=self.engine.with_rules([])
        self.assertIs(e.facts,self.engine.facts)
        atom={"op":"entails","atom":["depends_on","o2","s1"]}
        self.assertTrue(self.engine.run(atom)["answer"])
        self.assertEqual(e.run(atom)["semantics"],"not_entailed")

    def test_derived_path(self):
        q={"op":"select","start":"o2","path":["depends_on"],"include_derived":True}
        self.assertEqual(self.engine.run(q)["answer"],["s1","s2"])

    def test_invalid_transactions_and_queries(self):
        with self.assertRaises(O2WError): self.engine.patch(remove=[["used_in","c2","p1"]])
        with self.assertRaises(O2WError): self.engine.patch(expected_snapshot="outdated")
        with self.assertRaises(O2WError): self.engine.patch(add=[["used_in","c1","p1"]])
        with self.assertRaises(O2WError): self.engine.run({"op":"count","start":"s1","path":["ordered_in"]})
        with self.assertRaises(O2WError): self.engine.run({"op":"what","start":"s1"})
        with self.assertRaises(O2WError): self.engine.with_rules([{"head":["depends_on","?o","?s"],"body":[]}])
        with self.assertRaises(O2WError): Engine.from_document(load_source(EX/"supply_chain.json"),max_groundings=1)
        self.assertEqual(self.engine.run(self.q)["answer"],2)

    def test_csv_and_dedup(self):
        e=Engine.from_document(load_source(EX/"triples.csv"))
        self.assertEqual(e.run({"op":"select","start":"Ada","path":["knows","knows"]})["answer"],["Sol"])

    def test_roundtrip(self):
        e=Engine.from_document(self.engine.to_document())
        self.assertEqual(self.engine.snapshot,e.snapshot)

    def test_recursive_horn_reference(self):
        # Independent naive set-based saturation on 30 random small directed graphs.
        rng=random.Random(44)
        for _ in range(30):
            names=["a","b","c","d"]
            edges=[(a,b) for a in names for b in names if rng.random()<.3]
            doc={"signature":{"entities":{a:"E" for a in names},"predicates":{"edge":["E","E"],"reach":["E","E"]}},
                 "facts":[["edge",a,b] for a,b in edges],
                 "rules":[{"head":["reach","?a","?b"],"body":[["edge","?a","?b"]]},
                          {"head":["reach","?a","?c"],"body":[["reach","?a","?b"],["edge","?b","?c"]]}]}
            e=Engine.from_document(doc)
            reach=set(edges)
            while True:
                more=reach | {(a,c) for a,b in reach for bb,c in edges if b==bb}
                if more==reach:break
                reach=more
            self.assertEqual({(a,b) for p,a,b in e.closure() if p=="reach"},reach)

    def test_empty_body_and_duplicate_premises(self):
        doc={"signature":{"entities":{"a":"E"},"predicates":{"p":["E"],"q":["E"]}},
             "facts":[],"rules":[{"head":["p","a"],"body":[]},{"head":["q","?x"],"body":[["p","?x"],["p","?x"]]}]}
        e=Engine.from_document(doc)
        self.assertEqual(e.closure(),frozenset({("p","a"),("q","a")}))

    def test_cli_batch_patch_compare(self):
        args=[sys.executable,"-m","o2w"]
        with tempfile.TemporaryDirectory() as d:
            snapshot=Path(d)/"snapshot.json"
            subprocess.run([*args,"patch",str(EX/"supply_chain.json"),str(EX/"patch.json"),"-o",str(snapshot)],check=True)
            out=subprocess.check_output([*args,"query",str(snapshot),str(EX/"queries.jsonl")])
            self.assertEqual(json.loads(out)[0]["answer"],1)
            out=subprocess.check_output([*args,"compare",str(EX/"supply_chain.json"),str(EX/"queries.jsonl"),str(EX/"patch.json")])
            self.assertTrue(json.loads(out)["rules_unchanged"])

if __name__=="__main__": unittest.main()
