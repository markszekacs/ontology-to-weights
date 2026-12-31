from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from .core import Engine, O2WError, load_source


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def queries(path):
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    value = read_json(path)
    return value if isinstance(value, list) else [value]


def write_json(obj, output=None):
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def parser():
    p = argparse.ArgumentParser(prog="o2w", description="Compile, query and update finite ontologies.")
    p.add_argument("--max-groundings", type=int, default=100_000)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("compile", "query", "patch", "compare"):
        q = sub.add_parser(name)
        q.add_argument("ontology")
        q.add_argument("-o", "--output")
        if name in {"query", "compare"}:
            q.add_argument("queries")
        if name in {"patch", "compare"}:
            q.add_argument("patch")
        if name == "query":
            q.add_argument("--residual", help="Optional calibrated NPZ residual; query rows require hidden feature vectors")
    q = sub.add_parser("fit-residual", help="Calibrate a residual with locally supplied decoder/features")
    q.add_argument("decoder");q.add_argument("training");q.add_argument("output")
    q.add_argument("--epochs", type=int, default=20);q.add_argument("--lr", type=float, default=.1)
    q.add_argument("--batch-size", type=int, default=16);q.add_argument("--seed", type=int, default=180)
    q = sub.add_parser("hf-capture", help="Experimental local final-RMSNorm capture; no download")
    q.add_argument("model");q.add_argument("norm_path");q.add_argument("examples");q.add_argument("decoder_output");q.add_argument("features_output")
    q.add_argument("--device", default="cpu")
    return p


def main(argv=None):
    p=parser()
    a=p.parse_args(argv)
    try:
        if a.command == "fit-residual":
            import numpy as np
            from .residual import Residual
            with np.load(a.training, allow_pickle=False) as d:
                model=Residual.from_decoder(a.decoder,d["counts"])
                losses=model.fit(d["hidden"],d["counts"],d["tokens"],epochs=a.epochs,lr=a.lr,batch_size=a.batch_size,seed=a.seed)
            model.save(a.output)
            write_json({"output":a.output,"initial_loss":losses[0],"final_loss":losses[-1],"calibrated_counts":model.counts.tolist()})
            return 0
        if a.command == "hf-capture":
            import numpy as np
            from .hf import capture
            rows=queries(a.examples)
            h,decoder,tok=capture(a.model,a.norm_path,[r["prompt"] for r in rows],a.device)
            token_ids=[]
            for row in rows:
                ids=tok.encode(str(row["count"]),add_special_tokens=False)
                if len(ids)!=1 or tok.decode(ids).strip()!=str(row["count"]):
                    raise O2WError("Count must correspond to exactly one standalone token")
                token_ids.append(ids[0])
            with open(a.decoder_output,"wb") as f: np.savez_compressed(f,**decoder)
            with open(a.features_output,"wb") as f: np.savez_compressed(f,hidden=h,counts=[r["count"] for r in rows],tokens=token_ids)
            write_json({"examples":len(rows),"argmax_parity":True})
            return 0
        engine=Engine.from_document(load_source(a.ontology),max_groundings=a.max_groundings)
        if a.command == "compile":
            doc=engine.to_document()
            doc["compiled"]={"signature":engine.signature.fingerprint,"fact_module":engine.facts.fingerprint,"rule_module":engine.rules.fingerprint,"snapshot":engine.snapshot,"fact_count":len(engine.facts.facts),"ground_rule_count":len(engine.rules.instances)}
            write_json(doc,a.output)
        elif a.command in {"patch","compare"}:
            patch=read_json(a.patch)
            if set(patch)-{"add","remove","expected_snapshot","rules"}:
                raise O2WError("Unknown patch field")
            edited=engine.patch(add=patch.get("add",[]),remove=patch.get("remove",[]),expected_snapshot=patch.get("expected_snapshot"))
            if "rules" in patch: edited=edited.with_rules(patch["rules"],max_groundings=a.max_groundings)
            if a.command=="patch": write_json(edited.to_document(),a.output)
            else:
                changes=list(engine.compare(edited,queries(a.queries)))
                write_json({"before_snapshot":engine.snapshot,"after_snapshot":edited.snapshot,"facts_unchanged":engine.facts.fingerprint==edited.facts.fingerprint,"rules_unchanged":engine.rules.fingerprint==edited.rules.fingerprint,"changed":sum(r["changed"] for r in changes),"stable":sum(not r["changed"] for r in changes),"queries":changes},a.output)
        else:
            qs=queries(a.queries)
            results=[engine.run(q) for q in qs]
            if a.residual:
                from .residual import Residual
                model=Residual.load(a.residual)
                for q,r in zip(qs,results):
                    if r["op"]!="count" or "hidden" not in q:
                        raise O2WError("Neural residual requires count queries and pre-final-RMSNorm hidden vectors")
                    r["neural_token_id"]=int(model.predict([q["hidden"]],[r["answer"]])[0])
            write_json(results,a.output)
        return 0
    except (O2WError,ValueError,TypeError,KeyError,OSError,ImportError,RuntimeError) as exc:
        print(f"o2w: {exc}",file=sys.stderr)
        return 2
