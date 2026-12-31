"""Optional stateless HTTP API for structured inputs; local development only."""
from fastapi import FastAPI, HTTPException
from .core import Engine, O2WError

app = FastAPI(title="Ontology-to-Weights", version="0.1.0", description="Execute typed finite-ontology queries and compare immutable snapshots.")


def _engine(payload):
    return Engine.from_document(payload["ontology"],max_groundings=100_000)


@app.get("/health")
def health():
    return {"status":"ok","version":"0.1.0"}


@app.post("/v1/query")
def query(payload: dict):
    try:
        engine=_engine(payload)
        qs=payload["queries"]
        if not isinstance(qs,list) or len(qs)>1000:
            raise O2WError("queries must be a list of at most 1,000 objects")
        return {"snapshot":engine.snapshot,"results":[engine.run(q) for q in qs]}
    except (O2WError,TypeError,KeyError,ValueError) as exc:
        raise HTTPException(422,detail=str(exc)) from exc


@app.post("/v1/compare")
def compare(payload: dict):
    try:
        engine=_engine(payload)
        patch=payload["patch"]
        qs=payload["queries"]
        if not isinstance(qs,list) or len(qs)>1000:
            raise O2WError("queries must be a list of at most 1,000 objects")
        if not isinstance(patch,dict) or set(patch)-{"add","remove","expected_snapshot","rules"}:
            raise O2WError("invalid patch fields")
        edited=engine.patch(add=patch.get("add",[]),remove=patch.get("remove",[]),expected_snapshot=patch.get("expected_snapshot"))
        if "rules" in patch: edited=edited.with_rules(patch["rules"])
        changes=list(engine.compare(edited,qs))
        return {"before_snapshot":engine.snapshot,"after_snapshot":edited.snapshot,"facts_unchanged":engine.facts.fingerprint==edited.facts.fingerprint,
            "rules_unchanged":engine.rules.fingerprint==edited.rules.fingerprint,"changed":sum(x["changed"] for x in changes),"stable":sum(not x["changed"] for x in changes),"queries":changes}
    except (O2WError,TypeError,KeyError,ValueError) as exc:
        raise HTTPException(422,detail=str(exc)) from exc
