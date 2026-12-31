"""Small synthetic feature test. Not the paper's Ministral experiment."""
import tempfile
from pathlib import Path
import numpy as np
from o2w.residual import Residual
from o2w import Engine, load_source

root=Path(__file__).parent
e=Engine.from_document(load_source(root/"supply_chain.json"))
query={"op":"count","start":"s1","path":["supplies","used_in","ordered_in"]}
edited=e.patch(remove=[["used_in","c1","p2"]])
# 3-token toy vocabulary, token IDs 1 and 2 represent the integer values.
rng=np.random.default_rng(180)
h=rng.normal(size=(128,3))
counts=np.repeat([1,2],64)
model=Residual(np.zeros((2,3)),[1,2],np.eye(3),np.ones(3))
loss=model.fit(h,counts,counts,epochs=80,lr=.2)
holdout=rng.normal(size=(32,3))
before=e.run(query)["answer"];after=edited.run(query)["answer"]
print({"loss_first":loss[0],"loss_last":loss[-1],"original_count":before,"edited_count":after,
       "original_neural_accuracy_synthetic":float(np.mean(model.predict(holdout,[before]*len(holdout))==before)),
       "edited_neural_accuracy_synthetic":float(np.mean(model.predict(holdout,[after]*len(holdout))==after))})
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/"residual.npz";model.save(p)
    assert np.array_equal(model.predict(holdout,[after]*len(holdout)),Residual.load(p).predict(holdout,[after]*len(holdout)))
