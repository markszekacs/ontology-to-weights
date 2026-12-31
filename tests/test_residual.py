import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from o2w.residual import Residual
except ImportError:
    np=None

@unittest.skipIf(np is None,"Install neural extra")
class ResidualTests(unittest.TestCase):
    def test_calibration_and_save_roundtrip(self):
        rng=np.random.default_rng(8)
        h=rng.normal(size=(100,3))
        counts=np.repeat([1,2],50)
        model=Residual(np.zeros((2,3)),[1,2],np.eye(3),np.ones(3))
        head=model.head.copy()
        losses=model.fit(h,counts,counts,epochs=80,lr=.2)
        self.assertLess(losses[-1],losses[0])
        self.assertTrue(np.allclose(model.head,head))
        unseen=rng.normal(size=(30,3))
        self.assertTrue(np.all(model.predict(unseen,[1]*30)==1))
        self.assertTrue(np.all(model.predict(unseen,[2]*30)==2))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.npz";model.save(p)
            self.assertTrue(np.array_equal(Residual.load(p).predict(unseen,[2]*30),model.predict(unseen,[2]*30)))

    def test_unknown_count_and_bad_targets(self):
        m=Residual(np.zeros((1,2)),[1],np.eye(2),np.ones(2))
        with self.assertRaises(ValueError): m.predict([[1,2]],[3])
        with self.assertRaises(ValueError): m.fit([[1,2]],[1],[2])
