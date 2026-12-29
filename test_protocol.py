import unittest
import numpy as np
import torch
from loop import Gate, CONFIG, prob, errors, propose, predict
from scene import Bank, observed, features, photo, PHOTO, SPLITS
from edit import restore


class TestProtocol(unittest.TestCase):
    def test_no_leakage(self):
        for i in range(4):
            obs,m,p = observed('train',i)
            self.assertFalse((m&p).any())
            self.assertTrue((obs[m]==0).all())
            f,c = features(obs, m|p, p)
            obs[m|p] = 1234
            f2,c2 = features(obs, m|p, p)
            np.testing.assert_array_equal(f,f2)
            np.testing.assert_array_equal(c,c2)

    def test_split(self):
        ids = [set(range(x,x+CONFIG[k])) for k,x in SPLITS.items()]
        self.assertEqual(len(set.union(*ids)),sum(map(len,ids)))
        self.assertEqual(len(PHOTO),10)

    def test_composite(self):
        im,m=photo(0)
        g=Gate()
        a=restore(im,m,g)
        im[m]=1
        b=restore(im,m,g)
        np.testing.assert_array_equal(a[~m],im[~m])
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.all((a>=0)&(a<=1)))

    def test_proposal_copy_and_equal_start(self):
        b=Bank('train',8)
        g=Gate()
        base=errors(g,b)
        torch.testing.assert_close(predict(g,b),predict('mean',b))
        child=propose(g,b,np.full(b.n,1/b.n),dict(CONFIG, steps=4),104)
        np.testing.assert_array_equal(base,errors(g,b))
        self.assertGreater(np.max(abs(base-errors(child,b))),1e-6)

    def test_probability(self):
        rng=np.random.default_rng(17)
        a,b=np.array([.1,.2,.3]),np.array([.02,.03,.08])
        mem,p=prob(a,b,None,'adaptive',CONFIG,rng)
        self.assertAlmostEqual(p.sum(),1)
        self.assertGreaterEqual(p.min(),CONFIG['exploration']/3)
        _,fixed=prob(a[::-1],b,mem,'fixed',CONFIG,rng)
        _,new=prob(a[::-1],b,mem,'adaptive',CONFIG,rng)
        np.testing.assert_array_equal(p,fixed)
        self.assertFalse(np.allclose(p,new))


if __name__=='__main__':
    unittest.main()
