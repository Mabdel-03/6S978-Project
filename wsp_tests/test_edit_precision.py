import math
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from wsp.edits import add_update,gaussian_control,norm64,stored_delta


@unittest.skipUnless(torch is not None,'Torch precision checks run in the pinned GPU environment.')
class EditPrecisionTests(unittest.TestCase):
    def test_exact_stored_difference_survives_cancellation(self):
        original=torch.tensor([1.0],dtype=torch.float32)
        target=torch.tensor([1e-8],dtype=torch.float32)
        delta=target.double()-original.double()
        self.assertTrue(torch.equal(add_update(original,delta),target))

    def test_norm_retains_small_terms(self):
        value=torch.tensor([10000.0,3.0,4.0,0.0],dtype=torch.float32)
        self.assertAlmostEqual(float(norm64(value)),math.sqrt(100000025.0),places=10)

    def test_control_matches_actual_stored_support_and_norm(self):
        rng=torch.Generator().manual_seed(12)
        original=torch.randn((128,64),generator=rng)*.02
        proposed=torch.randn((128,64),generator=rng)*.003
        proposed[0]=0
        delta=stored_delta(original,proposed)
        control,_=gaussian_control(delta,original,torch.Generator().manual_seed(0))
        actual=add_update(original,control).double()-original.double()
        self.assertTrue(torch.equal(actual!=0,delta!=0))
        self.assertTrue(torch.allclose(norm64(actual),norm64(delta),rtol=1e-6,atol=1e-7))
        again,_=gaussian_control(delta,original,torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(control,again))


if __name__=='__main__':
    unittest.main()
