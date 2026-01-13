from unittest import TestCase
import layers
import rms_norm
import numpy as np
import torch
import unittest


# With this block, we don't need to set device=DEVICE for every tensor.
# But you will still need to avoid accidentally getting int types instead of floating-point types.
torch.set_default_dtype(torch.float32)
if torch.cuda.is_available():
     torch.set_default_device(0)
     print("Running on the GPU")
else:
     print("Running on the CPU")


class TestRMSNorm(TestCase):
    def setUp(self):
        self.x = layers.Input((2,4), train=True)
        self.x.set(torch.tensor([
                [6,0,0,-8],
                [6,0,0,8]
        ]))
        self.gamma = layers.Input((1,4), train=True)
        self.gamma.set(torch.tensor([[1,2,2,1]],dtype=torch.float64))
        self.norm = rms_norm.RMSNorm(self.x, self.gamma)

    def test_forward(self):
        self.norm.forward()
        output = torch.tensor([[1.2, 0, 0, -1.6],[1.2, 0, 0, 1.6]])
        np.testing.assert_allclose(self.norm.output.cpu(), output.cpu())

    def test_backward(self):
        self.norm.forward()
        self.norm.accumulate_grad(torch.tensor([[7.,7,11,11],[7.,7,11,11]]))
        self.norm.backward()
        # See paper notes: TestLinear.test_backward
        np.testing.assert_allclose(self.x.grad.cpu().numpy(),np.array([[1.952,2.8,4.4,1.464],[-0.16,2.8,4.4,0.12]],
                                                        dtype=np.float64))

        # This adds the gradients of the two samples since the same self.gamma is used for both of them.
        np.testing.assert_allclose(self.gamma.grad.cpu().numpy(),np.array([[16.8,0,0,0]],
                                                        dtype=np.float64))


class TestRMSNormDeepBatch(TestCase):
    def setUp(self):
        self.x = layers.Input((1,1,2,4), train=True)
        self.x.set(torch.tensor([[[
                [6,0,0,-8],
                [6,0,0,8]
        ]]]))
        self.gamma = layers.Input((1,4), train=True)
        self.gamma.set(torch.tensor([[1,2,2,1]],dtype=torch.float64))
        self.norm = rms_norm.RMSNorm(self.x, self.gamma)

    def test_forward(self):
        self.norm.forward()
        output = torch.tensor([[[[1.2, 0, 0, -1.6],[1.2, 0, 0, 1.6]]]])
        np.testing.assert_allclose(self.norm.output.cpu(), output.cpu())

    def test_backward(self):
        self.norm.forward()
        self.norm.accumulate_grad(torch.tensor([[[[7.,7,11,11],[7.,7,11,11]]]]))
        self.norm.backward()
        # See paper notes: TestLinear.test_backward
        np.testing.assert_allclose(self.x.grad.cpu().numpy(),np.array([[[[1.952,2.8,4.4,1.464],[-0.16,2.8,4.4,0.12]]]],
                                                        dtype=np.float64))

        # This adds the gradients of the two samples since the same self.gamma is used for both of them.
        np.testing.assert_allclose(self.gamma.grad.cpu().numpy(),np.array([[16.8,0,0,0]],
                                                        dtype=np.float64))



if __name__ == '__main__':
    unittest.main(argv=[''], exit=False)
