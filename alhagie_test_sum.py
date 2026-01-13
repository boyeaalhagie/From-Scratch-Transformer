from unittest import TestCase
import layers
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

class TestSum(TestCase):
    def setUp(self):
        self.a = layers.Input((2,1), torch.tensor([[3],[5]], dtype=torch.float64, device="cuda"), train=True)
        self.b = layers.Input((2,1), torch.tensor([[1],[2]], dtype=torch.float64, device="cuda"), train=True)
        self.sum = layers.Sum(self.a, self.b)

    def test_forward(self):
        self.sum.forward()
        np.testing.assert_allclose(self.sum.outputs.cpu().numpy(), np.array([[4],[7]])) 

    def test_backward(self):
        self.sum.forward()
        self.sum.accumulate_grad(torch.ones(2,1, device="cuda"))  
        self.sum.backward()

        np.testing.assert_allclose(self.a.grad.cpu().numpy(), np.ones((2,1)))
        np.testing.assert_allclose(self.b.grad.cpu().numpy(), np.ones((2,1))) 

    def test_step(self):
        self.sum.forward()
        self.sum.accumulate_grad(torch.ones((2,1), device="cuda"))
        self.sum.backward()
        self.a.step(0.1)  
        self.b.step(0.1)  

        np.testing.assert_allclose(self.a.outputs.cpu().numpy(), np.array([[2.9], [4.9]]))  
        np.testing.assert_allclose(self.b.outputs.cpu().numpy(), np.array([[0.9], [1.9]]))  

if __name__ == '__main__':
    unittest.main(argv=[''], exit=False)
