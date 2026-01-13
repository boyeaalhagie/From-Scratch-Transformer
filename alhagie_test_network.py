import torch
from unittest import TestCase
import torch
import numpy as np
import unittest
from layers import Layer, Input, Linear, ReLU, Regularization, Sum, Softmax
from network import Network

class Alhagie_Network_Tests(TestCase):
    def setUp(self):
        # Parameters (learnable)
        self.w = Layer((2, 3), torch.Tensor([[2, 3, 4], [3, 5, 2]]), True)
        self.b = Layer((1, 3), torch.Tensor([[4, 2, 3]]), True)
        self.m = Layer((3, 2), torch.Tensor([[2, 4], [3, 2], [5, 8]]), True)
        self.c = Layer((1, 2), torch.Tensor([[-185, -250]]), True)

        # Input and target
        self.x = Input((1, 2), torch.Tensor([[3, 2]]))
        self.target = Input((1, 2), torch.Tensor([[0, 1]]))  # One-hot target

        # Network structure
        self.Linear1 = Linear((1, 3), (1, 2), self.x, self.w, self.b)
        self.ReLU = ReLU((1, 3), self.Linear1)
        self.Linear2 = Linear((1, 2), (1, 3), self.ReLU, self.m, self.c)

        # Regularization
        self.Reg1 = Regularization((2, 3), self.w)
        self.Reg2 = Regularization((3, 2), self.m)
        self.SumReg = Sum(self.Reg1, self.Reg2)

        # Softmax loss
        self.Softmax = Softmax(self.Linear2)
        self.Softmax.set_target(self.target)

        # Total loss = Softmax + Reg
        self.TotalLoss = Sum(self.Softmax, self.SumReg)

        # Construct network
        self.network = Network()
        self.network.add_parameter(self.w)
        self.network.add_parameter(self.b)
        self.network.add_parameter(self.m)
        self.network.add_parameter(self.c)
        self.network.set_input(self.x)

        # Add layers in execution order
        self.network.add_layer(self.Linear1)
        self.network.add_layer(self.ReLU)
        self.network.add_layer(self.Linear2)
        self.network.add_layer(self.Reg1)
        self.network.add_layer(self.Reg2)
        self.network.add_layer(self.SumReg)
        self.network.add_layer(self.Softmax)
        self.network.add_layer(self.TotalLoss)

    def test_network(self):
        self.network.forward()

        print("Final loss:", self.network.layers[-1].outputs)
        np.testing.assert_allclose(
            self.network.layers[-1].outputs.numpy(),
            np.array([189.0486]),
            atol=1e-3
        )

        self.network.backward()
        print("Gradient for W (w.grad):")
        print(self.network.parameters[0].grad)

if __name__ == '__main__':
    unittest.main(argv=[''], exit=False)
