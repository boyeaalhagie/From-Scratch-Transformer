
from numpy import newaxis as np_newaxis
import torch
# TODO: Please be sure to read the comments in the main lab and think about your design before
# you begin to implement this part of the lab.

# Layers in this file are arranged in roughly the order they
# would appear in a network.


class Layer:
    def __init__(self, output_shape, outputs=None, train=False):
        """
        TODO: Add arguments and initialize instance attributes here.
        """
        self.output_shape = output_shape
        self.outputs = outputs
        self.train = train
        self.grad = 0

    def accumulate_grad(self, x):
        """
        Accumulate gradients safely, allowing for broadcast mismatches by expanding to match shape.
        """
        if isinstance(self.grad, int) or self.grad is None:
            self.grad = x.clone()
        else:
            if self.grad.shape != x.shape:
                # Attempt to safely broadcast by expanding
                try:
                    x = x.expand_as(self.grad)
                except RuntimeError:
                    raise RuntimeError(f"Cannot broadcast gradient with shape {x.shape} to {self.grad.shape}")
            self.grad += x



    def clear_grad(self):
        """
        TODO: Add arguments as needed for this method.
        This method should clear grad elements. It should set the grad to the right shape 
        filled with zeros.
        """
        self.grad = torch.zeros_like(self.outputs)


    def step(self, step_size):
        """
        TODO: Add arguments as needed for this method.
        Most tensors do nothing during a step so we simply do nothing in the default case.
        """
        self.outputs -= step_size * self.grad

class Input(Layer):
    def __init__(self, output_shape, outputs, train=False):
        Layer.__init__(self, output_shape, None, train)
        
        if outputs is not None:
            self.outputs = outputs.clone().detach().to(torch.float32)
            self.output_shape = self.outputs.shape  # ✅ dynamically update here!
        else:
            self.outputs = torch.zeros(output_shape, dtype=torch.float32)

        self.grad = torch.zeros_like(self.outputs)


    def set(self,output):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set the output of this input layer.
        :param output: The output to set, as a torch tensor. Raise an error if this output's size
                       would change.
        """
        assert output.shape[-1] == self.output_shape[-1], \
        f"Expected last dim {self.output_shape[-1]}, but got {output.shape[-1]}"
        self.outputs = output
        self.grad = torch.zeros_like(self.outputs)

    def randomize(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set the output of this input layer to random values sampled from the standard normal
        distribution (torch has a nice method to do this). Ensure that the output does not
        change size.
        """
        self.output = torch.randn(self.output_shape)

    def forward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed into it.
        """
        assert self.outputs is not None, print("You need to set the output of the linear layer")
        return self.outputs

    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        This method does nothing as the Input layer should have already received its output
        gradient from the previous layer(s) before this method was called.
        """
        pass

    def step(self, step_size):
        """
        TODO: Add arguments as needed for this method.
        This method should have a precondition that the gradients have already been computed
        for a given batch.

        It should perform one step of stochastic gradient descent, updating the weights of
        this layer's output based on the gradients that were computed and a learning rate.
        """
        self.outputs -= step_size * self.grad

class Linear(Layer):
    def __init__(self, output_shape, input_shape, inputs, weights=None, biases=None, train=False):
        self.inputs = inputs
        self.input_shape = input_shape
        Layer.__init__(self, output_shape, None, train)

        in_features = input_shape[-1]
        out_features = output_shape[-1]

        if weights is None:
            self.weights = Layer((in_features, out_features), torch.randn(in_features, out_features) * 0.01, train=True)
        else:
            self.weights = weights

        if biases is None:
            self.biases = Layer((1, out_features), torch.zeros(1, out_features), train=True)
        else:
            self.biases = biases

    def forward(self):
        B, T = self.inputs.outputs.shape[:2]
        D_in = self.inputs.outputs.shape[-1]
        D_out = self.weights.outputs.shape[1]

        x = self.inputs.outputs.reshape(B * T, D_in)        
        out = x @ self.weights.outputs + self.biases.outputs  
        self.outputs = out.reshape(B, T, D_out)             

    def backward(self):
        if isinstance(self.grad, int):
            return

        # Ensure float dtype
        if self.grad.dtype != torch.float32:
            self.grad = self.grad.float()
        return True

        # Ensure grad is on the same device as inputs     
        B, T, D_in = self.inputs.outputs.shape
        D_out = self.outputs.shape[-1]

        x = self.inputs.outputs.reshape(B * T, D_in)   # (B*T, in_features)
        grad = self.grad.reshape(B * T, D_out)         # (B*T, out_features)

        dJdw = x.T @ grad                              # (in_features, out_features)
        dJdx = grad @ self.weights.outputs.T           # (B*T, in_features)
        dJdb = grad.sum(dim=0, keepdim=True)           # (1, out_features)

        self.weights.accumulate_grad(dJdw)
        self.biases.accumulate_grad(dJdb)
        self.inputs.accumulate_grad(dJdx.reshape(B, T, D_in))  # ✅ Safe reshape



class ReLU(Layer):
    def __init__(self, output_shape, inputs):
        """
        TODO: Accept any arguments specific to this child class.
        """
        Layer.__init__(self, output_shape, None, False) # TODO: Pass along any arguments to the parent's initializer here.
        
        self.inputs = inputs
        
        
    def forward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed into it.
        """
        self.outputs = torch.max(torch.zeros_like(self.inputs.outputs), self.inputs.outputs)

    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: This network's grad attribute should already have been accumulated before calling
        this method.  This method should compute its own internal and input gradients
        and accumulate the input gradients into the previous layer.
        """
        
        self.dj_dw = self.grad * (self.inputs.outputs > 0)
        self.inputs.accumulate_grad(self.dj_dw)


class MSELoss(Layer):
    """
    This is a good loss function for regression problems.

    It implements the MSE norm of the inputs.
    """
    def __init__(self, inputs):
        """
        TODO: Accept any arguments specific to this child class.
        """
        Layer.__init__(self, (1), None, False) # TODO: Pass along any arguments to the parent's initializer here.
        self.inputs = inputs
        
    
    def set_target(self, target):
        self.target = target
        
        
    def forward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed into it.
        """

        self.outputs = torch.mean((self.inputs.outputs - self.target.outputs)**2)

    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: This network's grad attribute should already have been accumulated before calling
        this method.  This method should compute its own internal and input gradients
        and accumulate the input gradients into the previous layer.
        """
        self.grad = self.grad.to(self.inputs.outputs.device) 
        self.dj_do = 2 * (self.inputs.outputs - self.target.outputs) * self.grad
        self.inputs.accumulate_grad(self.dj_do)

class Regularization(Layer):
    def __init__(self, matrix_shape, inputs, lam=1):
        Layer.__init__(self, (1), None, False)
        self.matrix_shape = matrix_shape
        self.inputs = inputs
        self.lam = lam

    def forward(self):
        """
        Compute the L2 regularization loss.
        """
        assert self.inputs.outputs.shape == self.matrix_shape, print('Shape mismatch')
        self.outputs = self.lam * torch.sum(torch.square(self.inputs.outputs))

    def backward(self):
        if isinstance(self.grad, int):
            self.grad = torch.tensor(1.0)

        self.dj_dw = 2 * self.lam * self.inputs.outputs
        self.inputs.accumulate_grad(self.dj_dw * self.grad)



class Softmax(Layer):
    """
    This layer is an unusual layer.  It combines the Softmax activation and the cross-
    entropy loss into a single layer.

    The reason we do this is because of how the backpropagation equations are derived.
    It is actually rather challenging to separate the derivatives of the softmax from
    the derivatives of the cross-entropy loss.

    So this layer simply computes the derivatives for both the softmax and the cross-entropy
    at the same time.

    But at the same time, it has two outputs: The loss, used for backpropagation, and
    the classifications, used at runtime when training the network.

    TODO: Create a self.classifications property that contains the classification output,
    and use self.output for the loss output.

    See https://www.d2l.ai/chapter_linear-networks/softmax-regression.html#loss-function
    in our textbook.

    Another unusual thing about this layer is that it does NOT compute the gradients in y.
    We don't need these gradients for this lab, and usually care about them in real applications,
    but it is an inconsistency from the rest of the lab.
    """
    def __init__(self, inputs):
        Layer.__init__(self, (1), None, False)  # Initialize parent class
        self.inputs = inputs
    
    def set_target(self, target):
        self.target = target
        
    def forward(self):
        """
        Compute the softmax of the inputs.
        """
        assert self.inputs.outputs.shape == self.target.outputs.shape, print('Shape mismatch between input and target')
        epsilon = 1e-8
        m = torch.max(self.inputs.outputs, dim=1, keepdim=True)
        temp = self.inputs.outputs - m.values
        exp_outputs = torch.exp(temp)
        self.classifications = exp_outputs / exp_outputs.sum(dim=1, keepdim=True)
        L = (self.target.outputs * torch.log(self.classifications + epsilon)).sum() / self.classifications.shape[0]
        self.outputs = -L
    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed into it.
        TODO: This network's grad attribute should already have been accumulated before calling
        this method.  This method should compute its own internal and input gradients
        and accumulate the input gradients into the previous layer.
        """
        
        self.dj_dv = self.classifications - self.target.outputs
        self.inputs.accumulate_grad(self.dj_dv)  # Accumulate gradients in the input layer



class Sum(Layer):
    def __init__(self, a, b):
        """
        TODO: Accept any arguments specific to this child class.
        """
        Layer.__init__(self, (1), None, False) # TODO: Pass along any arguments to the parent's initializer here.
        self.a = a
        self.b = b

    def forward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: Set this layer's output based on the outputs of the layers that feed into it.
        """
        
        self.outputs = self.a.outputs + self.b.outputs

    def backward(self):
        """
        TODO: Accept any arguments specific to this method.
        TODO: This network's grad attribute should already have been accumulated before calling
        this method.  This method should compute its own internal and input gradients
        and accumulate the input gradients into the previous layer.
        """
        # Since a and b are only used once accumulate grad for a will always be 1
        self.dj_da = 1
        self.dj_db = 1

        # THis is only needed when an input is used in multiple layers

        grad_shape = self.outputs.shape
        self.a.accumulate_grad(torch.ones(grad_shape, dtype=torch.float32, device=self.outputs.device))
        self.b.accumulate_grad(torch.ones(grad_shape, dtype=torch.float32, device=self.outputs.device))

        


