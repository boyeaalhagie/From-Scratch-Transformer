import layers
import torch

class RMSNorm(layers.Layer):
    """
    This performs RMS Normalization

    g is the scaling factor from the paper.

    The number of dimensions in g indicate which of the last
    dimensions in x indicate a sample passing through the layer.

    https://arxiv.org/pdf/1910.07467
    """
    def __init__(self, x, gamma):
            layers.Layer.__init__(self, x.output_shape) 

            if not gamma.output_shape == x.output_shape[-len(gamma.output_shape):]:
                assert (
                    gamma.output_shape[0] == 1 
                    and gamma.output_shape[1:] == x.output_shape[-len(gamma.output_shape[1:]):]
                )

            self.x = x
            self.gamma = gamma


    def forward(self):
    # Use actual T instead of hardcoding
        T = self.x.outputs.shape[1]
        gamma = self.gamma.outputs[:, :T, :]  # (1, T, D) to match input
        std = torch.sqrt((self.x.outputs ** 2).sum(axis=-1, keepdims=True) / self.x.outputs.shape[-1])
        self.outputs = self.x.outputs / (std + 1e-9) * gamma


    def backward(self):
        if isinstance(self.grad, int):  # No gradient provided
            return
        # see p. 5. TODO: Complete.
        dJdgamma = (self.x.outputs / (self.std + 1e-9) * self.grad).sum(axis=list(range(0, len(self.x.outputs.shape)-1)), keepdims=True)
        simple = self.grad * self.gamma.outputs / self.std

        dJdx = simple - self.x.outputs * (simple * self.x.outputs).sum(axis=-1, keepdims=True) / (
            self.x.outputs.shape[-1] * self.std**2
        )

        self.gamma.accumulate_grad(dJdgamma)
        self.x.accumulate_grad(dJdx)


