import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    a = inputs @ weights + bias
    y = torch.tanh(a)

    d = upstream_gradient * (1 - y **2)
    dlx = d * weights
    dlw = d * inputs
    dlb = d 

    return y, dlx, dlw, d
