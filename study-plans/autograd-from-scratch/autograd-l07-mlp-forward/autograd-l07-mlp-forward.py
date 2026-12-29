import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    h = inputs
    outputs = []

    for w, b in zip(weights, biases):
        h = torch.tanh(w @ h + b) 
        outputs.append(h)
        
    return h, outputs
