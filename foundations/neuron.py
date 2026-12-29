import numpy as np
from numpy.typing import NDArray
import torch


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        # x: 1D input array
        # w: 1D weight array (same length as x)
        # b: scalar bias
        # activation: "sigmoid" or "relu"
        #
        # Pre-activation: z = dot(x, w) + b
        # Sigmoid: σ(z) = 1 / (1 + exp(-z))
        # ReLU: max(0, z)
        # return round(your_answer, 5)
        
        x = torch.tensor(x)
        w = torch.tensor(w)

        z = torch.dot(x, w) + torch.tensor(b)

        if activation.lower().strip()=='sigmoid':
            active_ = 1/(1 + torch.exp(-z))

        elif activation.lower().strip()=='relu':
            # active_ = torch.maximum(torch.tensor(0), z)
            active_ = torch.clamp(z, min=0)

        else:
            raise Exception("Unrecognized activation function")
        
        return torch.round(active_, decimals=5).item()

# Note: Without item(), the output will not be just the number. It'll be a torch tensor that also displays the dtype.
