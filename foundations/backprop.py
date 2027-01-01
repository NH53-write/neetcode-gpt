import numpy as np
from numpy.typing import NDArray
from typing import Tuple
import torch


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str='sigmoid') -> float:
        
        x = torch.tensor(x)
        w = torch.tensor(w)
        b = torch.tensor(b)

        z = torch.dot(x, w) + b

        if activation.lower().strip()=='sigmoid':
            active_ = 1/(1 + torch.exp(-z))

        elif activation.lower().strip()=='relu':
            # active_ = torch.maximum(torch.tensor(0), z)
            active_ = torch.clamp(z, min=0)

        else:
            raise Exception("Unrecognized activation function")
        
        return torch.round(active_, decimals=5).item()


    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)
        
        y_true = torch.tensor(y_true)
        x = torch.tensor(x)

        y_hat = self.forward(x, w, b)
        L = 0.5 * ((y_hat - y_true)**2)
        
        dL_dw = (y_hat - y_true) * y_hat * (1 - y_hat) * x
        dL_db = (y_hat - y_true) * y_hat * (1 - y_hat)

        dL_dw = dL_dw.detach().numpy()
        # detach() removes the tensor from the computation graph so PyTorch allows conversion to NumPy without tracking gradients.
        dL_db = dL_db.item()

        return (np.round(dL_dw, 5), np.round(dL_db, 5))
