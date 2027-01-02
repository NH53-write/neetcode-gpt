import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:

    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        
        # Casting
        x, W1, b1, W2, b2, y_true = map(np.array, [x, W1, b1, W2, b2, y_true])

        ### Forward pass
        z1 = np.dot(W1, x) + b1         # Dims: (H, D) * (D,) = (H,)
        a1 = np.maximum(z1, 0)
        z2 = np.dot(W2, a1) + b2        # Dims: (C, H) * (H,) = (C,)
        
        # Loss calc
        loss = np.mean((z2 - y_true)**2)
        
        ### Backward pass

        ## Outer layer
        dL_dz2 = (2/y_true.size)* (z2 - y_true)     # Dims: (C,)

        # dL_dW2 = dL_dz2 * dz2_dW2
        dL_dW2 = np.outer(dL_dz2, a1)               # Dims: (C, H), same as W2

        dL_db2 = dL_dz2

        ## Hidden layer
        # dL_da1 = dL_dz2 * dz2_da1
        dL_da1 = np.dot(dL_dz2, W2)            # Dims: (C,) * (C, H) = (H,) 

        # dL_dz1 = dL_da1 * da1_dz1
        dL_dz1 = np.where(z1>0, dL_da1, 0)      # Dims: (H,)

        # dL_dW1 = dL_dz1 * dz1_dW1
        dL_dW1 = np.outer(dL_dz1, x)           # Dims: (H,)*(D,) = (H, D)
        
        # dL_db1 = dL_dz1 * dz1_db1
        dL_db1 = dL_dz1

        return {'loss': np.round(loss, 4),
                'dW1': np.round(dL_dW1, 4),
                'db1': np.round(dL_db1, 4),
                'dW2': np.round(dL_dW2, 4),
                'db2': np.round(dL_db2, 4)
                }
        
