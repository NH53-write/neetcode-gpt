import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        
        # x : (D,) which becomes (1, D)
        # weights: (D, H)

        # Initializing
        a = x

        for layer_num, weights_layer in enumerate(weights):
            z = np.matmul(a, weights_layer) + biases[layer_num]     # (1, H) or (H,)

            # Since ReLU shouldn't be applied on the output layer:
            if layer_num < len(weights) - 1:
                a = np.maximum(z, 0)
            else:
                a = z
        
        return np.round(a, 5)
