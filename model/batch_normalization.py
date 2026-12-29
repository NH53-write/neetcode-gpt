import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(
        self,
        x: List[List[float]],
        gamma: List[float],
        beta: List[float],
        running_mean: List[float],
        running_var: List[float],
        momentum: float,
        eps: float,
        training: bool,
    ) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        
        mean_batch = np.mean(x, axis=0)
        var_batch = np.var(x - mean_batch, axis=0)

        if training:
            x_hat = np.subtract(x, mean_batch)/np.sqrt(np.add(var_batch, eps))
            running_mean = np.multiply((1 - momentum), running_mean) + momentum*mean_batch
            running_var = np.multiply((1 - momentum), running_var) + momentum*var_batch

        else:
            x_hat = np.subtract(x, running_mean)/np.sqrt(np.add(running_var, eps))

        y = np.add(np.multiply(gamma, x_hat), beta)

        return (list(np.round(y, 4)), list(np.round(running_mean, 4)), list(np.round(running_var, 4)))