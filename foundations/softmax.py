import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)

        z_num = np.exp(z - np.max(z))
        denom = np.sum(z_num)           # Adding this line (instead of calculating it below) took runtime from 25th percentile to 94th percentile
        return np.round(z_num/denom, 4)

