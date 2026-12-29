import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        # X is (n, m), weights is (m,) -> return (n,) predictions
        # Round to 5 decimal places

        # element_wise_prod = np.multiply(X, weights)
        # pred = np.sum(element_wise_prod, axis=1)

        prod = np.matmul(X, weights)

        return np.round(prod, 5)


    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        # Compute mean squared error between predictions and ground truth
        # Round to 5 decimal places
        
        sq_error = (model_prediction - ground_truth)**2

        return np.round(np.mean(sq_error), 5)

