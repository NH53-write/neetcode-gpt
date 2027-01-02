import torch
import torch.nn as nn
import math
from typing import List


class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        
        torch.manual_seed(0)

        std = torch.sqrt(torch.tensor(2/(fan_in + fan_out)))
        weights = torch.randn(fan_out, fan_in)*std
        
        return torch.round(weights, decimals=4).tolist()

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        
        torch.manual_seed(0)

        std = torch.sqrt(torch.tensor(2/fan_in))
        weights = torch.randn(fan_out, fan_in)*std

        return torch.round(weights, decimals=4).tolist()

    def return_std(self, init_type, fan_in, fan_out):

        if init_type=='random':
            return 1.0
        elif init_type=='kaiming':
            return torch.sqrt(torch.tensor(2/fan_in))
        elif init_type=='xavier':
            return torch.sqrt(torch.tensor(2/(fan_in + fan_out)))


    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        # Use torch.manual_seed(0) once at the start.
        # Sample all weights in layer order with torch.randn(out_dim, in_dim) * std:
        # first (hidden_dim, input_dim), then (hidden_dim, hidden_dim).
        # Keep weights unrounded; do not call the init helpers, which reset the seed.
        # Then sample x = torch.randn(1, input_dim) without resetting the seed.
        # Apply x = torch.relu(x @ W.T) at every layer, with no biases.
        # Return the std of activations after each layer, rounded to 2 decimals.
        # Use round(x.std().item(), 2) with PyTorch's default sample std.
        torch.manual_seed(0)
        output_ = []
        weights = []

        for l in range(num_layers):

            if l==0:
                std = self.return_std(init_type, input_dim, hidden_dim)
                W = torch.randn(hidden_dim, input_dim) * std
            else:
                std = self.return_std(init_type, hidden_dim, hidden_dim)
                W = torch.randn(hidden_dim, hidden_dim) * std
            weights.append(W)

        x = torch.randn(1, input_dim)

        for w in weights:
            x = torch.relu(x @ w.T)
            output_.append(round(x.std().item(), 2))
        
        return output_
