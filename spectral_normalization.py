import torch
from torch.optim.optimizer import Optimizer, required

from torch.autograd import Variable
import torch.nn.functional as F
from torch import nn
from torch import Tensor
from torch.nn import Parameter

def l2normalize(v, eps=1e-12):
    return v / (v.norm() + eps)


class SpectralNorm(nn.Module):
    def __init__(self, module, name='weight', power_iterations=1):
        """
        Reference:
        SPECTRAL NORMALIZATION FOR GENERATIVE ADVERSARIAL NETWORKS: https://arxiv.org/pdf/1802.05957.pdf
        """
        super(SpectralNorm, self).__init__()
        self.module = module
        self.name = name
        self.power_iterations = power_iterations
        self._make_params()

    def _update_u_v(self):
        """
        TODO: Implement Spectral Normalization
        Hint: 1: Use getattr to first extract u, v, w.
              2: Apply power iteration.
              3: Calculate w with the spectral norm.
              4: Use setattr to update w in the module.
        """
        w = getattr(self.module, self.name)
        u = getattr(self, self.name + "_u")
        v = getattr(self, self.name + "_v")

        # Reshape weight to 2D for spectral normalization
        w_reshaped = w.view(w.size(0), -1)

        # Power iteration to compute spectral norm
        for _ in range(self.power_iterations):
            v = l2normalize(torch.matmul(w_reshaped.t(), u))
            u = l2normalize(torch.matmul(w_reshaped, v))

        # Spectral normalization scaling factor
        sigma = torch.dot(u, torch.matmul(w_reshaped, v))

        # Scale weight to obtain the normalized weight
        weight_normalized = w / sigma
        return weight_normalized


    def _make_params(self):
        """
        No need to change. Initialize parameters.
        v: Initialize v with a random vector (sampled from isotropic distrition).
        u: Initialize u with a random vector (sampled from isotropic distrition).
        w: Weight of the current layer.
        """
        w = getattr(self.module, self.name)
        u = Parameter(w.new(w.size(0)).normal_(0, 1), requires_grad=False)
        v = Parameter(w.new(w.view(w.size(0), -1).size(1)).normal_(0, 1), requires_grad=False)

        u.data = l2normalize(u.data)
        v.data = l2normalize(v.data)

        self.register_buffer(self.name + "_u", u)
        self.register_buffer(self.name + "_v", v)

    def forward(self, *args):
        """
        No need to change. Update weights using spectral normalization.
        """
        self._update_u_v()
        return self.module.forward(*args)

