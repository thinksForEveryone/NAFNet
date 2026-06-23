import torch
from torch import nn
# from quant.quant_layer import UniformAffineQuantizer, round_ste
import numpy as np
device = torch.device('cuda')

def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x

class AdaRoundQuantizer(nn.Module):
    """
    Adaptive Rounding Quantizer, used to optimize the rounding policy
    by reconstructing the intermediate output.
    Based on
     Up or Down? Adaptive Rounding for Post-Training Quantization: https://arxiv.org/abs/2004.10568

    :param uaq: UniformAffineQuantizer, used to initialize quantization parameters in this quantizer
    :param round_mode: controls the forward pass in this quantizer
    :param weight_tensor: initialize alpha
    """

    def __init__(self, uaq, weight_tensor: torch.Tensor, round_mode='learned_round_sigmoid'):
        super(AdaRoundQuantizer, self).__init__()
        # copying all attributes from UniformAffineQuantizer
        self.n_bits = uaq.n_bits
        self.sym = uaq.sym
        
        self.layer_name = uaq.layer_name
        self.export_mode = uaq.export_mode

        # self.delta = uaq.delta
        # self.zero_point = uaq.zero_point
        self.n_levels = uaq.n_levels

        self.round_mode = round_mode
        self.alpha = None
        self.soft_targets = False

        # params for sigmoid function
        self.gamma, self.zeta = -0.1, 1.1
        self.beta = 2/3

        # 对称量化：delta 是 tensor，zero_point = 0
        if uaq.delta is not None: #处于推理阶段就不要初始话alpha了 要不然覆盖了
            self.register_buffer('delta', uaq.delta.clone().detach().to(device))
            self.init_alpha(x=weight_tensor.clone())
        else:
            self.delta = None
        
        # 对称量化：zero_point = 0（不需要存储）
        self.zero_point = 0
        

    def forward(self, x):
        x = x.to(device)
        # self.zero_point = self.zero_point.to(device)
        # self.n_levels = self.n_levels.to(device)
        if self.round_mode == 'nearest':
            x_int = torch.round(x / self.delta)
        elif self.round_mode == 'nearest_ste':
            x_int = round_ste(x / self.delta)
        elif self.round_mode == 'stochastic':
            x_floor = torch.floor(x / self.delta)
            rest = (x / self.delta) - x_floor  # rest of rounding
            x_int = x_floor + torch.bernoulli(rest)
            print('Draw stochastic sample')
        elif self.round_mode == 'learned_hard_sigmoid':
            x_floor = torch.floor(x / self.delta)
            if self.soft_targets:
                x_int = x_floor + self.get_soft_targets()
            else:
                x_int = x_floor + (self.alpha >= 0).float()
        else:
            raise ValueError('Wrong rounding mode')

        # 对称有符号量化：[-127, 127]
        x_quant = torch.clamp(x_int, -(self.n_levels // 2 - 1), self.n_levels // 2 - 1)

        # 对称量化：直接乘以 delta，不需要减 zero_point
        x_float_q = x_quant * self.delta

        return x_float_q

    def get_soft_targets(self):
        return torch.clamp(torch.sigmoid(self.alpha) * (self.zeta - self.gamma) + self.gamma, 0, 1)

    def init_alpha(self, x: torch.Tensor):
        x = x.to(device)
        # self.delta = self.delta.to(device)
        x_floor = torch.floor(x / self.delta)
        if self.round_mode == 'learned_hard_sigmoid':
            print('Init alpha to be FP32')
            rest = (x / self.delta) - x_floor  # rest of rounding [0, 1)
            alpha = -torch.log((self.zeta - self.gamma) / (rest - self.gamma) - 1)  # => sigmoid(alpha) = rest
            self.alpha = nn.Parameter(alpha)
        else:
            raise NotImplementedError
