import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union
from basicsr.models.archs.arch_util import LayerNorm2d
from quant.adaptive_rounding import AdaRoundQuantizer
import numpy as np

class StraightThrough(nn.Module):
    def __init__(self, channel_num: int = 1):
        super().__init__()

    def forward(self, input):
        return input
def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x


def lp_loss(pred, tgt, p=2.0, reduction='none'):
    """
    loss function measured in L_p Norm
    """
    if reduction == 'none':
        return (pred-tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred-tgt).abs().pow(p).mean()

# weight/act quant class:
#n_bits symmetric channel_wise scale_method leaf_param
class UniformAffineQuantizer(nn.Module):
    def __init__(self, n_bits: int=8, symmetric: bool=False,channel_wise: bool=False,scale_method: str='max',
                 leaf_param: bool=False,inited:bool=False,two_level:bool=False):
        super(UniformAffineQuantizer,self).__init__()
        self.n_bits = n_bits

        self.layer_name = None
        self.export_mode = False

        self.n_levels = 2 ** self.n_bits
        self.delta = None
        # 对称量化不需要 zero_point
        self.inited = inited

        self.sym = symmetric
        # assert 2 <= n_bits <= 8, 'bitwidth not supported'
        self.channel_wise = channel_wise
        self.scale_method = scale_method
        self.leaf_param = leaf_param
        self.two_level = two_level
    def forward(self, x: torch.Tensor):

        if self.inited is False:
            if self.leaf_param:
                # activation
                delta = self.init_quantization_scale(x, self.channel_wise)
                self.delta = torch.nn.Parameter(delta)
            else:
                self.delta = self.init_quantization_scale(x, self.channel_wise)
            self.inited = True

        # start quantization
        # start quantization
        # 对称量化：zero_point = 0，直接除以 delta


        if self.two_level:
            max_activation = self.delta*(self.n_levels//2-1)
            mask_R1 =  (x > -max_activation / 4) & (x < max_activation / 4)
            mask_R2 = ~mask_R1
            x_int = mask_R2*round_ste(x / self.delta) + mask_R1*round_ste(x / (self.delta/4))
        else:
            x_int = round_ste(x / self.delta)

        # 对称量化：zero_point = 0，直接除以 delta
        # 对称有符号量化：[-127, 127]
        x_quant = torch.clamp(x_int, -(self.n_levels // 2 - 1), self.n_levels // 2 - 1)


        if self.two_level:
            x_dequant = mask_R2 * x_quant*self.delta + mask_R1*(x_quant*self.delta/4)
        else:
            x_dequant = x_quant * self.delta
        return x_dequant

    def init_quantization_scale(self, x: torch.Tensor, channel_wise: bool = False):
        """
        对称量化只需要返回 delta，不需要 zero_point
        """
        delta = None
        new_max = None
        if channel_wise:
            x_clone = x.clone().detach()
            n_channels = x_clone.shape[0]
            if len(x.shape) == 4:
                x_max = x_clone.abs().max(dim=-1)[0].max(dim=-1)[0].max(dim=-1)[0]
            else:
                x_max = x_clone.abs().max(dim=-1)[0]
            delta = x_max.clone()
            # determine the scale channel-by-channel
            for c in range(n_channels):
                delta[c] = self.init_quantization_scale(x_clone[c], channel_wise=False)
            if len(x.shape) == 4:
                delta = delta.view(-1, 1, 1, 1)
            else:
                delta = delta.view(-1, 1)
        else:
            if "max" in self.scale_method:
                x_min = min(x.min().item(), 0)
                x_max = max(x.max().item(), 0)
                if "scale" in self.scale_method:
                    x_min = x_min * (self.n_bits + 2) / 8
                    x_max = x_max * (self.n_bits + 2) / 8

                x_absmax = max(abs(x_min), x_max)
                # 对称量化：使用绝对值最大值，zero_point = 0
                delta = float(x_absmax) / (self.n_levels // 2 - 1)  # 127 for 8-bit
                if delta < 1e-8:
                    warnings.warn(
                        "Quantization range close to zero: abs_max = {}".format(
                            x_absmax
                        )
                    )
                    delta = 1e-8
                delta = torch.tensor(delta).type_as(x)

            elif self.scale_method == "mse":
                # 对称量化的 MSE 方法
                x_absmax = x.abs().max()
                best_score = 1e10
                for i in range(80):
                    new_max = x_absmax * (1.0 - (i * 0.01))
                    x_q = self.quantize_symmetric(x, new_max)
                    # L_p norm minimization as described in LAPQ
                    # https://arxiv.org/abs/1911.07190
                    score = lp_loss(x, x_q, p=2.4, reduction="all")
                    if score < best_score:
                        best_score = score
                        delta = new_max / (self.n_levels // 2 - 1)  # 127 for 8-bit
            else:
                raise NotImplementedError

        return delta

    def quantize(self, x, max, min):
        """非对称量化"""
        delta = (max - min) / (2 ** self.n_bits - 1)
        zero_point = (- min / delta).round()
        # we assume weight quantization is always signed
        x_int = torch.round(x / delta)
        x_quant = torch.clamp(x_int + zero_point, 0, self.n_levels - 1)
        x_float_q = (x_quant - zero_point) * delta
        return x_float_q

    def quantize_symmetric(self, x, absmax):
        """对称量化"""
        delta = absmax / (self.n_levels // 2 - 1)  # 127 for 8-bit
        x_int = torch.round(x / delta)
        x_quant = torch.clamp(x_int, -(self.n_levels // 2 - 1), self.n_levels // 2 - 1)
        x_float_q = x_quant * delta
        return x_float_q

    def bitwidth_refactor(self, refactored_bit: int):
        # assert 2 <= refactored_bit <= 8, 'bitwidth not supported'
        self.n_bits = refactored_bit
        self.n_levels = 2 ** self.n_bits

    def extra_repr(self):
        s = 'bit={n_bits}, scale_method={scale_method}, symmetric={sym}, channel_wise={channel_wise},' \
            ' leaf_param={leaf_param}, two_level={two_level}'
        return s.format(**self.__dict__)





class QuantModule(nn.Module):
    def __init__(self, org_module:Union[nn.Conv2d, LayerNorm2d, dict],weight_quant_params:dict={},
                act_quant_params:dict={},disable_act_quant:bool=False,first_flag:bool=False):
        super(QuantModule, self).__init__()
        self.first_flag = first_flag


        # initalize quantizer
        self.weight_quantizer = UniformAffineQuantizer(**weight_quant_params)
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)

        # only can quant conv2d or linear
        if isinstance(org_module, nn.Conv2d):
            self.mode = 'conv2d'
            self.fwd_kwargs = dict(stride=org_module.stride,padding=org_module.padding,
                                   dilation=org_module.dilation,groups=org_module.groups)
            self.fwd_funcs = F.conv2d
        elif isinstance(org_module, LayerNorm2d):
            self.mode = 'LayerNorm2d'
            self.fwd_kwargs = dict(eps=org_module.eps)
            self.fwd_funcs = F.layer_norm

        elif isinstance(org_module, dict):
            self.mode = org_module["type"]
            if self.mode == "avgpool":
                self.pool_module = org_module["pool_module"]
            elif self.mode not in {"add", "sampleGate","mul_att"}:
                raise ValueError(f"Unsupported functional module mode: {self.mode}")
        else:
            raise ValueError(f"Unsupported module type: {type(org_module)}")

        if isinstance(org_module, dict): ##if module = beta gamma
            if org_module.get("weight_param", None) is not None:
                self.weight = org_module["weight_param"]
                self.org_weight = org_module["weight_param"].data.clone()  # backup
            else: #inp + ending
                self.weight = None
                self.org_weight = None

        else:
            self.weight = org_module.weight
            self.org_weight = org_module.weight.data.clone()  # backup

        # self.weight = org_module.weight
        # self.org_weight = org_module.weight.data.clone() # backup

        if isinstance(org_module, dict): ##if module = beta gamma
            self.bias = None
            self.org_bias = None
        elif org_module.bias is not None:
            self.bias = org_module.bias
            self.org_bias = org_module.bias.data.clone()
        else:
            self.bias = None
            self.org_bias = None

        self.use_weight_quant = False
        self.use_act_quant = False
        self.disable_act_quant = disable_act_quant


        self.activation_function = StraightThrough()

        self.ignore_reconstruction = False #dont know whats mean

        if not isinstance(org_module, dict):
            self.extra_repr = org_module.extra_repr

    def forward(self, input:torch.Tensor):
        if isinstance(input, torch.Tensor):
            device = input.device
        else:
            device = input[0].device
        #first activation quant (intro)
        # if self.use_act_quant and self.first_flag:
        #     input = self.act_quantizer(input)

        # weight quants
        if self.weight is not None:   ## outside--> intro+ending=>add  weight=None
            if self.use_weight_quant:
                weight = self.weight_quantizer(self.weight).to(device)
                bias = self.bias.to(device) if self.bias is not None else None
            else:
                weight = self.org_weight.to(device)
                bias = self.org_bias.to(device) if self.org_bias is not None else None
        else:
            weight = self.weight
        if self.mode == 'LayerNorm2d':
            x = input.permute(0, 2, 3, 1)
            out = self.fwd_funcs(x, (weight.shape[0],), weight, bias, self.fwd_kwargs['eps'])
            out = out.permute(0, 3, 1, 2)


        ############# n_level=256 ########################
        elif self.mode == "add":  ##beta gamma
            res_line, main_line = input
            if weight is None:
                out = res_line + main_line
            else:
                out = res_line + main_line * weight

        elif self.mode == "avgpool":
            out = self.pool_module(input)

        elif self.mode == "sampleGate":
            x1, x2 = input.chunk(2, dim=1)
            out = x1 * x2

        elif self.mode == "mul_att":
            x1, x2 = input
            out = x1 * x2

        else:  # conv
            out = self.fwd_funcs(input, weight, bias, **self.fwd_kwargs)

        if self.disable_act_quant:
            return out
        # out_activation quant
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out
    # set state ==> weight/act quant
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        # if inference_enable:
        #     self.weight_quantizer = AdaRoundQuantizer(uaq=self.weight_quantizer, round_mode='learned_hard_sigmoid',
        #                                             weight_tensor=self.org_weight.data)
        #     self.weight_quantizer.soft_targets = False






