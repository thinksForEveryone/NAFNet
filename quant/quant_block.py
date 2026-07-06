import torch
import torch.nn as nn
import torch.nn.functional as F

from quant.quant_layer import QuantModule, UniformAffineQuantizer, StraightThrough




class BaseQuantBlock(nn.Module):
    """
    Base implementation of block structures for all networks.
    Due to the branch architecture, we have to perform activation function
    and quantization after the elemental-wise add operation, therefore, we
    put this part in this class.
    """
    def __init__(self, act_quant_params: dict = {}):
        super().__init__()
        self.use_weight_quant = False
        self.use_act_quant = False
        # initialize quantizer

        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)
        self.activation_function = StraightThrough()

        self.ignore_reconstruction = False

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        for m in self.modules():
            if isinstance(m, QuantModule):
                m.set_quant_state(weight_quant, act_quant)

class NAFQuantBlock(BaseQuantBlock):
    """
    Implementation of Quantized BasicBlock used in ResNet-18 and ResNet-34.
    """
    def __init__(self, inf, NAFBlock, weight_quant_params: dict = {}, act_quant_params: dict = {},wq_ln_params: dict ={}):
        super().__init__(act_quant_params)
        self.conv1 = QuantModule(NAFBlock.conv1, weight_quant_params, act_quant_params)
        self.conv2 = QuantModule(NAFBlock.conv2, weight_quant_params, act_quant_params)
        self.conv3 = QuantModule(NAFBlock.conv3, weight_quant_params, act_quant_params)
        sg_dict_1 = {"type": "sampleGate", "weight_param": None}
        self.sg1 = QuantModule(sg_dict_1, weight_quant_params, act_quant_params)
        sg_dict_2 = {"type": "sampleGate", "weight_param": None}
        self.sg2 = QuantModule(sg_dict_2, weight_quant_params, act_quant_params)

        avgpool_dict = {
            "type": "avgpool",
            "weight_param": None,
            "pool_module": NAFBlock.sca[0],
        }
        self.sca = nn.Sequential(
            QuantModule(avgpool_dict, weight_quant_params, act_quant_params),
            QuantModule(NAFBlock.sca[1], weight_quant_params, act_quant_params),
        )

        self.conv4 = QuantModule(NAFBlock.conv4, weight_quant_params, act_quant_params)
        self.conv5 = QuantModule(NAFBlock.conv5, weight_quant_params, act_quant_params)
        self.norm1 = QuantModule(NAFBlock.norm1, wq_ln_params,        act_quant_params)
        self.norm2 = QuantModule(NAFBlock.norm2, wq_ln_params,        act_quant_params)
        self.dropout1 = NAFBlock.dropout1
        self.dropout2 = NAFBlock.dropout2

        add_dict1 = {
        "type": "add", "weight_param": NAFBlock.beta}
        self.add_block1 = QuantModule(add_dict1, weight_quant_params,act_quant_params)

        add_dict2 = {
        "type": "add", "weight_param": NAFBlock.gamma}
        self.add_block2 = QuantModule(add_dict2, weight_quant_params,act_quant_params)

        mul_dict = {
        "type": "mul_att", "weight_param": None}
        self.mul_att = QuantModule(mul_dict, weight_quant_params,act_quant_params)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)  #深度卷积
        x = self.sg1(x)
        x = self.mul_att([x, self.sca(x)]) # x * self.sca(x)
        x = self.conv3(x)  #点卷积

        x = self.dropout1(x)

        # y = inp + x * self.beta(x)
        y = self.add_block1([inp, x])
        x = self.conv4(self.norm2(y))
        x = self.sg2(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        # return y + x * self.gamma(x)
        return self.add_block2([y, x])
