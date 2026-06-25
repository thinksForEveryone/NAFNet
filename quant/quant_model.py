import torch.nn as nn
from quant.quant_layer import QuantModule, StraightThrough #######***#######
from quant.quant_block import NAFQuantBlock, BaseQuantBlock
from basicsr.models.archs.arch_util import LayerNorm2d
import torch.nn.functional as F
from tqdm import tqdm

class QuantModel(nn.Module):
    def __init__(self,model:nn.Module,weight_quant_params:dict={},act_quant_params:dict={},wq_ln_params:dict={},
                 enc_blk_nums=[],middle_blk_num=1,dec_blk_nums=[]):
        super().__init__()


        self.intro = QuantModule(model.intro,weight_quant_params,act_quant_params,first_flag=True)
        self.ending = QuantModule(model.ending,weight_quant_params,act_quant_params)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        add_dict = {
            "type": "add",
            "weight_param": None
        }
        self.add =  QuantModule(add_dict, weight_quant_params, act_quant_params)
        # self.add.ignore_reconstruction = True
        count = 0
        for num in enc_blk_nums:  #encoder的block的数量
            encoder_blocks = []
            for block_num in range(num):
                if count == 0 and block_num == 0:
                    pre_module = self.intro
                elif block_num == 0:
                    pre_module = self.downs[count-1]
                else:
                    pre_module = encoder_blocks[block_num-1].add_block2
                encoder_blocks.append(
                    NAFQuantBlock(pre_module, model.encoders[count][block_num],
                    weight_quant_params,
                    act_quant_params,
                    wq_ln_params)
                )

            self.encoders.append(
                nn.Sequential(*encoder_blocks)
            )
            self.downs.append(
                QuantModule(model.downs[count],weight_quant_params,act_quant_params)
            )
            count += 1

        self.middle_blks = \
            nn.Sequential(
                *[NAFQuantBlock(self.downs[-1],model.middle_blks[block_num],weight_quant_params,act_quant_params,wq_ln_params) for block_num in range(middle_blk_num)]
            )
        count = 0
        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    QuantModule(model.ups[count][0],weight_quant_params,act_quant_params),
                    nn.PixelShuffle(2)
                )
            )
            decoder_blocks = []
            for block_num in range(num):
                if block_num == 0:
                    pre_module = self.ups[count][0]
                else:
                    pre_module = decoder_blocks[block_num-1].add_block2
                decoder_blocks.append(
                    NAFQuantBlock(
                        pre_module,
                        model.decoders[count][block_num],
                        weight_quant_params,
                        act_quant_params,
                        wq_ln_params)
                )
            self.decoders.append(
                nn.Sequential(*decoder_blocks)
            )

            count += 1
        self.padder_size = 2 ** len(self.encoders)

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x

    # 设置是否量化
    def set_quant_state(self,weight_quant,act_quant):
        for m in self.modules():
            if isinstance(m, QuantModule):
                m.set_quant_state(weight_quant, act_quant)

    def forward(self, inp):
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)

        x = self.intro(inp)

        encs = []

        # --- 【修改点 1】 Encoder 部分加进度条 ---
        # 检查有没有 'show_pbar' 这个属性，且为 True
        show_pbar = getattr(self, 'show_pbar', False)

        # 准备迭代器
        encoder_iter = enumerate(zip(self.encoders, self.downs))
        # outer_iter = enumerate(zip(self.encoders, self.downs))
        if show_pbar:
            print("\n🚀 开始 Encoder 前向传播...")
            # 外层进度条 (总共 4 个阶段)
            encoder_iter = tqdm(encoder_iter, total=len(self.encoders), desc="Stage encoder", position=0)

        for i, (encoder, down) in encoder_iter:

            # --- 核心逻辑：判断是不是大块头 ---
            # 如果这个 encoder 包含的块数超过 1 (比如那层 28 的)，我们就不直接调 x=encoder(x)
            # 而是拆开来一个个跑，为了显示进度条
            if show_pbar and len(encoder) > 1:
                # 这是一个嵌套进度条 (Inner Bar)
                # leave=False 表示跑完后这就消失，不占屏幕
                # position=1 表示显示在外层进度条的下面
                inner_iter = tqdm(encoder, total=len(encoder),
                                desc=f"  Stage {i+1} (encoder3-NAFBlock)",
                                position=1, leave=False)
                for block in inner_iter:
                    x = block(x)
            else:
                # 如果只有 1 层，或者没开进度条，直接秒过
                x = encoder(x)
            encs.append(x)
            x = down(x)

        # --- Middle 部分 (只有一层，打印一下就好) ---
        if show_pbar:
            print("⚡ Processing Middle Block...")

        x = self.middle_blks(x)

        # --- 【修改点 2】 Decoder 部分加进度条 ---
        decoder_iter = zip(self.decoders, self.ups, encs[::-1])
        if show_pbar:
            print("🔄 开始量化初始化前向传播 (Decoder)...")
            decoder_iter = tqdm(decoder_iter, total=len(self.decoders), desc="Decoding", unit="block")

        for decoder, up, enc_skip in decoder_iter:
            x = up(x)
            # x = x + enc_skip
            x = decoder(x)

        x = self.ending(x)
        x = self.add([inp, x])

        return x[:, :, :H, :W]

    # 禁用输出量化
    def disable_network_output_quantization(self):
        module_list = []
        for m in self.modules():
            if isinstance(m, QuantModule):
                module_list += [m]
        module_list[-1].disable_act_quant = True
