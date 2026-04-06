import torch.nn as nn
from models.encdec import Encoder, Decoder
from models.quantize_cnn import QuantizeEMAReset, Quantizer, QuantizeEMA, QuantizeReset,LFQ,QuantizeEMAResetSim
import math
import torch
import numpy as np
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

class TSVQVAE(nn.Module):
    def __init__(self,
                 args,
                 nb_code=1024,
                 code_dim=512,
                 down_t=3,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):
        
        super().__init__()
        self.code_dim = code_dim
        self.num_code = nb_code
        self.quant = args.quantizer
        self.args = args
        output_emb_width = self.code_dim
        if args.quantizer == "lfq":
            output_emb_width = math.ceil(math.log2(self.num_code))
            self.code_dim = output_emb_width
        elif args.dataname == 'stock':
            input_emb_width = 6
        elif args.dataname == 'energy':
            input_emb_width = 28
        elif args.dataname == 'sine':
            input_emb_width = 5
        elif args.dataname == 'etth':
            input_emb_width = 7
        elif args.dataname == 'fmri':
            input_emb_width = 50
        elif args.dataname == 'mujoco':
            input_emb_width = 14
        self.input_emb_width = input_emb_width
        self.encoder = nn.ModuleList([Encoder(input_emb_width, output_emb_width, int(math.log2(args.window_size//pn)), stride_t, width, depth, dilation_growth_rate, activation=activation, norm=norm, quantizer=args.quantizer) for pn in args.patch_num])
        self.decoder = nn.ModuleList([Decoder(input_emb_width, output_emb_width, int(math.log2(args.window_size//pn)), stride_t, width, depth, dilation_growth_rate, activation=activation, norm=norm) for pn in args.patch_num])
        if args.quantizer == "ema_reset":
            self.quantizer = QuantizeEMAReset(nb_code, code_dim, args)
        elif args.quantizer == "orig":
            self.quantizer = Quantizer(nb_code, code_dim, 1.0)
        elif args.quantizer == "ema":
            self.quantizer = QuantizeEMA(nb_code, code_dim, args)
        elif args.quantizer == "reset":
            self.quantizer = QuantizeReset(nb_code, code_dim, args)
        elif args.quantizer == "lfq":
            self.quantizer = LFQ(self.num_code, self.code_dim, args)
        elif args.quantizer == "ema_reset_sim":
            self.quantizer = nn.ModuleList([QuantizeEMAResetSim(nc, code_dim, args) for nc in args.nb_code])


    def preprocess(self, x):
        x = x.permute(0,2,1).float()
        return x


    def postprocess(self, x):
        x = x.permute(0,2,1)
        return x

    def rearrange_sequence(self,sequence, num, m):
        # 分割序列
        first_part = sequence[:,:num]
        second_part = sequence[:,num:]

        # 初始化结果列表
        result = torch.empty((sequence.shape[0],0),dtype=sequence.dtype,device=sequence.device)

        # 交替取元素
        for i in range(num):
            result = torch.cat([result,first_part[:,i].unsqueeze(1) ,second_part[:,m * i: m * (i + 1)]],dim=1)
        return result

    def inverse_rearrange_sequence(self, rearranged_sequence, num, m):

        N, total_length = rearranged_sequence.shape
        first_part_length = num
        second_part_length = m * num

        # 初始化第一部分和第二部分
        first_part = torch.empty((N, first_part_length), dtype=rearranged_sequence.dtype,
                                 device=rearranged_sequence.device)
        second_part = torch.empty((N, second_part_length), dtype=rearranged_sequence.dtype,
                                  device=rearranged_sequence.device)

        # 从重新排列后的序列中恢复第一部分和第二部分
        for i in range(num):
            first_part[:, i] = rearranged_sequence[:, i * (m + 1)]
            second_part[:, m * i: m * (i + 1)] = rearranged_sequence[:, i * (m + 1) + 1: (i + 1) * (m + 1)]

        # 拼接恢复后的第一部分和第二部分
        original_sequence = torch.cat([first_part, second_part], dim=1)
        return original_sequence

    def encode(self, x):

        N, T, _ = x.shape
        code_idxs = torch.empty(N, 0, dtype=torch.int64).to(x.device)
        nc_sum = 0
        x_in = self.preprocess(x)
        for k,nc in enumerate(self.args.nb_code):
            x_encoder = self.encoder[k](x_in)
            x_quantized, loss, perp  = self.quantizer[k](x_encoder)
            x_decoder = self.decoder[k](x_quantized)###shared2 x.shape[-1]
            x_in = x_in - x_decoder

            x_encoder = self.postprocess(x_encoder)
            x_encoder = x_encoder.contiguous().view(-1, x_encoder.shape[-1])  # (NT, C)
            code_idx = self.quantizer[k].quantize(x_encoder)
            code_idx = code_idx.view(N, -1)
            code_idx = code_idx + nc_sum
            nc_sum = nc_sum +nc
            code_idxs = torch.cat([code_idxs,code_idx],dim=1)

        code_idxs = self.rearrange_sequence(code_idxs,T//(self.args.window_size//self.args.patch_num[0]),self.args.patch_num[1]//self.args.patch_num[0])

        return code_idxs


    def forward(self, x):

        x_in = self.preprocess(x)
        x_out = torch.zeros_like(x_in, device=x_in.device)
        total_loss = torch.tensor(0.0, requires_grad=True)
        perplexity = 0.0
        for k in range(len(self.args.patch_num)):
            # Encode
            x_encoder = self.encoder[k](x_in)

            ## quantization
            x_quantized, loss, perp  = self.quantizer[k](x_encoder)

            ## decoder
            x_decoder = self.decoder[k](x_quantized)###shared2 x.shape[-1]
            x_in = x_in - x_decoder
            x_out = x_out + x_decoder
            total_loss = total_loss + loss
            perplexity = perplexity + perp
        x_out = self.postprocess(x_out)
        perplexity = perplexity/len(self.args.patch_num)
        return x_out, total_loss, perplexity


    def forward_decoder(self, code_idxs):
        code_idxs = self.inverse_rearrange_sequence(code_idxs,self.args.patch_num[0],self.args.patch_num[1]//self.args.patch_num[0])

        start = 0
        nc_sum = 0
        N = code_idxs.shape[0]
        x_out = torch.zeros([N,self.input_emb_width,self.args.window_size]).to(code_idxs.device)
        for k,pn in enumerate(self.args.patch_num):
            code_idx = code_idxs[:,start:start+pn]
            code_idx = code_idx - nc_sum
            nc_sum = nc_sum + self.args.nb_code[k]
            x_d = self.quantizer[k].dequantize(code_idx)
            x_d = x_d.view(N, -1, self.code_dim).permute(0, 2, 1).contiguous()
            # decoder
            x_decoder = self.decoder[k](x_d)
            x_out = x_out + x_decoder
            start = start + pn

        x_out = self.postprocess(x_out)
        return x_out


class VQVAE(nn.Module):
    def __init__(self,
                 args,
                 nb_code=512,
                 code_dim=512,
                 down_t=3,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):
        
        super().__init__()
        
        self.vqvae = TSVQVAE(args, nb_code, code_dim, down_t, stride_t, width, depth, dilation_growth_rate, activation=activation, norm=norm)

    def encode(self, x):

        quants = self.vqvae.encode(x) # (N, T)
        return quants


    def forward(self, x):

        x_out, loss, perplexity = self.vqvae(x)
        return x_out, loss, perplexity

    def forward_decoder(self, x):
        x_out = self.vqvae.forward_decoder(x)
        return x_out
        