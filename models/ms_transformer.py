import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.distributions import Categorical
import models.pos_encoding as pos_encoding

class TSG_Transformer(nn.Module):

    def __init__(self,
                nb_code=[512],
                embed_dim=512,
                clip_dim=512,
                block_size=16,
                num_layers=2,
                n_head=8,
                drop_out_rate=0.1,
                fc_rate=4,
                args=None):
        super().__init__()
        self.trans_base = CrossCondTransBase(args, sum(nb_code), embed_dim, block_size, num_layers, n_head, drop_out_rate, fc_rate)
        self.trans_head = CrossCondTransHead(sum(nb_code), embed_dim, block_size, num_layers, n_head, drop_out_rate, fc_rate)
        self.block_size = block_size
        self.nb_code = nb_code
        self.patch_num = args.patch_num
        self.args = args
    def get_block_size(self):
        return self.block_size

    def forward(self, idxs):
        feat = self.trans_base(idxs)
        logits = self.trans_head(feat)
        return logits

    def sample(self, input_idx, if_categorial=False):

        xs = input_idx[:,:1]
        nc_sum = 0
        for pn,nc in zip(self.patch_num,self.nb_code):
            for i in range(pn):
                x = xs
                logits = self.forward(x)
                logits = logits[:, -1, :]
                newlogits = torch.full_like(logits, float('-inf'), device=logits.device, dtype=logits.dtype)
                newlogits[:,nc_sum:nc_sum+nc] = logits[:,nc_sum:nc_sum+nc]
                probs = F.softmax(newlogits, dim=-1)
                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample()
                    idx = idx.unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)
                xs = torch.cat((xs, idx), dim=1)
            nc_sum = nc_sum + nc

        return xs[:,1:]
    def sample_cond(self, input_idx, pre_len, if_categorial=False,non_mask=None,temperature = 1.0):

        nc_sum = 0
        used_len = 1
        N,_= input_idx.shape
        xs = input_idx[:,:1]

        for pn,nc in zip(self.patch_num,self.nb_code):
            pre_token_len = pre_len //(self.args.window_size // pn)
            xs = torch.cat((xs, input_idx[:,used_len:used_len+pn-pre_token_len]), dim=1)
            used_len = used_len + pn-pre_token_len
            for i in range(pre_token_len):
                x = xs
                logits = self.forward(x)
                logits = logits[:, -1, :]
                newlogits = torch.full_like(logits, float('-inf'), device=logits.device, dtype=logits.dtype)
                newlogits[:, nc_sum:nc_sum + nc] = logits[:, nc_sum:nc_sum + nc]
                probs = F.softmax(newlogits/temperature, dim=-1)
                if if_categorial:
                    dist = Categorical(probs)
                    idx = dist.sample()
                    idx = idx.unsqueeze(-1)
                else:
                    _, idx = torch.topk(probs, k=1, dim=-1)
                xs = torch.cat((xs, idx), dim=1)
            nc_sum = nc_sum + nc


        return xs[:,1:]

    def sample_cond2(self, input_idx, pre_len, if_categorial=False,non_mask=None,temperature = 1.0):

        xs = input_idx
        for i in range(pre_len //(self.args.window_size // self.patch_num[0])):
            nc_sum = 0
            for pn, nc in zip(self.patch_num, self.nb_code):
                for j in range(pn//self.patch_num[0]):
                    x = xs
                    logits = self.forward(x)
                    logits = logits[:, -1, :]
                    newlogits = torch.full_like(logits, float('-inf'), device=logits.device, dtype=logits.dtype)
                    newlogits[:, nc_sum:nc_sum + nc] = logits[:, nc_sum:nc_sum + nc]
                    probs = F.softmax(newlogits, dim=-1)
                    if if_categorial:
                        dist = Categorical(probs)
                        idx = dist.sample()
                        idx = idx.unsqueeze(-1)
                    else:
                        _, idx = torch.topk(probs, k=1, dim=-1)
                    xs = torch.cat((xs, idx), dim=1)
                nc_sum = nc_sum + nc

        return xs[:,1:]


class CausalCrossConditionalSelfAttention(nn.Module):

    def __init__(self, embed_dim=512, block_size=16, n_head=8, drop_out_rate=0.1):
        super().__init__()
        assert embed_dim % 8 == 0
        # key, query, value projections for all heads
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.attn_drop = nn.Dropout(drop_out_rate)
        self.resid_drop = nn.Dropout(drop_out_rate)

        self.proj = nn.Linear(embed_dim, embed_dim)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))
        self.n_head = n_head

    def forward(self, x):
        B, T, C = x.size() 

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_drop(self.proj(y))
        return y

class Block(nn.Module):

    def __init__(self, embed_dim=512, block_size=16, n_head=8, drop_out_rate=0.1, fc_rate=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.attn = CausalCrossConditionalSelfAttention(embed_dim, block_size, n_head, drop_out_rate)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, fc_rate * embed_dim),
            nn.GELU(),
            nn.Linear(fc_rate * embed_dim, embed_dim),
            nn.Dropout(drop_out_rate),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class CrossCondTransBase(nn.Module):

    def __init__(self,
                args,
                num_vq=1024, 
                embed_dim=512,
                block_size=16, 
                num_layers=2, 
                n_head=8, 
                drop_out_rate=0.1, 
                fc_rate=4):
        super().__init__()
        self.args =args
        self.type_emb = nn.Embedding(len(args.patch_num), embed_dim) ###type_emb

        self.tok_emb = nn.Embedding(num_vq+1, embed_dim)
        self.pos_embedding = nn.Embedding(block_size, embed_dim)
        self.drop = nn.Dropout(drop_out_rate)
        self.blocks = nn.Sequential(*[Block(embed_dim, block_size, n_head, drop_out_rate, fc_rate) for _ in range(num_layers)])

        self.pos_embed = pos_encoding.PositionEmbedding(block_size, embed_dim, 0.0, False)

        self.block_size = block_size

        self.apply(self._init_weights)

    def get_block_size(self):
        return self.block_size

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    ###type_emb
    def get_type_emb(self,x):
        type_idx = torch.zeros(x.shape[1],dtype=int,device=x.device)
        start = 1
        for i,pn in enumerate(self.args.patch_num):
            type_idx[start:start+pn] = i+1
            start = start + pn
        type_embeddings = self.tok_emb(type_idx).unsqueeze(0)

        return x + type_embeddings

    ###type_emb


    def forward(self, idx):
        b, t = idx.size()
        assert t <= self.block_size, "Cannot forward, model block size is exhausted."
        # forward the Trans model
        token_embeddings = self.tok_emb(idx)
        x = self.pos_embed(token_embeddings)

        x = self.get_type_emb(x)###type_emb


        x = self.blocks(x)

        return x


class CrossCondTransHead(nn.Module):

    def __init__(self, 
                num_vq=1024, 
                embed_dim=512, 
                block_size=16, 
                num_layers=2, 
                n_head=8, 
                drop_out_rate=0.1, 
                fc_rate=4):
        super().__init__()

        self.blocks = nn.Sequential(*[Block(embed_dim, block_size, n_head, drop_out_rate, fc_rate) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_vq, bias=False)#num_vq+1
        self.block_size = block_size

        self.apply(self._init_weights)

    def get_block_size(self):
        return self.block_size

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, x):
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits

    
