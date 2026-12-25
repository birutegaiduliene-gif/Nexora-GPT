"""Nexora-GPT decoder-only transformer. No pretrained weights or model downloads."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class NexoraConfig:
    def __init__(self, vocab_size=259, block_size=256, n_layer=4, n_head=4, n_embd=256, dropout=0.1):
        if n_embd % n_head: raise ValueError("n_embd must be divisible by n_head")
        self.vocab_size, self.block_size = vocab_size, block_size
        self.n_layer, self.n_head, self.n_embd, self.dropout = n_layer, n_head, n_embd, dropout

class Attention(nn.Module):
    def __init__(self, c):
        super().__init__(); self.h=c.n_head; self.d=c.n_embd//c.n_head
        self.qkv=nn.Linear(c.n_embd,3*c.n_embd); self.proj=nn.Linear(c.n_embd,c.n_embd)
        self.drop=nn.Dropout(c.dropout)
        self.register_buffer("mask",torch.tril(torch.ones(c.block_size,c.block_size))[None,None],persistent=False)
    def forward(self,x):
        b,t,ch=x.shape; q,k,v=self.qkv(x).split(ch,dim=-1)
        shape=(b,t,self.h,self.d); q=q.view(shape).transpose(1,2); k=k.view(shape).transpose(1,2); v=v.view(shape).transpose(1,2)
        a=(q@k.transpose(-2,-1))*(self.d**-0.5)
        a=self.drop(F.softmax(a.masked_fill(self.mask[:,:,:t,:t]==0,float("-inf")),dim=-1))
        y=(a@v).transpose(1,2).contiguous().view(b,t,ch)
        return self.drop(self.proj(y))

class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.ln1=nn.LayerNorm(c.n_embd); self.attn=Attention(c)
        self.ln2=nn.LayerNorm(c.n_embd)
        self.mlp=nn.Sequential(nn.Linear(c.n_embd,4*c.n_embd),nn.GELU(),nn.Linear(4*c.n_embd,c.n_embd),nn.Dropout(c.dropout))
    def forward(self,x): return x+self.mlp(self.ln2(x+self.attn(self.ln1(x))))

class NexoraGPT(nn.Module):
    def __init__(self,config=None):
        super().__init__(); self.config=config or NexoraConfig(); c=self.config
        self.token=nn.Embedding(c.vocab_size,c.n_embd); self.position=nn.Embedding(c.block_size,c.n_embd)
        self.drop=nn.Dropout(c.dropout); self.blocks=nn.Sequential(*[Block(c) for _ in range(c.n_layer)])
        self.norm=nn.LayerNorm(c.n_embd); self.head=nn.Linear(c.n_embd,c.vocab_size,bias=False); self.head.weight=self.token.weight
        self.apply(self.init_weights)
    @staticmethod
    def init_weights(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,0.0,0.02)
            if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self,idx,targets=None):
        b,t=idx.shape
        if t>self.config.block_size: raise ValueError("Context length exceeded")
        pos=torch.arange(t,device=idx.device)
        x=self.drop(self.token(idx)+self.position(pos)); logits=self.head(self.norm(self.blocks(x)))
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1),ignore_index=258) if targets is not None else None
        return logits,loss
    @torch.no_grad()
    def generate(self,idx,max_new_tokens=120,temperature=0.8):
        if temperature<=0: raise ValueError("temperature must be positive")
        self.eval()
        for _ in range(max_new_tokens):
            logits,_=self(idx[:,-self.config.block_size:]); probs=F.softmax(logits[:,-1,:]/temperature,dim=-1)
            nxt=torch.multinomial(probs,1); idx=torch.cat((idx,nxt),dim=1)
            if nxt.item()==257: break
        return idx
