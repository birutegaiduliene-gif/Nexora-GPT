"""Train only from random initialization on a local UTF-8 text corpus."""
import argparse, os, torch
from model import NexoraGPT, NexoraConfig

BOS, EOS = 256, 257

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True); p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch-size",type=int,default=16); p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--out",default="checkpoints/nexora.pt"); a=p.parse_args()
    if not os.path.isfile(a.data): raise SystemExit("Training text file not found.")
    text=open(a.data,encoding="utf-8").read()
    ids=torch.tensor([BOS,*text.encode("utf-8"),EOS],dtype=torch.long)
    c=NexoraConfig()
    if len(ids)<c.block_size+2: raise SystemExit("Training corpus is too short for the configured context.")
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=NexoraGPT(c).to(device)  # deliberately fresh weights
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate)
    for step in range(1,a.steps+1):
        starts=torch.randint(0,len(ids)-c.block_size-1,(a.batch_size,))
        x=torch.stack([ids[s:s+c.block_size] for s in starts]).to(device)
        y=torch.stack([ids[s+1:s+c.block_size+1] for s in starts]).to(device)
        _,loss=model(x,y); opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step==1 or step%100==0: print(f"step {step}/{a.steps} loss={loss.item():.4f}")
    os.makedirs(os.path.dirname(a.out) or ".",exist_ok=True)
    torch.save({"config":vars(c),"model":model.state_dict()},a.out)
    print("Saved Nexora-owned weights:",a.out)

if __name__=="__main__": main()
