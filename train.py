"""Train Nexora-GPT from scratch on a UTF-8 conversation corpus."""
import argparse, os, random, torch
from model import NexoraGPT, NexoraConfig

BOS, EOS = 256, 257

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="data/starter_corpus.txt")
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--out",default="checkpoints/nexora.pt")
    a=p.parse_args()
    if not os.path.isfile(a.data): raise SystemExit("Training text file not found: "+a.data)
    raw=open(a.data,encoding="utf-8").read()
    # Repeating the small starter dialogue set helps this tiny experiment see examples.
    ids=torch.tensor([BOS,*raw.encode("utf-8"),EOS],dtype=torch.long)
    c=NexoraConfig()
    if len(ids)<c.block_size+2: raise SystemExit("Training corpus is too short.")
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42); random.seed(42)
    model=NexoraGPT(c).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate)
    model.train()
    for step in range(1,a.steps+1):
        starts=torch.randint(0,len(ids)-c.block_size-1,(a.batch_size,))
        x=torch.stack([ids[s:s+c.block_size] for s in starts]).to(device)
        y=torch.stack([ids[s+1:s+c.block_size+1] for s in starts]).to(device)
        _,loss=model(x,y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step==1 or step%50==0:
            print(f"step {step}/{a.steps} loss={loss.item():.4f}",flush=True)
    os.makedirs(os.path.dirname(a.out) or ".",exist_ok=True)
    torch.save({"config":vars(c),"model":model.state_dict(),"training_steps":a.steps,"corpus":a.data},a.out)
    print("Saved Nexora-owned checkpoint:",a.out,flush=True)

if __name__=="__main__": main()
