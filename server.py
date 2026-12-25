"""Local inference API. Loads only checkpoints trained by this Nexora repository."""
import os, torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from model import NexoraGPT, NexoraConfig

app=FastAPI(title="Nexora-GPT",version="0.1.0")
device="cuda" if torch.cuda.is_available() else "cpu"
model=None
checkpoint=os.getenv("NEXORA_CHECKPOINT","checkpoints/nexora.pt")

class ChatRequest(BaseModel):
    message:str=Field(min_length=1,max_length=4000)
    max_new_tokens:int=Field(default=160,ge=1,le=400)

@app.on_event("startup")
def load_model():
    global model
    if not os.path.isfile(checkpoint): return
    saved=torch.load(checkpoint,map_location=device,weights_only=False)
    model=NexoraGPT(NexoraConfig(**saved["config"])).to(device)
    model.load_state_dict(saved["model"]); model.eval()

@app.get("/api/status")
def status():
    return {"name":"Nexora-GPT","model_loaded":model is not None,"inference_provider":"local_nexora_model"}

@app.post("/api/chat")
def chat(req:ChatRequest):
    if model is None: raise HTTPException(503,"Nexora's own model has not been trained yet. Train it locally first.")
    prompt=("User: "+req.message+"\nNexora:").encode("utf-8")
    idx=torch.tensor([[256,*prompt]],device=device)
    with torch.no_grad(): out=model.generate(idx,req.max_new_tokens)
    generated=out[0,idx.shape[1]:].tolist()
    answer=bytes(t for t in generated if 0<=t<=255).decode("utf-8",errors="replace").split("\nUser:")[0].strip()
    return {"answer":answer,"model":"Nexora-GPT"}

@app.get("/")
def home(): return FileResponse("web/index.html")
