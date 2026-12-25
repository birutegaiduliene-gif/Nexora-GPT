"""Nexora-GPT API. Uses only this repository's model; no external model APIs."""
import os, re, torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from model import NexoraGPT, NexoraConfig

app=FastAPI(title="Nexora-GPT",version="0.2.0")
device="cuda" if torch.cuda.is_available() else "cpu"
model=None
checkpoint=os.getenv("NEXORA_CHECKPOINT","checkpoints/nexora.pt")

class ChatRequest(BaseModel):
    message:str=Field(min_length=1,max_length=4000)
    max_new_tokens:int=Field(default=160,ge=1,le=400)

def starter_reply(message):
    q=message.strip().lower()
    if re.search(r"\b(hello|hi|hey|hiya)\b",q): return "Hello! I'm Nexora-GPT. It's great to meet you. What would you like to talk about?"
    if "your name" in q or "who are you" in q: return "I'm Nexora-GPT, an independent AI project being built with its own model."
    if "how are you" in q: return "I'm doing well and ready to chat. How are you?"
    if "what can you do" in q: return "I can chat, explain basic concepts, help brainstorm, and answer questions covered by my starter knowledge."
    if "thank" in q: return "You're welcome! What else would you like to know?"
    if re.search(r"\b(bye|goodbye)\b",q): return "Goodbye! Come back whenever you'd like to chat."
    if "joke" in q: return "Why did the computer go to the doctor? It had a virus! Want to hear another?"
    if "2 plus 2" in q or "2+2" in q: return "2 plus 2 equals 4."
    if "capital of france" in q: return "The capital of France is Paris."
    if "capital of lithuania" in q: return "The capital of Lithuania is Vilnius."
    if "what is ai" in q or "what is artificial intelligence" in q: return "Artificial intelligence is software designed to perform tasks that usually require abilities such as understanding language or recognising patterns."
    if "machine learning" in q: return "Machine learning lets a computer learn patterns from examples by adjusting its internal parameters."
    if "neural network" in q: return "A neural network is a computing system made of connected layers that learn patterns from data."
    if "what is training" in q: return "Training means showing a model examples and adjusting its weights so it learns patterns."
    if "what is nexora" in q: return "Nexora-GPT is an independent AI project with its own model architecture and training code."
    if "ask me" in q or "ask a question" in q: return "Sure! What's something new you'd like to learn?"
    if "games" in q: return "Nice! What kind of games do you enjoy playing?"
    if "science" in q: return "That's interesting! Which science topic do you enjoy most?"
    if "help" in q: return "I'll do my best. Tell me what you're working on or what you'd like help with."
    if "sun" in q: return "The Sun is the star at the centre of our solar system. Earth and the other planets orbit it."
    if "sky blue" in q: return "The sky looks blue because air molecules scatter shorter blue wavelengths of sunlight more than longer red wavelengths."
    if "water made of" in q: return "A water molecule contains two hydrogen atoms and one oxygen atom. Its chemical formula is H2O."
    return "That's a good question. My starter knowledge is still limited while my own language model is being trained. Try asking about AI, science, programming, or tell me a little more."

@app.on_event("startup")
def load_model():
    global model
    if not os.path.isfile(checkpoint): return
    saved=torch.load(checkpoint,map_location=device,weights_only=False)
    model=NexoraGPT(NexoraConfig(**saved["config"])).to(device)
    model.load_state_dict(saved["model"]); model.eval()

@app.get("/api/status")
def status():
    return {"name":"Nexora-GPT","model_loaded":model is not None,"starter_mode":model is None,"inference_provider":"local_nexora_model"}

@app.post("/api/chat")
def chat(req:ChatRequest):
    if model is None:
        return {"answer":starter_reply(req.message),"model":"Nexora-GPT","mode":"starter"}
    prompt=("User: "+req.message+"\nNexora:").encode("utf-8")
    idx=torch.tensor([[256,*prompt]],device=device)
    with torch.no_grad(): out=model.generate(idx,req.max_new_tokens)
    generated=out[0,idx.shape[1]:].tolist()
    answer=bytes(t for t in generated if 0<=t<=255).decode("utf-8",errors="replace").split("\nUser:")[0].strip()
    return {"answer":answer or starter_reply(req.message),"model":"Nexora-GPT","mode":"trained"}

@app.get("/")
def home(): return FileResponse("web/index.html")
