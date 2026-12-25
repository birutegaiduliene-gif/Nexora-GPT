"""Nexora-GPT API. Own model only; research and specialist tools are separate."""
import os, re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from nexora_tools.web_research import google_search, read_public_page
from nexora_tools.code_lab import inspect_python
from nexora_tools.mesh_engine import make_cube, validate_mesh
from nexora_tools.knowledge_store import save_candidate
from nexora_tools.knowledge_brain import KnowledgeBrain

try:
    import torch
    from model import NexoraGPT, NexoraConfig
except ImportError:
    torch = None
    NexoraGPT = NexoraConfig = None

app=FastAPI(title="Nexora-GPT",version="0.4.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
device="cuda" if torch is not None and torch.cuda.is_available() else "cpu"
model=None
brain=KnowledgeBrain(os.getenv('NEXORA_CORPUS','data/starter_corpus.txt'))
checkpoint=os.getenv("NEXORA_CHECKPOINT","checkpoints/nexora.pt")

class ChatRequest(BaseModel):
    message:str=Field(min_length=1,max_length=4000)
    max_new_tokens:int=Field(default=160,ge=1,le=400)
class BrowseRequest(BaseModel):
    query:str=Field(min_length=2,max_length=500)
    read_pages:bool=True
    limit:int=Field(default=5,ge=1,le=10)
class CodeRequest(BaseModel):
    source:str=Field(min_length=1,max_length=50000)
class CubeRequest(BaseModel):
    size:float=Field(default=1.0,ge=0.01,le=1000)
class KnowledgeRequest(BaseModel):
    question:str=Field(min_length=1,max_length=1000)
    title:str=Field(min_length=1,max_length=300)
    url:str=Field(min_length=8,max_length=2000)
    excerpt:str=Field(min_length=1,max_length=6000)
    consent:bool=False
class MeshValidationRequest(BaseModel):
    vertices:list
    faces:list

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
    if torch is None or NexoraGPT is None or not os.path.isfile(checkpoint): return
    try:
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        model=NexoraGPT(NexoraConfig(**saved["config"])).to(device)
        model.load_state_dict(saved["model"]); model.eval()
    except Exception as exc:
        print("Nexora checkpoint not loaded:",str(exc))

@app.get("/healthz")
def healthz(): return {"ok":True,"service":"Nexora-GPT"}

@app.get("/api/status")
def status():
    return {"name":"Nexora-GPT","model_loaded":model is not None,"starter_mode":model is None,"knowledge_entries":len(brain.pairs),"brain":"retrieval-first",
            "inference_provider":"local_nexora_model",
            "capabilities":{"web_research":bool(os.getenv("GOOGLE_CSE_API_KEY") and os.getenv("GOOGLE_CSE_ID")),
                            "code_inspection":True,"procedural_mesh_engine":True,
                            "research_learning":"opt-in review queue; no automatic model training"}}

@app.post("/api/browse")
def browse(req:BrowseRequest):
    try: results=google_search(req.query,req.limit)
    except RuntimeError as exc: raise HTTPException(status_code=503,detail=str(exc))
    except Exception as exc: raise HTTPException(status_code=502,detail="Google search failed: "+str(exc)[:300])
    pages=[]
    if req.read_pages:
        for item in results[:3]:
            try: pages.append(read_public_page(item["url"]))
            except Exception as exc: pages.append({"title":item["title"],"url":item["url"],"error":str(exc)[:200],"text":item["snippet"]})
    return {"query":req.query,"provider":"Google Programmable Search","results":results,"pages":pages,
            "note":"Research excerpts are not automatically treated as verified facts or model training data."}

@app.post("/api/code/inspect")
def code_inspect(req:CodeRequest):
    try: return inspect_python(req.source)
    except ValueError as exc: raise HTTPException(status_code=400,detail=str(exc))
@app.post("/api/mesh/cube")
def mesh_cube(req:CubeRequest): return make_cube(req.size)
@app.post("/api/mesh/validate")
def mesh_validate(req:MeshValidationRequest):
    try: return validate_mesh(req.vertices,req.faces)
    except ValueError as exc: raise HTTPException(status_code=400,detail=str(exc))
@app.post("/api/knowledge/candidate")
def knowledge_candidate(req:KnowledgeRequest):
    try: return save_candidate(req.question,req.title,req.url,req.excerpt,req.consent)
    except PermissionError as exc: raise HTTPException(status_code=403,detail=str(exc))
    except ValueError as exc: raise HTTPException(status_code=400,detail=str(exc))
@app.post("/api/chat")
def chat(req:ChatRequest):
    known=brain.answer(req.message)
    if known is not None:
        return {"answer":known["answer"],"model":"Nexora-GPT","mode":"knowledge","confidence":known["confidence"],"source":known["source"],"matched_question":known["matched_question"]}
    if model is None:
        return {"answer":"I don't have a reliable answer for that yet. Try rephrasing it, or use Browse so I can look for sources. I won't make up an answer.","model":"Nexora-GPT","mode":"unknown","confidence":0.0}
    prompt=("User: "+req.message+"\nNexora:").encode("utf-8")
    idx=torch.tensor([[256,*prompt]],device=device)
    with torch.no_grad(): out=model.generate(idx,req.max_new_tokens)
    generated=out[0,idx.shape[1]:].tolist()
    answer=bytes(t for t in generated if 0<=t<=255).decode("utf-8",errors="replace").split("\nUser:")[0].strip()
    return {"answer":answer or "I could not produce a reliable answer. Please try rephrasing or check sources.","model":"Nexora-GPT","mode":"trained","confidence":None}
@app.get("/")
def home(): return {"service":"Nexora-GPT API","health":"/healthz","status":"/api/status"}
