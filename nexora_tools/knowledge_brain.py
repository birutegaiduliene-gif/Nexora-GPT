"""Retrieval-first knowledge brain for Nexora. No external model or pretrained weights."""
from __future__ import annotations
import ast
import re
from pathlib import Path
from difflib import SequenceMatcher

STOP={"what","is","a","an","the","of","in","on","for","to","and","do","does","are","how","why","who","tell","me","about","can","you","please","explain","define","your","my","it","with","from","be","we","our","i"}
_WORD=re.compile(r"[a-z0-9]+",re.I)

def tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in STOP and len(w)>1}

def load_pairs(path: str|Path):
    p=Path(path)
    if not p.exists(): return []
    lines=p.read_text(encoding="utf-8").splitlines()
    pairs=[]; question=None
    for line in lines:
        if line.startswith("User: "):
            question=line[6:].strip()
        elif line.startswith("Nexora: ") and question:
            answer=line[8:].strip()
            if question and answer: pairs.append((question,answer))
            question=None
    return pairs

def safe_calculate(question: str):
    """Evaluate only numeric arithmetic expressions; never eval arbitrary Python."""
    raw=question.lower().strip()
    for prefix in ("what is ","calculate ","compute "):
        if raw.startswith(prefix): raw=raw[len(prefix):]
    raw=raw.rstrip(" ?=")
    raw=raw.replace(" plus ","+").replace(" minus ","-").replace(" times ","*").replace(" multiplied by ","*").replace(" divided by ","/")
    raw=raw.replace(" x ","*")
    if not re.fullmatch(r"[0-9.()+*/% \-]+",raw): return None
    try: tree=ast.parse(raw,mode="eval")
    except SyntaxError: return None
    allowed=(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Constant,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.Pow,ast.USub,ast.UAdd)
    if any(not isinstance(n,allowed) for n in ast.walk(tree)): return None
    try:
        # Bound complexity and prevent huge exponentiation.
        for n in ast.walk(tree):
            if isinstance(n,ast.Constant) and (not isinstance(n.value,(int,float)) or abs(n.value)>1e12): return None
            if isinstance(n,ast.Pow) and isinstance(n.right,ast.Constant) and abs(n.right.value)>8: return None
        value=eval(compile(tree,"<nexora-math>","eval"),{"__builtins__":{}},{})
        if isinstance(value,(int,float)) and abs(value)<1e15 and value==value:
            return str(int(value)) if isinstance(value,float) and value.is_integer() else str(value)
    except (ArithmeticError,ValueError,OverflowError,TypeError):
        return None
    return None

class KnowledgeBrain:
    def __init__(self, corpus="data/starter_corpus.txt"):
        self.pairs=load_pairs(corpus)
        self.index=[(q,a,tokens(q)) for q,a in self.pairs]

    def answer(self, question: str):
        math=safe_calculate(question)
        if math is not None:
            return {"answer":math,"confidence":1.0,"source":"safe_calculator","matched_question":None}
        query=tokens(question)
        if not query: return None
        best=None; best_score=0.0
        for original,answer,terms in self.index:
            if not terms: continue
            overlap=len(query & terms)
            precision=overlap/len(query)
            recall=overlap/len(terms)
            f1=(2*precision*recall/(precision+recall)) if precision+recall else 0
            phrase=SequenceMatcher(None," ".join(sorted(query))," ".join(sorted(terms))).ratio()
            score=0.85*precision+0.15*f1
            if score>best_score: best_score,best=score,(original,answer)
        if best is None or best_score<0.60: return None
        return {"answer":best[1],"confidence":round(best_score,3),"source":"Nexora curated starter knowledge","matched_question":best[0]}
