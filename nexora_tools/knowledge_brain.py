"""Retrieval-first reasoning brain for Nexora. No external model or pretrained weights."""
from __future__ import annotations

import ast
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

STOP = {
    "what", "is", "a", "an", "the", "of", "in", "on", "for", "to", "and",
    "do", "does", "are", "how", "why", "who", "tell", "me", "about", "can",
    "you", "please", "explain", "define", "your", "my", "it", "with", "from",
    "be", "we", "our", "i", "could", "would", "should", "please", "simply",
}
_WORD = re.compile(r"[a-z0-9]+", re.I)
ALIASES = {
    "coding": "programming", "codng": "programming", "code": "programming", "coded": "programming",
    "planetary": "planet", "planets": "planet", "stars": "star",
    "computers": "computer", "pcs": "computer", " maths": "math",
    "ai": "artificialintelligence", "ml": "machinelearning",
    "cpu": "processor", "processors": "processor",
    "web": "internet", "online": "internet",
    "kilometres": "kilometer", "kilometers": "kilometer",
}

def tokens(text: str) -> set[str]:
    words = {w for w in _WORD.findall(text.lower()) if w not in STOP and len(w) > 1}
    return {ALIASES.get(w, w) for w in words}

def load_pairs(path: str | Path):
    p = Path(path)
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()
    pairs = []
    question = None
    for line in lines:
        if line.startswith("User: "):
            question = line[6:].strip()
        elif line.startswith("Nexora: ") and question:
            answer = line[8:].strip()
            if question and answer:
                pairs.append((question, answer))
            question = None
    return pairs

def _safe_expression(raw: str):
    """Parse a tightly bounded arithmetic expression without arbitrary Python."""
    raw = raw.strip().replace("^", "**")
    if not raw or len(raw) > 120 or not re.fullmatch(r"[0-9.()+*/% *-]+", raw):
        return None
    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError:
        return None
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add,
               ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
               ast.USub, ast.UAdd)
    if any(not isinstance(node, allowed) for node in ast.walk(tree)):
        return None
    try:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and (
                not isinstance(node.value, (int, float)) or abs(node.value) > 1e12
            ):
                return None
            if isinstance(node, ast.Pow):
                if not isinstance(node.right, ast.Constant) or abs(node.right.value) > 8:
                    return None
        value = eval(compile(tree, "<nexora-math>", "eval"), {"__builtins__": {}}, {})
        if isinstance(value, (int, float)) and math.isfinite(value) and abs(value) < 1e15:
            return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
    except (ArithmeticError, ValueError, OverflowError, TypeError):
        return None
    return None

def safe_calculate(question: str):
    """Handle basic arithmetic, percentages, and square roots safely."""
    raw = question.lower().strip().rstrip(" ?=")
    root = re.search(r"(?:square root of|sqrt\s*\(?)(\d+(?:\.\d+)?)\)?$", raw)
    if root:
        number = float(root.group(1))
        value = math.sqrt(number)
        return str(int(value)) if value.is_integer() else str(round(value, 10))
    percent = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)$", raw)
    if percent:
        value = float(percent.group(1)) * float(percent.group(2)) / 100
        return str(int(value)) if value.is_integer() else str(value)
    for prefix in ("what is ", "calculate ", "compute ", "solve "):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    replacements = (
        (" multiplied by ", "*"), (" divided by ", "/"),
        (" plus ", "+"), (" minus ", "-"), (" times ", "*"),
        (" to the power of ", "**"), (" power of ", "**"),
        (" x ", "*"),
    )
    for old, new in replacements:
        raw = raw.replace(old, new)
    return _safe_expression(raw)

def _similarity(query: set[str], terms: set[str]) -> float:
    if not query or not terms:
        return 0.0
    # Exact overlap plus typo-tolerant matching for misspelled user questions.
    matched = set(query & terms)
    remaining_terms = terms - matched
    for word in query - matched:
        candidates = [(SequenceMatcher(None, word, candidate).ratio(), candidate)
                      for candidate in remaining_terms if min(len(word), len(candidate)) >= 4]
        if candidates:
            score, candidate = max(candidates)
            if score >= 0.82:
                matched.add(candidate)
                remaining_terms.remove(candidate)
    precision = len(matched) / len(query)
    recall = len(matched) / len(terms)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    # Query coverage matters most: users often phrase a short question differently.
    return 0.82 * precision + 0.18 * f1

class KnowledgeBrain:
    def __init__(self, corpus="data/starter_corpus.txt"):
        self.pairs = load_pairs(corpus)
        self.index = [(q, a, tokens(q)) for q, a in self.pairs]

    def answer(self, question: str):
        result = safe_calculate(question)
        if result is not None:
            return {"answer": result, "confidence": 1.0,
                    "source": "Nexora safe reasoning calculator", "matched_question": None}
        query = tokens(question)
        if not query:
            return None
        ranked = []
        for original, answer, terms in self.index:
            score = _similarity(query, terms)
            if score:
                ranked.append((score, original, answer))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0], reverse=True)
        best_score, original, answer = ranked[0]
        # Refuse ambiguous/weak matches instead of returning an unrelated fact.
        if best_score < 0.60:
            return None
        if len(ranked) > 1 and best_score - ranked[1][0] < 0.035 and ranked[1][2] != answer:
            return None
        return {"answer": answer, "confidence": round(best_score, 3),
                "source": "Nexora curated starter knowledge", "matched_question": original}
