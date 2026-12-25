"""Opt-in SQLite store for reviewed public research; never trains automatically."""
import sqlite3
from pathlib import Path

DB = Path("data/nexora_knowledge.sqlite3")

def save_candidate(question: str, title: str, url: str, excerpt: str, consent: bool):
    if not consent:
        raise PermissionError("Explicit opt-in is required before saving research.")
    if not url.startswith(("https://", "http://")):
        raise ValueError("A source URL is required.")
    DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS research
            (id INTEGER PRIMARY KEY, question TEXT, title TEXT, url TEXT UNIQUE,
             excerpt TEXT, reviewed INTEGER DEFAULT 0, created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        con.execute("""INSERT INTO research(question,title,url,excerpt) VALUES(?,?,?,?)
            ON CONFLICT(url) DO UPDATE SET question=excluded.question,
            title=excluded.title, excerpt=excluded.excerpt""",
            (question[:1000], title[:300], url[:2000], excerpt[:6000]))
    return {"saved": True, "reviewed": False,
            "message": "Saved as an unreviewed research candidate. It is not model training data yet."}
