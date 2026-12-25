"""Google Programmable Search + safe public-page text extraction."""
import ipaddress, os, socket
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup

TIMEOUT = 12
MAX_PAGE_BYTES = 1_000_000

def _public_http_url(url: str) -> str:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname or p.username or p.password:
        raise ValueError("Only public http/https URLs are allowed.")
    host = p.hostname.lower()
    if host in ("localhost",) or host.endswith((".local", ".internal")):
        raise ValueError("Local and internal hosts are blocked.")
    try:
        addresses = socket.getaddrinfo(host, p.port or (443 if p.scheme == "https" else 80))
        for item in addresses:
            ip = ipaddress.ip_address(item[4][0])
            if not ip.is_global:
                raise ValueError("Private or non-public network addresses are blocked.")
    except socket.gaierror as exc:
        raise ValueError("The website host could not be resolved.") from exc
    return url

def google_search(query: str, limit: int = 5):
    key, cx = os.getenv("GOOGLE_CSE_API_KEY"), os.getenv("GOOGLE_CSE_ID")
    if not key or not cx:
        raise RuntimeError("Google browsing is not configured. Set GOOGLE_CSE_API_KEY and GOOGLE_CSE_ID (Programmable Search Engine).")
    response = requests.get("https://www.googleapis.com/customsearch/v1",
        params={"key": key, "cx": cx, "q": query, "num": max(1, min(limit, 10))},
        timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    return [{"title": x.get("title", ""), "url": x.get("link", ""),
             "snippet": x.get("snippet", "")} for x in payload.get("items", [])]

def read_public_page(url: str):
    safe = _public_http_url(url)
    response = requests.get(safe, timeout=TIMEOUT, stream=True,
        headers={"User-Agent": "Nexora-GPT-Research/0.1"})
    response.raise_for_status()
    content_type = response.headers.get("content-type", "").lower()
    if "text/html" not in content_type and "text/plain" not in content_type:
        raise ValueError("Only public HTML or plain-text pages can be read.")
    chunks, size = [], 0
    for chunk in response.iter_content(16384):
        size += len(chunk)
        if size > MAX_PAGE_BYTES:
            break
        chunks.append(chunk)
    raw = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for node in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        node.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else safe
    text = " ".join(soup.get_text(" ", strip=True).split())
    return {"title": title[:300], "url": safe, "text": text[:12000]}
