"""MCP server for the CS P556 lecture slides.

Tools:
- search_lectures: semantic search over the course slides (local data from Part 1)
- list_lectures: the lectures in the course and their titles (local data)
- arxiv_search: search arXiv for papers (public API, no key needed)

Run by an MCP client over stdio, e.g. Gemini CLI. Do not print() to stdout:
stdout carries the MCP protocol messages.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests
from mcp.server.mcpserver import MCPServer
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

with open(DATA_DIR / "chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)
embeddings = np.load(DATA_DIR / "embeddings.npy")
embedder = SentenceTransformer(EMBED_MODEL, device="cpu")

mcp = MCPServer("p556-lectures")


@mcp.tool()
def search_lectures(query: str, k: int = 4) -> str:
    """Search the lecture slides of the CS P556 machine learning course (lectures 2-16).
    Use this for any question about what the course, a lecture, or the instructor covers.
    Returns the matching slide text with lecture and page numbers to cite."""
    q = embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
    scores = embeddings @ q
    top = np.argsort(-scores)[:k]

    results = []
    for i in top:
        c = chunks[i]
        results.append(f"[Lecture {c['lecture']} ({c['title']}), page {c['page']}] {c['text']}")
    return "\n\n".join(results)


@mcp.tool()
def list_lectures() -> str:
    """List the lectures of the CS P556 machine learning course with their titles."""
    titles = {}
    for c in chunks:
        titles[c["lecture"]] = c["title"]
    return "\n".join(f"Lecture {n}: {titles[n]}" for n in sorted(titles))


@mcp.tool()
def arxiv_search(topic: str, max_results: int = 3) -> str:
    """Search arXiv for research papers on a topic. Returns title, authors, date,
    link and the start of the abstract for each paper."""
    response = requests.get(
        "https://export.arxiv.org/api/query",
        params={"search_query": f"all:{topic}", "max_results": max_results},
        timeout=20,
    )
    response.raise_for_status()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(response.text)
    papers = []
    for entry in root.findall("atom:entry", ns):
        title = " ".join(entry.find("atom:title", ns).text.split())
        authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]
        date = entry.find("atom:published", ns).text[:10]
        link = entry.find("atom:id", ns).text
        summary = " ".join(entry.find("atom:summary", ns).text.split())
        if len(summary) > 400:
            summary = summary[:400] + "..."
        papers.append(
            f"{title}\nAuthors: {', '.join(authors[:3])}{' et al.' if len(authors) > 3 else ''}\n"
            f"Published: {date}\nLink: {link}\nAbstract: {summary}"
        )

    if not papers:
        return f"No arXiv papers found for '{topic}'."
    return "\n\n".join(papers)


if __name__ == "__main__":
    mcp.run("stdio")
