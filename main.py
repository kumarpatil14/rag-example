import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pypdf import PdfReader


@dataclass
class Passage:
    page: int
    text: str
    embedding: list[float]


def post_json(base_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(
            f"Could not connect to Ollama at {base_url}. Is Ollama running?"
        ) from error


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return [chunk for chunk in chunks if chunk]


def read_pdf(path: Path, chunk_size: int, overlap: int) -> list[tuple[int, str]]:
    reader = PdfReader(str(path))
    passages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        passages.extend(
            (page_number, chunk)
            for chunk in split_text(text, chunk_size, overlap)
        )
    if not passages:
        raise ValueError("No extractable text found in the PDF.")
    return passages


def embed_texts(
    base_url: str, model: str, texts: list[str]
) -> list[list[float]]:
    result = post_json(base_url, "/api/embed", {"model": model, "input": texts})
    embeddings = result.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise RuntimeError("Ollama returned an unexpected embedding response.")
    return embeddings


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise RuntimeError("Embedding dimensions do not match.")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def retrieve(
    base_url: str,
    embedding_model: str,
    passages: list[Passage],
    question: str,
    top_k: int,
) -> list[Passage]:
    query_embedding = embed_texts(base_url, embedding_model, [question])[0]
    ranked = sorted(
        passages,
        key=lambda passage: cosine_similarity(passage.embedding, query_embedding),
        reverse=True,
    )
    return ranked[:top_k]


def answer_question(
    base_url: str,
    chat_model: str,
    history: list[dict[str, str]],
    question: str,
    sources: list[Passage],
) -> str:
    context = "\n\n".join(
        f"[Page {passage.page}] {passage.text}" for passage in sources
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Answer the user's question using only the supplied PDF excerpts. "
                "Cite supporting claims with the page marker exactly as shown, "
                "for example [Page 2]. If the excerpts do not contain the answer, "
                "say that you could not find it in the PDF. Do not invent citations."
            ),
        },
        *history,
        {
            "role": "user",
            "content": f"PDF excerpts:\n{context}\n\nQuestion: {question}",
        },
    ]
    result = post_json(
        base_url,
        "/api/chat",
        {"model": chat_model, "messages": messages, "stream": False},
    )
    message = result.get("message", {}).get("content")
    if not isinstance(message, str):
        raise RuntimeError("Ollama returned an unexpected chat response.")
    return message.strip()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ask questions about a PDF using a local Ollama model."
    )
    parser.add_argument(
        "pdf",
        type=Path,
        nargs="?",
        default=Path("emp.pdf"),
        help="Path to a text-based PDF file (default: emp.pdf)",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--chat-model", default="llama3.2")
    parser.add_argument("--embedding-model", default="nomic-embed-text")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    if not args.pdf.is_file():
        parser.error(f"PDF file does not exist: {args.pdf}")
    if args.top_k < 1 or args.chunk_size < 1 or not 0 <= args.overlap < args.chunk_size:
        parser.error("Require top-k >= 1 and 0 <= overlap < chunk-size.")

    try:
        raw_passages = read_pdf(args.pdf, args.chunk_size, args.overlap)
        print(f"Indexing {len(raw_passages)} PDF passages...")
        embeddings = embed_texts(
            args.ollama_url,
            args.embedding_model,
            [text for _, text in raw_passages],
        )
        passages = [
            Passage(page, text, embedding)
            for (page, text), embedding in zip(raw_passages, embeddings)
        ]
        print(f"Ready. Ask questions about {args.pdf.name}; type 'exit' to quit.")

        history: list[dict[str, str]] = []
        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue

            sources = retrieve(
                args.ollama_url,
                args.embedding_model,
                passages,
                question,
                args.top_k,
            )
            answer = answer_question(
                args.ollama_url, args.chat_model, history, question, sources
            )
            print(f"\nAssistant: {answer}")
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
            history = history[-6:]
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())