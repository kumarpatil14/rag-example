# PDF Chat RAG

A small command-line RAG app that answers questions about a PDF using local
Ollama models. PDF text and chat requests stay on your machine.

## Requirements

- Python 3.9 or newer
- [Ollama](https://ollama.com/) installed and running

Pull the chat and embedding models:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

By default, the app opens `emp.pdf` in the current folder. Ask questions at the
`You:` prompt. Answers cite PDF page numbers. Type `exit` to end the chat.
Pass a different PDF path when needed, for example `python main.py .\other.pdf`.

To use different models or Ollama settings:

```powershell
python main.py --chat-model llama3.2 --embedding-model nomic-embed-text --top-k 4 --ollama-url http://localhost:11434
```

This starter extracts selectable text from PDFs; scanned/image-only PDFs need
OCR before they can be queried. The extracted passages are indexed in memory
each time the app starts.