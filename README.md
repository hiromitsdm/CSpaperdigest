# CS Paper Digest

A daily arXiv paper digest that fetches, summarizes, and emails you the most relevant CS papers — 100% local using [Ollama](https://ollama.com).

## What it does

Every day it:
1. Fetches yesterday's papers from arXiv across `cs.CL`, `cs.IR`, `cs.LG`, `cs.GR`, `cs.CV`, `cs.RO`
2. Filters by two priority groups:
   - **Priority 1** — CAD, geometric modeling, generative design, and multimodal engineering papers
   - **Priority 2** — General RAG and LLM methodology papers
3. Summarizes each paper into 3 bullet points using a local Ollama model
4. Sends a formatted HTML email digest at 7:00 AM

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally with `llama3.2` pulled:
  ```
  ollama pull llama3.2
  ```
- A Gmail account with an [App Password](https://support.google.com/accounts/answer/185833) enabled

## Setup

```bash
pip install -r requirements.txt
```

Set the following environment variables (e.g. in a `.env` file or your shell):

```bash
export GMAIL_SENDER=you@gmail.com
export GMAIL_APP_PASSWORD=your_app_password
export GMAIL_RECIPIENT=recipient@example.com
```

> **Never commit your credentials.** The script reads them from environment variables at runtime.

## Usage

```bash
python arxiv_digest_ollama.py
```

The script processes papers immediately and waits until 7:00 AM to send the email. Run it at startup or via a cron job (e.g. `0 5 * * * python /path/to/arxiv_digest_ollama.py`).

## Customization

| Variable | Description |
|---|---|
| `ARXIV_CATEGORIES` | arXiv category codes to search |
| `PRIORITY_1_KEYWORDS` | Keywords for high-priority papers |
| `PRIORITY_2_KEYWORDS` | Keywords for general papers |
| `MAX_PAPERS_PER_PRIORITY` | Max papers per group (default: 5) |
| `OLLAMA_MODEL` | Ollama model name (default: `llama3.2`) |
