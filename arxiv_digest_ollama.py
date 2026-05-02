"""
arxiv_digest_ollama_v2.py
--------------------------
Fetches yesterday's arXiv papers in two priority groups:
  Priority 1: CAD/multimodal/engineering papers (5 papers)
  Priority 2: General RAG/LLM methodology papers (5 papers)

Summarizes with Ollama and sends a formatted digest to Gmail.

Requirements:
  pip install ollama

Environment variables:
  GMAIL_SENDER       — Gmail address to send FROM
  GMAIL_APP_PASSWORD — Gmail App Password (NOT your regular password)
  GMAIL_RECIPIENT    — address to deliver the digest to

Ollama must be running locally: https://ollama.com
Recommended model: ollama pull llama3.2
"""

import os
import re
import smtplib
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import ollama

# ── Config ────────────────────────────────────────────────────────────────────

ARXIV_CATEGORIES = ["cs.CL", "cs.IR", "cs.LG", "cs.GR", "cs.CV", "cs.RO"]

# Priority 1: CAD/Engineering-specific (high signal for DesignFlowAI)
PRIORITY_1_KEYWORDS = [
    "CAD", "computer-aided design", "parametric design", "CAD automation",
    "CAD model", "CAD generation", "CAD synthesis",
    "geometric modeling", "solid modeling", "B-rep", "boundary representation",
    "STEP file", "mesh generation", "sketch-based modeling",
    "topology optimization", "generative design",
    "design for manufacturing", "DFM", "design for assembly", "DFA",
    "mechanical engineering", "automotive design",
]

# Priority 2: General RAG/LLM methodology
PRIORITY_2_KEYWORDS = [
    "retrieval-augmented", "retrieval augmented", "RAG",
    "large language model", "LLM",
    "in-context learning",
    "transformer",
]

MAX_PAPERS_PER_PRIORITY = 5
OLLAMA_MODEL = "llama3.2"

# ── arXiv Fetcher ─────────────────────────────────────────────────────────────

def fetch_arxiv_papers(target_date: date, keywords: list[str], max_papers: int) -> list[dict]:
    date_str = target_date.strftime("%Y%m%d")
    query_cats = "+OR+".join(f"cat:{c}" for c in ARXIV_CATEGORIES)
    query = (
        f"({query_cats})"
        f"+AND+submittedDate:[{date_str}0000+TO+{date_str}2359]"
    )
    url = (
        "https://export.arxiv.org/api/query"
        f"?search_query={query}&max_results=200"
        "&sortBy=submittedDate&sortOrder=descending"
    )

    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                xml_data = resp.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 4:
                time.sleep(10 * (attempt + 1))
            else:
                raise

    ns = {
        "atom":  "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    root = ET.fromstring(xml_data)
    papers = []

    for entry in root.findall("atom:entry", ns):
        title    = entry.find("atom:title", ns).text.strip().replace("\n", " ")
        abstract = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
        arxiv_id = entry.find("atom:id", ns).text.strip()

        authors = []
        affiliations = []
        for a in entry.findall("atom:author", ns):
            authors.append(a.find("atom:name", ns).text)
            aff = a.find("arxiv:affiliation", ns)
            if aff is not None and aff.text:
                affiliations.append(aff.text.strip())

        combined = (title + " " + abstract).lower()
        if not any(re.search(r'\b' + re.escape(kw.lower()) + r'\b', combined) for kw in keywords):
            continue

        papers.append({
            "id":           arxiv_id,
            "title":        title,
            "authors":      authors,
            "affiliations": list(dict.fromkeys(affiliations)),  # unique, order-preserved
            "abstract":     abstract,
            "url":          arxiv_id,
        })

        if len(papers) >= max_papers:
            break

    return papers


# ── Affiliations from arXiv HTML ──────────────────────────────────────────────

def fetch_affiliations(arxiv_url: str) -> list[str]:
    """Scrape affiliations from the arXiv HTML paper page."""
    arxiv_id = arxiv_url.split("/abs/")[-1]
    html_url = f"https://arxiv.org/html/{arxiv_id}"
    try:
        req = urllib.request.Request(html_url, headers={"User-Agent": "arxiv-digest/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="replace")

        # Limit to the ltx_authors div only
        start = html.find('<div class="ltx_authors">')
        if start == -1:
            return []
        end = html.find('</div>', start)
        block = html[start: end + 6] if end != -1 else html[start: start + 3000]

        # Format 1: numbered footnotes — </sup> Institution
        affs = [a.strip() for a in re.findall(
            r'</sup>\s*([A-Z][^<\n]{3,80}?)(?=\s*,?\s*<sup|\s*<br|\s*</span>|$)',
            block
        )]
        affs = [a for a in affs if a]
        if affs:
            return list(dict.fromkeys(affs))

        # Format 2: plain text lines in a single ltx_personname span
        idx = block.find('class="ltx_personname"')
        if idx == -1:
            return []
        # Start from after the closing > of the opening tag
        tag_end = block.find('>', idx)
        if tag_end == -1:
            return []
        content_start = tag_end + 1
        end_span = block.find('</span>', content_start)
        personname = block[content_start: end_span] if end_span != -1 else block[content_start: content_start + 1000]

        text = re.sub(r'<br[^>]*>', '\n', personname)
        text = re.sub(r'<[^>]+>', '', text)
        text = text.replace('&amp;', '&')

        affs = []
        for line in text.split('\n'):
            line = re.sub(r'^[\d,;\s]+', '', line).strip()
            if not line or len(line) < 4:
                continue
            if '@' in line:
                continue
            if '&' in line:                      # author names joined with &
                continue
            if re.match(r'^[A-Z][a-z]+ [A-Z][a-z]+$', line):  # "Firstname Lastname"
                continue
            affs.append(line)
        return list(dict.fromkeys(affs))
    except Exception:
        return []


# ── Ollama Summarizer ─────────────────────────────────────────────────────────

def summarize_paper(paper: dict) -> str:
    prompt = f"""You are a research assistant helping an ML engineer stay current.

Summarize this arXiv paper in exactly 3 bullet points:
• 🔍 Core contribution (1 sentence)
• ⚙️  Method / approach (1–2 sentences)
• 💡 Key result or takeaway (1 sentence)

Be specific and technical. Skip generic phrases like "this paper proposes".

Title: {paper['title']}

Abstract: {paper['abstract']}

Respond with only the 3 bullet points, nothing else."""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"].strip()


# ── Email Builder ─────────────────────────────────────────────────────────────

def build_paper_section(papers: list[dict], summaries: list[str]) -> str:
    rows = ""
    for paper, summary in zip(papers, summaries):
        authors_str = ", ".join(paper["authors"][:3])
        if len(paper["authors"]) > 3:
            authors_str += f" +{len(paper['authors']) - 3} more"

        affiliations = paper.get("affiliations", [])
        aff_str = " · ".join(affiliations[:3])
        if len(affiliations) > 3:
            aff_str += f" +{len(affiliations) - 3} more"
        aff_html = (
            f"<p style='font-size:11px;color:#9ca3af;margin:2px 0 14px;'>{aff_str}</p>"
            if aff_str else ""
        )

        icons = ["🔍", "⚙️", "💡"]
        bullet_lines = [line.lstrip("•").strip() for line in summary.splitlines() if line.strip()]
        bullet_html = "".join(
            f"<li style='margin-bottom:6px'>"
            f"{icons[i] + ' ' if i < len(icons) and not any(line.startswith(ic) for ic in icons) else ''}"
            f"{line}</li>"
            for i, line in enumerate(bullet_lines)
        )

        rows += f"""
        <div style="
            background:#ffffff;border:1px solid #e5e7eb;
            border-radius:10px;padding:20px 24px;margin-bottom:20px;">
          <h2 style="font-size:16px;margin:0 0 6px;color:#111827;">
            <a href="{paper['url']}" style="color:#2563eb;text-decoration:none;">
              {paper['title']}
            </a>
          </h2>
          <p style="font-size:12px;color:#6b7280;margin:0 0 2px;">{authors_str}</p>
          {aff_html}
          <ul style="font-size:14px;color:#374151;line-height:1.65;padding-left:18px;margin:0;">
            {bullet_html}
          </ul>
        </div>"""
    return rows


def build_email_html(p1_papers: list[dict], p1_summaries: list[str],
                     p2_papers: list[dict], p2_summaries: list[str],
                     target_date: date) -> str:
    date_label = target_date.strftime("%B %d, %Y")
    total_papers = len(p1_papers) + len(p2_papers)

    p1_section = build_paper_section(p1_papers, p1_summaries) if p1_papers else \
        "<p style='color:#6b7280;font-style:italic;padding:20px;'>No papers matched today.</p>"
    
    p2_section = build_paper_section(p2_papers, p2_summaries) if p2_papers else \
        "<p style='color:#6b7280;font-style:italic;padding:20px;'>No papers matched today.</p>"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"></head>
<body style="margin:0;padding:0;background:#f3f4f6;font-family:'Helvetica Neue',Arial,sans-serif;">
  <div style="max-width:680px;margin:32px auto;padding:0 16px;">
    <div style="background:#1e3a5f;border-radius:12px 12px 0 0;padding:24px 28px;">
      <h1 style="color:#ffffff;font-size:22px;margin:0;">📄 Daily LLM & RAG Digest</h1>
      <p style="color:#93c5fd;font-size:13px;margin:6px 0 0;">
        {date_label} · {total_papers} paper(s) · summarized by {OLLAMA_MODEL}
      </p>
    </div>
    
    <div style="padding:24px 0;">
      <div style="background:#10b981;color:#ffffff;padding:12px 20px;border-radius:8px;margin-bottom:16px;">
        <h2 style="margin:0;font-size:16px;font-weight:600;">
          🎯 Priority 1: CAD/Engineering/Multimodal ({len(p1_papers)} papers)
        </h2>
      </div>
      {p1_section}
    </div>

    <div style="padding:24px 0;">
      <div style="background:#3b82f6;color:#ffffff;padding:12px 20px;border-radius:8px;margin-bottom:16px;">
        <h2 style="margin:0;font-size:16px;font-weight:600;">
          📚 Priority 2: General RAG/LLM Methodology ({len(p2_papers)} papers)
        </h2>
      </div>
      {p2_section}
    </div>

    <p style="font-size:11px;color:#9ca3af;text-align:center;margin-top:8px;">
      Powered by arXiv + Ollama ({OLLAMA_MODEL}) · 100% local
    </p>
  </div>
</body></html>"""


def send_email(html: str, target_date: date) -> None:
    sender    = os.environ["GMAIL_SENDER"]
    password  = os.environ["GMAIL_APP_PASSWORD"]
    recipients = [r.strip() for r in os.environ["GMAIL_RECIPIENT"].split(",") if r.strip()]

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"📄 LLM & RAG Digest — {target_date.strftime('%b %d, %Y')}"
    msg["From"]    = sender
    msg["To"]      = ", ".join(recipients)
    msg.attach(MIMEText(html, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.sendmail(sender, recipients, msg.as_string())

    print("Email sent successfully.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    target_date = date.today() - timedelta(days=1)

    print(f"Querying arXiv for {target_date} …")
    
    # Fetch Priority 1 papers
    print("\n🎯 Fetching Priority 1: CAD/Engineering/Multimodal papers…")
    p1_papers = fetch_arxiv_papers(target_date, PRIORITY_1_KEYWORDS, MAX_PAPERS_PER_PRIORITY)
    print(f"Found {len(p1_papers)} Priority 1 paper(s).")

    # Fetch Priority 2 papers (exclude any already in P1)
    print("\n📚 Fetching Priority 2: General RAG/LLM papers…")
    p1_ids = {p["id"] for p in p1_papers}
    p2_candidates = fetch_arxiv_papers(target_date, PRIORITY_2_KEYWORDS, MAX_PAPERS_PER_PRIORITY * 3)
    p2_papers = [p for p in p2_candidates if p["id"] not in p1_ids][:MAX_PAPERS_PER_PRIORITY]
    print(f"Found {len(p2_papers)} Priority 2 paper(s).")

    # Enrich with affiliations from Semantic Scholar
    print("\n🏫 Fetching affiliations…")
    for p in p1_papers + p2_papers:
        p["affiliations"] = fetch_affiliations(p["url"])

    if not p1_papers and not p2_papers:
        print("No papers matched — sending no-results email.")
        html = build_email_html([], [], [], [], target_date)
        send_email(html, target_date)
        return

    # Summarize Priority 1
    p1_summaries = []
    if p1_papers:
        print("\n🤖 Summarizing Priority 1 papers…")
        for i, paper in enumerate(p1_papers, 1):
            print(f"  [{i}/{len(p1_papers)}]: {paper['title'][:60]}…")
            p1_summaries.append(summarize_paper(paper))

    # Summarize Priority 2
    p2_summaries = []
    if p2_papers:
        print("\n🤖 Summarizing Priority 2 papers…")
        for i, paper in enumerate(p2_papers, 1):
            print(f"  [{i}/{len(p2_papers)}]: {paper['title'][:60]}…")
            p2_summaries.append(summarize_paper(paper))

    html = build_email_html(p1_papers, p1_summaries, p2_papers, p2_summaries, target_date)

    # Wait until 7:00 AM before sending
    from datetime import datetime
    send_at = datetime.now().replace(hour=7, minute=0, second=0, microsecond=0)
    wait_secs = (send_at - datetime.now()).total_seconds()
    if wait_secs > 0:
        print(f"Processing done. Waiting {wait_secs:.0f}s until 7:00 AM to send email…")
        time.sleep(wait_secs)

    send_email(html, target_date)


if __name__ == "__main__":
    main()