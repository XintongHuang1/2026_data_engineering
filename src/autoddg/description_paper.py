"""Summarize paper text (file, URL, or inline) for dataset-description context."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any
from urllib.error import URLError

from beartype import beartype

from .llm import LLMClient, OpenAICompatibleClient

_SYSTEM = (
    "You help dataset documentation. Summarize the provided scholarly text accurately "
    "and neutrally. Do not fabricate details."
)

_USER_TEMPLATE = """\
Summarize the following paper text for use as context when describing \
an associated tabular dataset.

Focus on:
- Research goal and scientific domain
- How data were collected, curated, or defined (if stated)
- Variables, modalities, cohort, or evaluation setup mentioned
- Scope limits or caveats relevant to downstream reuse

Write 2–4 concise paragraphs in plain English. Only use information supported \
by the text below.

--- Paper text ---
{paper_text}
"""


def _ensure_llm(client: LLMClient | Any) -> LLMClient:
    if isinstance(client, LLMClient):
        return client
    return OpenAICompatibleClient(client)


def _load_paper_text(paper: str | Path, *, max_input_chars: int) -> str:
    raw = str(paper).strip()
    if raw.startswith(("http://", "https://")):
        req = urllib.request.Request(
            raw,
            headers={"User-Agent": "AutoDDG-description-paper/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except URLError as exc:
            raise ValueError(f"Failed to fetch paper URL: {exc}") from exc
        text = body
    else:
        path = Path(paper)
        if path.exists() and path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
        else:
            text = raw
    if len(text) > max_input_chars:
        text = text[:max_input_chars] + "\n\n[... truncated by description_paper ...]"
    return text


@beartype
def description_paper(
    paper: str | Path,
    *,
    client: Any,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_input_chars: int = 100_000,
    summary_words: int = 350,
) -> str:
    """
    Read paper content and return a condensed plain-text summary via the LLM agent.

    ``paper`` may be: a path to a ``.txt`` / ``.md`` file, an ``http(s)`` URL to plain
    text or HTML (HTML is passed as-is; best suited to pasted abstract pages), or raw
    pasted paper text.

    Args:
        paper: File path, URL, or inline paper text.
        client: OpenAI-compatible client (e.g. ``openai.OpenAI(...)``) or an
            :class:`~autoddg.llm.LLMClient` instance (e.g. from a local LLM setup).
        model_name: Chat model id for summarization.
        temperature: Sampling temperature for the summarization call.
        max_input_chars: Maximum characters of paper text before truncation.
        summary_words: Soft cap communicated to the model (prompt hint).

    Returns:
        Summary text suitable to concatenate into ``dataset_profile`` or similar.
    """

    llm = _ensure_llm(client)
    paper_text = _load_paper_text(paper, max_input_chars=max_input_chars)
    if not paper_text.strip():
        return ""

    user_content = _USER_TEMPLATE.format(paper_text=paper_text)
    extra = (
        f"\n\nAim for at most roughly {summary_words} words "
        "unless the source is very short."
    )

    response = llm.chat_completions_create(
        model=model_name,
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user_content + extra},
        ],
        temperature=float(temperature),
    )
    content = response["choices"][0]["message"]["content"]
    return (content or "").strip()


__all__ = ["description_paper"]
