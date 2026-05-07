"""
Stability / consistency evaluation for image-folder descriptions.

Run :func:`describe_image_folder` N times with different RNG seeds and
measure how much the output *theme* drifts across runs.

High drift suggests the model is filling in narrative details that go
beyond visual evidence—useful as a qualitative **consistency** dimension
in an eval suite.

Typical usage::

    from openai import OpenAI
    from autoddg.image_folder_stability import run_stability_experiment

    report = run_stability_experiment(
        "/path/to/images",
        client=OpenAI(),
        n_runs=5,
    )
    print(report)          # human-readable summary
    print(report.drift_score)   # float in [0, 1]
"""

# ruff: noqa: E501

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beartype import beartype

try:
    from .image_folder_description import DEFAULT_IMAGE_EXTENSIONS, describe_image_folder
except ImportError:
    from image_folder_description import DEFAULT_IMAGE_EXTENSIONS, describe_image_folder  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_DATASET_DESCRIPTION_RE = re.compile(
    r"DATASET_DESCRIPTION\s*:\s*(.+)", re.IGNORECASE
)


def _extract_theme(text: str) -> str:
    """Pull the DATASET_DESCRIPTION sentence out of a description.

    Falls back to the first non-empty line when the sentinel is absent
    (e.g. if the model deviated from format).
    """
    m = _DATASET_DESCRIPTION_RE.search(text)
    if m:
        return m.group(1).strip()
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return text.strip()


def _tokenise(sentence: str) -> set[str]:
    """Lowercase, strip punctuation, return non-empty word tokens."""
    tokens = re.findall(r"[a-z0-9]+", sentence.lower())
    # Remove common stop-words that add noise to Jaccard
    _STOP = {
        "a", "an", "the", "and", "or", "of", "in", "is", "are", "it",
        "its", "with", "for", "to", "from", "by", "be", "as", "that",
        "this", "these", "those", "can", "not", "no",
    }
    return {t for t in tokens if t not in _STOP}


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two token sets; returns 1.0 if both empty."""
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def _mean_pairwise_jaccard(themes: list[str]) -> float:
    """Average Jaccard over all unique pairs of theme sentences."""
    n = len(themes)
    if n <= 1:
        return 1.0
    token_sets = [_tokenise(t) for t in themes]
    total, pairs = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            total += _jaccard(token_sets[i], token_sets[j])
            pairs += 1
    return total / pairs if pairs else 1.0


_CONSISTENCY_JUDGE_SYSTEM = (
    "You are given a list of short 'theme' sentences, each extracted from an "
    "independent description of the SAME image folder produced with a different "
    "random sample.  Judge how consistently the descriptions agree on the folder's "
    "visual content.\n"
    "Reply with EXACTLY two lines:\n"
    "VERDICT: <one of: high_consistency | moderate_drift | high_drift>\n"
    "REASON: <≤25 words explaining the main point of agreement or disagreement>"
)


# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------


@dataclass
class StabilityRunResult:
    """Result from a single run within a stability experiment."""

    seed: int
    description: str
    theme: str  # DATASET_DESCRIPTION line (or first line if absent)


@dataclass
class StabilityReport:
    """Aggregated result from N stability runs.

    Attributes:
        runs: Individual run outputs.
        drift_score: ``1 – mean_pairwise_jaccard`` over theme sentences.
            Ranges from 0 (perfectly consistent vocabulary) to 1 (no shared
            words at all).  Values ≥ 0.6 suggest substantial theme drift.
        consistency_label: Human-readable tier based on ``drift_score``.
        llm_verdict: Optional LLM-generated verdict string (set when
            ``judge_with_llm=True`` is passed to :func:`run_stability_experiment`).
        llm_reason: Optional one-line explanation from the LLM judge.
    """

    runs: list[StabilityRunResult] = field(default_factory=list)
    drift_score: float = 0.0
    consistency_label: str = ""
    llm_verdict: str = ""
    llm_reason: str = ""

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def themes(self) -> list[str]:
        return [r.theme for r in self.runs]

    @property
    def seeds(self) -> list[int]:
        return [r.seed for r in self.runs]

    def __str__(self) -> str:
        lines: list[str] = [
            "=" * 60,
            "Image-Folder Description Stability Report",
            f"  Runs       : {len(self.runs)}",
            f"  Seeds      : {self.seeds}",
            f"  Drift score: {self.drift_score:.3f}  ({self.consistency_label})",
        ]
        if self.llm_verdict:
            lines.append(f"  LLM verdict: {self.llm_verdict}")
        if self.llm_reason:
            lines.append(f"  LLM reason : {self.llm_reason}")
        lines.append("-" * 60)
        for i, run in enumerate(self.runs, 1):
            lines.append(f"  Run {i} (seed={run.seed}):")
            lines.append(f"    Theme: {run.theme}")
        lines.append("=" * 60)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM-based consistency judge (optional)
# ---------------------------------------------------------------------------


@beartype
def judge_consistency_llm(
    client: Any,
    themes: list[str],
    *,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> tuple[str, str]:
    """Ask an LLM to rate theme consistency.

    Returns:
        ``(verdict, reason)`` where *verdict* is one of
        ``"high_consistency"``, ``"moderate_drift"``, or ``"high_drift"``.
    """
    if not themes:
        return ("", "")

    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(themes))
    resp = client.chat.completions.create(
        model=model_name,
        temperature=float(temperature),
        messages=[
            {"role": "system", "content": _CONSISTENCY_JUDGE_SYSTEM},
            {"role": "user", "content": "Theme sentences:\n\n" + numbered},
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()

    verdict, reason = "", ""
    for line in raw.splitlines():
        if line.upper().startswith("VERDICT:"):
            verdict = line.split(":", 1)[1].strip()
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
    return (verdict, reason)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

_DRIFT_LABEL_THRESHOLDS: list[tuple[float, str]] = [
    (0.30, "high consistency"),
    (0.60, "moderate drift"),
    (1.01, "high drift"),
]


def _drift_label(score: float) -> str:
    for threshold, label in _DRIFT_LABEL_THRESHOLDS:
        if score < threshold:
            return label
    return "high drift"


@beartype
def run_stability_experiment(
    root: str | Path,
    *,
    client: Any,
    n_runs: int = 5,
    seeds: list[int] | None = None,
    model_name: str = "gpt-4o-mini",
    sample_size: int = 24,
    max_images_per_llm_call: int = 12,
    temperature: float = 0.15,
    detail: str = "low",
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    recursive: bool = True,
    judge_with_llm: bool = False,
    judge_model: str = "gpt-4o-mini",
    original_description: str = "",
) -> StabilityReport:
    """Run ``describe_image_folder`` N times with different seeds and report drift.

    Each run draws a fresh random sample from the folder using a distinct seed,
    then the DATASET_DESCRIPTION themes are compared pairwise via Jaccard
    similarity.  The resulting ``drift_score`` (0 = consistent, 1 = fully
    drifted) gives a qualitative *consistency* signal.

    Args:
        root: Image folder to evaluate (passed through to
            :func:`~autoddg.image_folder_description.describe_image_folder`).
        client: OpenAI-compatible client.
        n_runs: How many independent runs to perform.
        seeds: Explicit list of RNG seeds (length must equal ``n_runs`` when
            provided).  Defaults to ``[0, 1, …, n_runs-1]``.
        model_name: Vision-capable model id forwarded to each describe call.
        sample_size: Images drawn per run.
        max_images_per_llm_call: Chunk size per vision API call.
        temperature: LLM sampling temperature.
        detail: OpenAI image detail level.
        extensions: Allowed image suffixes.
        recursive: Recurse into subdirectories.
        judge_with_llm: If ``True``, make an extra LLM call to rate consistency.
        judge_model: Model used for the optional LLM judge step.
        original_description: Optional reference description forwarded to each
            :func:`~autoddg.image_folder_description.describe_image_folder` call.

    Returns:
        :class:`StabilityReport` with per-run results and aggregated metrics.

    Raises:
        ValueError: If ``seeds`` length does not match ``n_runs``.
    """
    if seeds is None:
        seeds = list(range(n_runs))
    if len(seeds) != n_runs:
        raise ValueError(
            f"len(seeds)={len(seeds)} must equal n_runs={n_runs}"
        )

    run_results: list[StabilityRunResult] = []
    for seed in seeds:
        description = describe_image_folder(
            root,
            client=client,
            model_name=model_name,
            sample_size=sample_size,
            seed=seed,
            max_images_per_llm_call=max_images_per_llm_call,
            temperature=temperature,
            detail=detail,
            extensions=extensions,
            recursive=recursive,
            original_description=original_description,
        )
        run_results.append(
            StabilityRunResult(
                seed=seed,
                description=description,
                theme=_extract_theme(description),
            )
        )

    themes = [r.theme for r in run_results]
    similarity = _mean_pairwise_jaccard(themes)
    drift = round(1.0 - similarity, 4)

    report = StabilityReport(
        runs=run_results,
        drift_score=drift,
        consistency_label=_drift_label(drift),
    )

    if judge_with_llm:
        verdict, reason = judge_consistency_llm(
            client, themes, model_name=judge_model, temperature=0.0
        )
        report.llm_verdict = verdict
        report.llm_reason = reason

    return report


__all__ = [
    "StabilityRunResult",
    "StabilityReport",
    "judge_consistency_llm",
    "run_stability_experiment",
]
