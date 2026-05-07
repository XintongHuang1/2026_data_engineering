"""Sample images from a folder (no metadata) and draft a dataset description via a vision LLM."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import base64
import mimetypes
import random
import struct
from pathlib import Path
from typing import Any

from beartype import beartype

# Official-style reference for manual comparison (e.g. CIFAR-100). Not sent to the model by default.
CIFAR100_REFERENCE_DESCRIPTION = (
    "CIFAR-100 is a small-scale image classification dataset consisting of 60,000 color images "
    "of size 32×32. The dataset is divided into 50,000 training images and 10,000 test images. "
    "It contains 100 fine-grained classes, each with 600 images, and these classes are grouped "
    "into 20 coarse superclasses. Each image is associated with both a fine label and a coarse "
    "label, enabling hierarchical classification tasks."
)

DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")

_SYSTEM_PROMPT_CHUNK = (
    "You see random images from ONE unknown folder (no filenames, captions, or labels). "
    "Extract only conservative, visually grounded facts. Max ~8 SHORT bullets:\n"
    "- Approximate spatial extent if obvious (e.g. tiny thumbnails vs larger frames); RGB vs grayscale.\n"
    "- Whether imagery looks object-centric / iconic views suitable for classification-style tasks.\n"
    "- Very coarse recurring themes at silhouette level ONLY (e.g. vehicles, animals, ships)—no rare species, "
    "no narrative scenes like beaches/ports unless unmistakable.\n"
    "- Diversity vs repetition across samples.\n"
    "FORBIDDEN: exact image counts, train/test splits, class hierarchies, benchmark dataset names, "
    "fine-grained labels, or speculative storytelling.\n"
    "End with CHUNK_FACTS: one terse sentence (≤35 words)."
)

_MERGE_CHUNKS_SYSTEM = (
    "Merge disjoint visual chunk notes from the same unknown image folder into ONE intermediate memo. "
    "Keep it compact (≤12 lines): reconcile agreements/conflicts; drop speculative specifics; "
    "retain only evidence-backed observations. No markdown tables. No invented statistics."
)

_CATALOG_FINAL_SYSTEM = (
    "Turn noisy visual notes into a highly condensed dataset catalog blurb. Match the tone of formal "
    "dataset summaries (declarative, informational, compact)—without naming any real benchmark or copying "
    "unknown numeric facts.\n"
    "Hard rules:\n"
    "- Total output ≤120 words.\n"
    "- Main body: ONE flowing paragraph of 2–4 short sentences (like encyclopedic dataset descriptions).\n"
    "- Explicitly hedge where facts are unknowable (splits, exact cardinality, label taxonomy)—say they "
    "cannot be determined from visuals alone.\n"
    "- Mention color imagery (e.g. RGB) and approximate resolution ONLY if inferable; prefer phrases such "
    "'low-resolution color thumbnails/patches' when pixels are blocky.\n"
    "- Semantic scope must stay coarse (multi-category object-centric imagery); ban rare species names "
    "and cinematic scene prose unless visually undeniable.\n"
    "- Then a blank line, then exactly one line starting with DATASET_DESCRIPTION: containing a single "
    "ultra-tight sentence restating the essentials (≤40 words)."
)

_CATALOG_FINAL_SYSTEM_WITH_STRUCTURE = (
    "Turn visual notes into a condensed dataset catalog blurb, incorporating the verified structural "
    "facts provided at the top of the user message.\n"
    "Hard rules:\n"
    "- Total output ≤140 words.\n"
    "- Lead with structural facts (image count, resolution, etc.) that are KNOWN—state them confidently.\n"
    "- Follow with visually-grounded observations from the notes.\n"
    "- Hedge ONLY where facts genuinely cannot be determined (label taxonomy, train/test splits, "
    "task annotations—unless folder structure implies them).\n"
    "- Main body: ONE flowing paragraph of 3–5 short sentences.\n"
    "- Semantic scope: stay coarse but DO mention the breadth of scene types if images are diverse.\n"
    "- Then a blank line, then exactly one line:\n"
    "  DATASET_DESCRIPTION: <single tight sentence ≤45 words that includes scale and content scope>"
)

_CATALOG_FINAL_SYSTEM_WITH_REF = (
    "You are writing a dataset catalog blurb. The REFERENCE DESCRIPTION is the authoritative source "
    "of truth—treat every fact it states (scale, task types, categories, annotations) as correct and "
    "lead with them. The visual notes are secondary: use them ONLY to add texture about appearance, "
    "scene diversity, or visual style that the reference does not already cover.\n"
    "Hard rules:\n"
    "- Total output ≤140 words.\n"
    "- PRIORITY 1 – Reference facts: restate them accurately in your own words (do NOT copy verbatim). "
    "Never contradict or downplay them with folder-level observations (e.g. if the reference says "
    "330K images, do NOT report the folder sample count as the dataset size).\n"
    "- PRIORITY 2 – Visual enrichment: add scene diversity, color/resolution characteristics, or "
    "subject variety ONLY if they add new information not in the reference.\n"
    "- Main body: ONE flowing paragraph of 3–5 short sentences.\n"
    "- Hedge ONLY where the reference is genuinely silent and visual evidence is ambiguous.\n"
    "- Then a blank line, then exactly one line:\n"
    "  DATASET_DESCRIPTION: <single tight sentence ≤45 words covering official scale, tasks, and content>"
)


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    if mime and mime.startswith("image/"):
        return mime
    suf = path.suffix.lower()
    if suf == ".png":
        return "image/png"
    if suf in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suf == ".webp":
        return "image/webp"
    return "application/octet-stream"


def _read_image_size(path: Path) -> tuple[int, int] | None:
    """Read (width, height) from JPEG/PNG file header without PIL."""
    try:
        data = path.read_bytes()
        suf = path.suffix.lower()
        if suf == ".png":
            if data[:8] == b"\x89PNG\r\n\x1a\n":
                w, h = struct.unpack(">II", data[16:24])
                return w, h
        elif suf in {".jpg", ".jpeg"}:
            i = 2
            while i < len(data) - 9:
                if data[i] != 0xFF:
                    break
                marker = data[i + 1]
                if marker in (0xC0, 0xC1, 0xC2):
                    h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                    return w, h
                length = struct.unpack(">H", data[i + 2 : i + 4])[0]
                i += 2 + length
    except Exception:
        pass
    return None


def collect_folder_metadata(
    root: Path,
    all_paths: list[Path],
    *,
    size_sample: int = 30,
) -> dict[str, Any]:
    """Extract structural metadata from a folder without sending images to an LLM.

    Collects facts that are **certain** (not visual guesses):
    - Total image count
    - Subdirectory structure and per-directory counts
    - File naming pattern (numeric IDs vs arbitrary names)
    - Numeric ID range (hints at dataset scale when IDs are sequential)
    - Actual image resolutions from a small random sample

    Args:
        root: Folder being described.
        all_paths: All collected image paths (from :func:`collect_image_paths`).
        size_sample: How many files to open for resolution profiling.

    Returns:
        Dict of structural facts suitable for passing to :func:`format_folder_context`.
    """
    meta: dict[str, Any] = {"total_images": len(all_paths)}

    # ── subdirectory structure ──────────────────────────────────────────────
    subdir_counts: dict[str, int] = {}
    for p in all_paths:
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            rel_parts = (p.name,)
        subdir = rel_parts[0] if len(rel_parts) > 1 else ""
        subdir_counts[subdir] = subdir_counts.get(subdir, 0) + 1

    meta["subdirectories"] = {k: v for k, v in subdir_counts.items() if k}
    meta["flat"] = len(meta["subdirectories"]) == 0

    # ── file naming pattern ─────────────────────────────────────────────────
    stems = [p.stem for p in all_paths]
    numeric_stems = [s for s in stems if s.isdigit()]
    numeric_ratio = len(numeric_stems) / max(len(stems), 1)
    meta["naming_pattern"] = "numeric_id" if numeric_ratio > 0.8 else "mixed"

    if meta["naming_pattern"] == "numeric_id" and numeric_stems:
        ids = [int(s) for s in numeric_stems]
        meta["id_min"] = min(ids)
        meta["id_max"] = max(ids)
        meta["id_digits"] = len(numeric_stems[0])

    # ── resolution profiling ───────────────────────────────────────────────
    sample_for_size = random.sample(all_paths, min(size_sample, len(all_paths)))
    sizes: list[tuple[int, int]] = []
    for p in sample_for_size:
        s = _read_image_size(p)
        if s:
            sizes.append(s)

    if sizes:
        widths  = [s[0] for s in sizes]
        heights = [s[1] for s in sizes]
        meta["resolution_sample_count"] = len(sizes)
        meta["width_min"]  = min(widths)
        meta["width_max"]  = max(widths)
        meta["height_min"] = min(heights)
        meta["height_max"] = max(heights)
        meta["width_median"]  = sorted(widths)[len(widths) // 2]
        meta["height_median"] = sorted(heights)[len(heights) // 2]
        # uniform if all within ±10% of median
        w_med, h_med = meta["width_median"], meta["height_median"]
        uniform = all(
            abs(w - w_med) / max(w_med, 1) < 0.10
            and abs(h - h_med) / max(h_med, 1) < 0.10
            for w, h in sizes
        )
        meta["resolution_uniform"] = uniform

    return meta


def format_folder_context(meta: dict[str, Any]) -> str:
    """Format structural metadata as a concise context block for the LLM.

    Returns a multi-line string to be prepended to the user message so the
    model can treat these facts as ground truth rather than visual guesses.
    """
    lines: list[str] = ["=== FOLDER STRUCTURE (verified, not visual guesses) ==="]

    lines.append(f"Total images in folder : {meta['total_images']:,}")

    # subdirectory structure
    subdirs = meta.get("subdirectories", {})
    if subdirs:
        lines.append(f"Subdirectories ({len(subdirs)}):")
        for name, count in sorted(subdirs.items(), key=lambda x: -x[1])[:10]:
            lines.append(f"  {name}/  ({count:,} images)")
        if len(subdirs) > 10:
            lines.append(f"  … and {len(subdirs) - 10} more subdirectories")
    else:
        lines.append("Layout: flat (all images in one directory, no category subfolders)")

    # naming pattern
    if meta.get("naming_pattern") == "numeric_id":
        id_min = meta.get("id_min", "?")
        id_max = meta.get("id_max", "?")
        digits = meta.get("id_digits", "?")
        lines.append(
            f"Filenames: {digits}-digit zero-padded numeric IDs "
            f"(range {id_min:,} – {id_max:,})"
        )
    else:
        lines.append("Filenames: mixed / non-numeric naming")

    # resolution
    if "width_median" in meta:
        w, h = meta["width_median"], meta["height_median"]
        wmin, wmax = meta["width_min"], meta["width_max"]
        hmin, hmax = meta["height_min"], meta["height_max"]
        if meta.get("resolution_uniform"):
            lines.append(f"Resolution : uniform ~{w}×{h} px")
        else:
            lines.append(
                f"Resolution : varies  width {wmin}–{wmax} px, height {hmin}–{hmax} px  "
                f"(median {w}×{h})"
            )

    lines.append("=== END FOLDER STRUCTURE ===")
    return "\n".join(lines)


def _image_content_part(path: Path, *, detail: str) -> dict[str, Any]:
    raw = path.read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    mime = _guess_mime(path)
    url = f"data:{mime};base64,{b64}"
    return {"type": "image_url", "image_url": {"url": url, "detail": detail}}


@beartype
def collect_image_paths(
    root: str | Path,
    *,
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    recursive: bool = True,
) -> list[Path]:
    """Return sorted paths under ``root`` whose suffix matches ``extensions``."""
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise ValueError(f"Not a directory: {root_path}")
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    paths: list[Path] = []
    iterator = root_path.rglob("*") if recursive else root_path.iterdir()
    for p in iterator:
        if p.is_file() and p.suffix.lower() in ext_set:
            paths.append(p)
    paths.sort()
    return paths


@beartype
def sample_image_paths(
    paths: list[Path],
    sample_size: int,
    *,
    seed: int | None = 42,
) -> list[Path]:
    """Uniformly sample up to ``sample_size`` paths without replacement."""
    if sample_size <= 0:
        return []
    if len(paths) <= sample_size:
        return list(paths)
    rng = random.Random(seed)
    return rng.sample(paths, sample_size)


@beartype
def describe_image_subset_chunk(
    client: Any,
    image_paths: list[Path],
    *,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.15,
    detail: str = "low",
    folder_context: str = "",
) -> str:
    """
    One multimodal LLM call over ``image_paths`` (subset already chosen).

    ``client`` must be OpenAI-compatible (``client.chat.completions.create``).

    Args:
        folder_context: Verified structural facts string from
            :func:`format_folder_context`. Prepended to the user message so
            the model can treat these as ground truth rather than guesses.
    """
    if not image_paths:
        return ""

    intro = (
        f"You are given {len(image_paths)} sample images from the same image folder. "
        "Follow the system instructions."
    )
    if folder_context:
        intro = folder_context + "\n\n" + intro

    user_parts: list[dict[str, Any]] = [{"type": "text", "text": intro}]
    for p in image_paths:
        user_parts.append(_image_content_part(p, detail=detail))

    resp = client.chat.completions.create(
        model=model_name,
        temperature=float(temperature),
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT_CHUNK},
            {"role": "user", "content": user_parts},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def _finalize_catalog_paragraph(
    client: Any,
    merged_notes: str,
    *,
    model_name: str,
    temperature: float,
    folder_context: str = "",
    original_description: str = "",
) -> str:
    """Single text-only pass: compress notes into short catalog-style prose.

    Args:
        folder_context: Verified structural facts (from :func:`format_folder_context`).
        original_description: Optional reference description. When provided the model
            may use it to fill in task purpose, label taxonomy, or other facts that
            cannot be inferred from visuals alone.
    """
    merged_notes = merged_notes.strip()
    if not merged_notes:
        return ""

    # ── build user content ─────────────────────────────────────────────────
    parts: list[str] = []
    if folder_context:
        parts.append(folder_context)
    if original_description:
        parts.append(
            "=== REFERENCE DESCRIPTION (use for non-visual facts only) ===\n"
            + original_description.strip()
            + "\n=== END REFERENCE DESCRIPTION ==="
        )
    parts.append("Visual notes derived from random image samples:\n\n" + merged_notes)
    user_content = "\n\n".join(parts)

    # ── pick system prompt ─────────────────────────────────────────────────
    if original_description:
        system_prompt = _CATALOG_FINAL_SYSTEM_WITH_REF
    elif folder_context:
        system_prompt = _CATALOG_FINAL_SYSTEM_WITH_STRUCTURE
    else:
        system_prompt = _CATALOG_FINAL_SYSTEM

    resp = client.chat.completions.create(
        model=model_name,
        temperature=float(temperature),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


@beartype
def merge_visual_chunk_summaries(
    client: Any,
    chunk_summaries: list[str],
    *,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.15,
    folder_context: str = "",
    original_description: str = "",
) -> str:
    """Merge chunk notes, then always reflow into a short catalog-style paragraph."""
    if not chunk_summaries:
        return ""

    fin_temp = min(float(temperature), 0.12)

    if len(chunk_summaries) == 1:
        merged_notes = chunk_summaries[0].strip()
    else:
        joined = "\n\n---\n\n".join(
            f"CHUNK {i + 1}:\n{s}" for i, s in enumerate(chunk_summaries)
        )
        resp = client.chat.completions.create(
            model=model_name,
            temperature=fin_temp,
            messages=[
                {"role": "system", "content": _MERGE_CHUNKS_SYSTEM},
                {
                    "role": "user",
                    "content": "Merge these partial visual summaries:\n\n" + joined,
                },
            ],
        )
        merged_notes = (resp.choices[0].message.content or "").strip()

    return _finalize_catalog_paragraph(
        client,
        merged_notes,
        model_name=model_name,
        temperature=fin_temp,
        folder_context=folder_context,
        original_description=original_description,
    )


@beartype
def describe_image_folder(
    root: str | Path,
    *,
    client: Any,
    model_name: str = "gpt-4o-mini",
    sample_size: int = 24,
    seed: int | None = 42,
    max_images_per_llm_call: int = 12,
    temperature: float = 0.15,
    detail: str = "low",
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    recursive: bool = True,
    use_folder_structure: bool = True,
    original_description: str = "",
) -> str:
    """
    Randomly sample images under ``root``, run vision model(s), return one dataset description.

    Large folders are handled in chunks of ``max_images_per_llm_call``, then merged text-only.

    When ``use_folder_structure=True`` (default), structural metadata (total image
    count, file naming patterns, image resolutions) is automatically extracted
    from the folder and injected into the prompts as verified facts—not visual
    guesses—significantly improving completeness for large flat-directory datasets.

    Args:
        root: Folder containing images only (no labels required).
        client: OpenAI-compatible client (e.g. ``OpenAI()``).
        model_name: Vision-capable chat model id.
        sample_size: How many images to draw from the folder.
        seed: RNG seed for reproducible sampling; ``None`` for nondeterministic sampling.
        max_images_per_llm_call: Vision batch size per API call (cost/latency tradeoff).
        temperature: Sampling temperature.
        detail: OpenAI image ``detail``: ``\"low\"`` or ``\"high\"``.
        extensions: Allowed file suffixes.
        recursive: If True, scan subfolders.
        use_folder_structure: If True, extract and inject structural metadata
            (image count, resolution stats, naming pattern) into prompts.
        original_description: Optional reference description for the dataset. When
            provided, the model may use it to fill in non-visual facts (task purpose,
            annotation types, label taxonomy) that cannot be inferred from images alone.
            Leave empty (default) for a purely visual, reference-free description.

    Returns:
        Plain-text dataset description from visual evidence only.
    """
    root_path = Path(root).expanduser().resolve()
    all_paths = collect_image_paths(root_path, extensions=extensions, recursive=recursive)
    if not all_paths:
        raise ValueError(f"No images found under {root!s} with extensions {extensions}")

    # ── structural context ──────────────────────────────────────────────────
    folder_context = ""
    if use_folder_structure:
        meta = collect_folder_metadata(root_path, all_paths)
        folder_context = format_folder_context(meta)

    sampled = sample_image_paths(all_paths, sample_size, seed=seed)
    cap = max(1, max_images_per_llm_call)
    chunks: list[list[Path]] = [sampled[i : i + cap] for i in range(0, len(sampled), cap)]

    partials: list[str] = []
    for chunk in chunks:
        partials.append(
            describe_image_subset_chunk(
                client,
                chunk,
                model_name=model_name,
                temperature=temperature,
                detail=detail,
                folder_context=folder_context,
            )
        )

    return merge_visual_chunk_summaries(
        client,
        partials,
        model_name=model_name,
        temperature=temperature,
        folder_context=folder_context,
        original_description=original_description,
    )


_CONSENSUS_FINAL_SYSTEM = (
    "You receive several independent catalog-style descriptions of the SAME image folder, "
    "each produced from a different random sample of images. Your task is to synthesize them "
    "into ONE authoritative final description.\n"
    "Hard rules:\n"
    "- Total output ≤140 words.\n"
    "- Keep only facts that appear across MULTIPLE descriptions; discard details found in only one.\n"
    "- Main body: ONE flowing paragraph of 2–4 short sentences.\n"
    "- Hedge where facts are inconsistent or unknowable (splits, exact counts, label taxonomy).\n"
    "- Mention color imagery and resolution ONLY when consistently reported.\n"
    "- Semantic scope must stay coarse; no rare species names or cinematic scene prose.\n"
    "- Then a blank line, then exactly one line:\n"
    "  DATASET_DESCRIPTION: <ultra-tight consensus sentence ≤40 words>"
)

_CONSENSUS_FINAL_SYSTEM_WITH_REF = (
    "You receive several independent catalog-style descriptions of the SAME image folder "
    "plus a REFERENCE DESCRIPTION. Produce ONE authoritative final description.\n"
    "Priority order (highest first):\n"
    "1. REFERENCE DESCRIPTION — treat all its facts as ground truth (official scale, task types, "
    "category counts, annotation details). Restate them accurately in your own words. NEVER let "
    "folder-level observations override reference facts (e.g. if reference states 330K images, "
    "do NOT use the folder sample count as the dataset size).\n"
    "2. VISUAL CONSENSUS — facts consistently reported across MULTIPLE independent descriptions "
    "(scene diversity, color, resolution, subject variety). Use only to enrich, not to contradict.\n"
    "3. HEDGE or OMIT — anything inconsistent across runs and absent from the reference.\n"
    "Hard rules:\n"
    "- Total output ≤140 words.\n"
    "- Main body: ONE flowing paragraph of 3–5 short sentences.\n"
    "- Then a blank line, then exactly one line:\n"
    "  DATASET_DESCRIPTION: <single tight sentence ≤45 words covering official scale, tasks, and content>"
)


@beartype
def synthesize_final_description(
    client: Any,
    descriptions: list[str],
    *,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.1,
    original_description: str = "",
) -> str:
    """Merge N independent catalog descriptions into one consensus final description.

    Useful after a stability experiment: pass the main description plus every
    per-seed description to obtain a single authoritative blurb that retains
    only consistently observed facts.

    Args:
        client: OpenAI-compatible client.
        descriptions: List of full catalog-style descriptions to synthesize.
        model_name: Text model to use for synthesis.
        temperature: Sampling temperature (keep low for deterministic output).
        original_description: Optional reference description. When provided the
            model directly uses it for non-visual facts (task types, label taxonomy,
            official scale) rather than relying solely on consensus across runs.

    Returns:
        Final synthesized dataset description string.
    """
    if not descriptions:
        return ""
    if len(descriptions) == 1 and not original_description:
        return descriptions[0].strip()

    numbered = "\n\n---\n\n".join(
        f"DESCRIPTION {i + 1}:\n{d.strip()}" for i, d in enumerate(descriptions)
    )

    if original_description:
        system_prompt = _CONSENSUS_FINAL_SYSTEM_WITH_REF
        user_content = (
            "=== REFERENCE DESCRIPTION (use for non-visual facts only) ===\n"
            + original_description.strip()
            + "\n=== END REFERENCE DESCRIPTION ===\n\n"
            + "Independent descriptions to synthesize:\n\n"
            + numbered
        )
    else:
        system_prompt = _CONSENSUS_FINAL_SYSTEM
        user_content = "Independent descriptions to synthesize:\n\n" + numbered

    resp = client.chat.completions.create(
        model=model_name,
        temperature=float(temperature),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


__all__ = [
    "CIFAR100_REFERENCE_DESCRIPTION",
    "DEFAULT_IMAGE_EXTENSIONS",
    "collect_folder_metadata",
    "collect_image_paths",
    "describe_image_folder",
    "describe_image_subset_chunk",
    "format_folder_context",
    "merge_visual_chunk_summaries",
    "sample_image_paths",
    "synthesize_final_description",
]

# Stability / consistency eval (seed-drift experiment) lives in the companion
# module :mod:`autoddg.image_folder_stability` to keep this file non-invasive.


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Describe an image folder via OpenAI vision.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "img_data" / "cifar10_images",
        help="Root folder of images",
    )
    parser.add_argument("--sample-size", type=int, default=24)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--print-reference", action="store_true", help="Print CIFAR-100 reference")
    parser.add_argument(
        "--stability",
        action="store_true",
        help="After the main description, run a seed-drift stability experiment.",
    )
    parser.add_argument(
        "--stability-runs",
        type=int,
        default=5,
        metavar="N",
        help="Number of independent runs for the stability experiment (default: 5).",
    )
    parser.add_argument(
        "--stability-judge-llm",
        action="store_true",
        help="Ask the LLM to rate theme consistency in the stability report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help="Save all results (description + optional stability report) to this JSON file.",
    )
    parser.add_argument(
        "--original-description",
        type=str,
        default="",
        metavar="TEXT",
        help=(
            "Optional reference description for the dataset. When provided, the model "
            "may use it to fill in non-visual facts (task purpose, annotation types, "
            "label taxonomy). Leave unset for a purely visual, reference-free description."
        ),
    )
    args = parser.parse_args()

    import json
    import os

    from openai import OpenAI

    # key = os.environ.get("OPENAI_API_KEY", "")
    key = "YOUR_KEY_HERE"
    if not key:
        raise SystemExit("Set OPENAI_API_KEY")
    client = OpenAI(api_key=key)

    text = describe_image_folder(
        args.root,
        client=client,
        model_name=args.model,
        sample_size=args.sample_size,
        original_description=args.original_description,
    )
    print(text)
    if args.print_reference:
        print("\n--- REFERENCE (not model output) ---\n")
        print(CIFAR100_REFERENCE_DESCRIPTION)

    output_data: dict = {
        "root": str(args.root),
        "model": args.model,
        "sample_size": args.sample_size,
        "original_description": args.original_description or None,
        "description": text,
        "stability": None,
    }

    if args.stability:
        import importlib.util as _ilu
        import sys as _sys
        _here = Path(__file__).resolve().parent
        if str(_here) not in _sys.path:
            _sys.path.insert(0, str(_here))
        _stability_path = _here / "image_folder_stability.py"
        _spec = _ilu.spec_from_file_location("image_folder_stability", _stability_path)
        _mod = _ilu.module_from_spec(_spec)  # type: ignore[arg-type]
        _sys.modules["image_folder_stability"] = _mod
        _spec.loader.exec_module(_mod)  # type: ignore[union-attr]
        run_stability_experiment = _mod.run_stability_experiment

        print(f"\n--- STABILITY EXPERIMENT ({args.stability_runs} runs) ---\n")
        report = run_stability_experiment(
            args.root,
            client=client,
            n_runs=args.stability_runs,
            model_name=args.model,
            sample_size=args.sample_size,
            judge_with_llm=args.stability_judge_llm,
            original_description=args.original_description,
        )
        print(report)

        output_data["stability"] = {
            "n_runs": args.stability_runs,
            "judge_with_llm": args.stability_judge_llm,
            "drift_score": report.drift_score,
            "consistency_label": report.consistency_label,
            "llm_verdict": report.llm_verdict,
            "llm_reason": report.llm_reason,
            "runs": [
                {
                    "seed": r.seed,
                    "theme": r.theme,
                    "description": r.description,
                }
                for r in report.runs
            ],
        }

        # Synthesize a consensus final description from all available descriptions
        all_descriptions = [text] + [r.description for r in report.runs]
        print(f"\n--- FINAL CONSENSUS DESCRIPTION ({len(all_descriptions)} sources) ---\n")
        final_description = synthesize_final_description(
            client,
            all_descriptions,
            model_name=args.model,
            original_description=args.original_description,
        )
        print(final_description)
        output_data["final_description"] = final_description
    else:
        output_data["final_description"] = None

    if args.output is not None:
        out_path = args.output
    else:
        out_path = Path(__file__).resolve().parents[2] / "image_dataset_description" / "results.json"

    # Merge with existing file if present so multiple invocations accumulate
    existing: list = []
    if out_path.exists():
        try:
            with out_path.open("r", encoding="utf-8") as _f:
                _loaded = json.load(_f)
                existing = _loaded if isinstance(_loaded, list) else [_loaded]
        except (json.JSONDecodeError, OSError):
            existing = []

    existing.append(output_data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as _f:
        json.dump(existing, _f, ensure_ascii=False, indent=2)
    print(f"\n[saved] Results appended to {out_path}")


if __name__ == "__main__":
    _cli()
