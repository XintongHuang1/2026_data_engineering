# AutoDDG: Automated Dataset Description Generation using Large Language Models

> **Automated Dataset Description Generation** using LLMs  
> Supports multiple data sources: NYC APIs, local images, CSV datasets

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [CLI Parameters](#cli-parameters)
6. [Project Structure](#project-structure)
7. [Data Processing Flows](#data-processing-flows)
8. [Technical Implementation](#technical-implementation)
9. [Output Structure](#output-structure)
10. [Evaluation Metrics](#evaluation-metrics)
11. [Examples](#examples)
12. [Performance Notes](#performance-notes)
13. [Troubleshooting](#troubleshooting)
14. [Changelog & Verification](#changelog--verification)
15. [How to Cite](#how-to-cite)
16. [License](#license)

---

## Overview

AutoDDG is a framework for automatically generating **comprehensive, accurate, readable, and concise dataset descriptions** using large language models. The system provides a modular, end-to-end pipeline for:

1. **Dataset Processing** - Generate descriptions from CSV data (NYU Violet, NYC Open Data APIs)
2. **Image Processing** - Generate descriptions from image folders
3. **Quality Evaluation** - Score descriptions using BERTScore, ROUGE, and LLM-based metrics

### Key Features

- **Parallel Independent Pipelines** - Dataset and image processing run independently
- **Multiple Data Sources** - Support for APIs (NYU, NYC) and local data (images, CSVs)
- **Flexible Processing Modes** - Single source, multiple sources, or all at once
- **Concurrent Processing** - ThreadPoolExecutor-based parallel execution
- **Quality Metrics** - BERTScore, ROUGE, LLM Judge, Completeness, Conciseness, Readability
- **Vision LLM Support** - Generate descriptions from image samples using GPT-4o-mini
- **Reproducible** - Seed-based sampling for consistent results

---

## Architecture

Two completely independent pipelines run in parallel:

```
End-to-End Pipeline
│
├─ Dataset Processing (NYU/NYC APIs)
│  ├─ Crawl → Parse CSV → Profile → Generate Descriptions
│  ├─ Evaluation with/without README mode
│  └─ Output: ./data/{dataset_id}/
│
└─ Image Processing (img_data folder) [INDEPENDENT]
   ├─ Crawl image folders → Collect paths → Sample images
   ├─ Vision LLM API calls → Generate descriptions
   └─ Output: ./img_output/{folder_id}/
```

### Three Data Sources

| Source | Input | Processing Type | Output |
|--------|-------|-----------------|--------|
| **NYU Violet** | CSV data from API | Dataset description | `./data/` |
| **NYC Open Data** | CSV data from API | Dataset description | `./data/` |
| **img_data** | Local image folders | Image description | `./img_output/` |

### Execution Flow

```
┌─────────────────────────────────────────────────────────────┐
│              end_to_end_new.py (Main Entry)                  │
└─────────────────────────────────────────────────────────────┘
                              │
                ┌─────────────┼─────────────┐
                │             │             │
                ▼             ▼             ▼
        ┌───────────┐  ┌───────────┐  ┌────────────┐
        │   NYU     │  │    NYC    │  │   Image    │
        │ Violet    │  │ Open Data │  │   Data     │
        │   API     │  │    API    │  │  (local)   │
        └─────┬─────┘  └─────┬─────┘  └─────┬──────┘
              │              │              │
              └──────┬───────┘              │
                     ▼                      ▼
          ┌──────────────────┐  ┌──────────────────┐
          │StreamingAutoddg  │  │ ImageFolderProc  │
          │   Processor      │  │                  │
          └────────┬─────────┘  └────────┬─────────┘
                   ▼                     ▼
            (with/without README)  (sample size, seed)
                   └──────────┬──────────┘
                              ▼
              ┌─────────────────────────────────┐
              │   Results Aggregation & Summary │
              └─────────────────────────────────┘
```

---

## Installation

### Prerequisites
- Python 3.10+
- OpenAI API key

### Setup

```bash
# Clone and navigate to project
cd AutoDDG-main

# Install the package with dependencies
pip install -e .
# or with uv:
uv sync --extra local-llm

# Set OpenAI API key (Linux/Mac)
export OPENAI_API_KEY="sk-your-actual-key"
```

For Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
$env:OPENAI_API_KEY="sk-your-actual-key"
```

### Verify Installation
```bash
python verify_imports.py
```

Expected output:
```
Starting import verification...
  models              OK
  crawlers            OK
  processor           OK
  image_processor     OK
  evaluator           OK
Results: 5 passed, 0 failed
```

> [!CAUTION]
> A **PyPI release** of `AutoDDG` will soon be available. The `git+https` install method will be deprecated in favor of the PyPI index.

---

## Quick Start

### Option 1: Process NYU Violet Datasets
```bash
python end_to_end_new.py --source nyu-violet --num-datasets 5 --workers 4
```

### Option 2: Process NYC Open Data
```bash
python end_to_end_new.py --source nyc-open-data --num-datasets 5 --workers 4
```

### Option 3: Process Local Images
```bash
python end_to_end_new.py --source img_data --num-datasets 5 --workers 4
```

### Option 4: Process All Sources
```bash
python end_to_end_new.py --source all --num-datasets 10 --workers 4 --mode both
```

### Option 5: Compare Processing Modes (with/without README)
```bash
python end_to_end_new.py --source nyu-violet --num-datasets 10 --mode both
```

### Recommended First-Run Sequence

```powershell
# 1. Verify environment
python verify_imports.py

# 2. Test each source individually
python end_to_end_new.py --source nyu-violet --num-datasets 1 --workers 2
python end_to_end_new.py --source nyc-open-data --num-datasets 1
python end_to_end_new.py --source img_data --num-datasets 1

# 3. Full run
python end_to_end_new.py --source all --num-datasets 10 --workers 4
```

### Using AutoDDG as a Library

```python
from openai import OpenAI
from autoddg import AutoDDG

client = OpenAI(api_key="sk-...")
autoddg = AutoDDG(client=client, model_name="gpt-4o-mini")

sample_csv = """Case_ID,Age,BMI
C3L-00004,72,22.8
C3L-00010,30,34.15
"""

prompt, description = autoddg.describe_dataset(dataset_sample=sample_csv)
print(description)
```

#### Using a Local LLM

```python
from autoddg import AutoDDG

autoddg = AutoDDG(
    client=None,
    model_name="Qwen/Qwen2.5-7B-Instruct",
    use_local_llm=True,
    local_llm_device="cuda",
    local_llm_dtype="bfloat16",
)
prompt, description = autoddg.describe_dataset(dataset_sample=sample_csv)
```

---

## CLI Parameters

### Core Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--source` | str | nyu-violet | Data source: `nyu-violet`, `nyc-open-data`, `img_data`, or `all` |
| `--num-datasets` | int | 10 | Number of datasets/folders to process |
| `--workers` | int | 4 | Number of concurrent workers (max 8 recommended) |
| `--api-key` | str | env var | OpenAI API key (uses `OPENAI_API_KEY` if not provided) |

### Dataset Processing Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--mode` | str | with-readme | `with-readme`, `without-readme`, or `both` |
| `--random-seed` | int | None | NYC random sampling seed |
| `--socrata-token` | str | env var | Socrata app token for NYC Open Data |
| `--nyc-sample-size` | int | auto | Number of datasets to sample (NYC) |
| `--nyc-pool-size` | int | 120 | Total pool size for random sampling (NYC) |

### Image Processing Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--image-sample-size` | int | 24 | Number of images to sample per folder |
| `--image-seed` | int | 42 | Random seed for reproducible sampling |
| `--img-data-dir` | str | ./img_data | Path to image data directory |

---

## Project Structure

```
.
├── end_to_end_new.py           ← Main entry point
├── processor.py                ← Dataset processing (CSV → descriptions)
├── image_processor.py          ← Image processing (images → descriptions)
├── crawlers.py                 ← Data source crawlers (NYU, NYC, local)
├── models.py                   ← Data models (ProcessingResult, ImageProcessingResult)
├── evaluator.py                ← Evaluation metrics (BERTScore, ROUGE, LLM Judge)
├── verify_imports.py           ← Import verification script
├── test_bertscore_fix.py       ← BERTScore verification script
├── src/
│   └── autoddg/                ← AutoDDG package source code
│       ├── image_folder_description.py
│       ├── image_folder_stability.py
│       ├── autoddg.py
│       ├── description/
│       ├── evaluation/
│       ├── profiling/
│       ├── topic/
│       └── utils/
├── examples/                   ← Example datasets
├── data/                       ← Output: dataset descriptions
├── img_data/                   ← Input: image folders to process
└── img_output/                 ← Output: image descriptions
```

### Module Responsibilities

| File | Responsibility | Status |
|------|----------------|--------|
| `processor.py` | CSV dataset processing | Dataset-only (image code removed) |
| `image_processor.py` | Image folder processing | Independent pipeline |
| `crawlers.py` | Data source crawlers | No changes needed |
| `models.py` | Data models | Separate `ProcessingResult` / `ImageProcessingResult` |
| `evaluator.py` | Scoring functions | Enhanced with BERTScore CPU fix |
| `end_to_end_new.py` | Main entry point | Supports 3 independent sources |

---

## Data Processing Flows

### Dataset Processing Pipeline

```
CSV String (from API)
  ↓
DataFrame Parsing & Profiling
  ↓
Data Analysis (statistical features, data types)
  ↓
Topic Generation (identifying key themes)
  ↓
Semantic Analysis (embeddings, relationships)
  ↓
Description Generation (AutoDDG + GPT-4o-mini)
  ↓
Search-Optimized Description
  ↓
Quality Evaluation
  │  ├─ Accuracy: BERTScore, ROUGE, LLM Judge
  │  └─ Quality: Completeness, Conciseness, Readability
  ↓
Result Saving (./data/{dataset_id}/)
```

### Image Processing Pipeline

```
Image Folder (img_data/{folder_name}/)
  ↓
Collect Image Paths (recursive, all supported formats)
  ↓
Random Sampling (seed-based for reproducibility)
  ↓
[Optional] Folder structure metadata extraction
  ├─ Total image count, subdirectory structure
  ├─ File naming patterns, numeric ID range
  └─ Actual image resolutions (sampled)
  ↓
Vision LLM API Calls (GPT-4o-mini, detail="low")
  ↓
Merge chunk summaries → Final description
  ↓
Result Saving (./img_output/{folder_name}/)
```

### Semantic Profiler Processing Modes

| Mode | OpenAI API | Local LLM | Description |
|------|------------|-----------|-------------|
| **Sequential** | Yes | Yes | Default mode, processes columns one by one |
| **Multi-threading** | Yes | No | Concurrent processing for faster execution |
| **Group-prompting** | Yes | Yes | Processes multiple columns in one prompt |
| **Batch processing** | No | Yes | Efficient GPU utilization for local models |

```python
# Multi-threading (OpenAI API only)
semantic_profile = autoddg.analyze_semantics(dataframe, use_multi_threading=True, max_workers=32)

# Group-prompting (both API and local)
semantic_profile = autoddg.analyze_semantics(dataframe, use_group_prompting=True, group_size=5)

# Batch processing (local LLM only)
semantic_profile = autoddg.analyze_semantics(dataframe, use_batch_processing=True, batch_size=32)
```

---

## Technical Implementation

### Key Classes

#### `CrawledDataset` (models.py)
```python
@dataclass
class CrawledDataset:
    dataset_id: str
    title: str
    description: str
    csv_data: str
    readme_content: Optional[str] = None
    metadata: Optional[Dict] = None
    original_description: Optional[str] = None
```

#### `ProcessingResult` (models.py)
```python
@dataclass
class ProcessingResult:
    dataset_id: str
    has_readme: bool = False
    success: bool = False
    description: Optional[str] = None
    search_description: Optional[str] = None
    accuracy_scores: Optional[Dict] = None   # BERTScore, ROUGE, LLM Judge
    quality_scores: Optional[Dict] = None    # Completeness, Conciseness, Readability
    error_message: Optional[str] = None
    processing_time: float = 0.0
```

#### `ImageProcessingResult` (models.py)
```python
@dataclass
class ImageProcessingResult:
    folder_id: str
    success: bool = False
    image_description: Optional[str] = None
    sample_size: int = 0
    total_images: int = 0
    error_message: Optional[str] = None
    processing_time: float = 0.0
```

#### `StreamingAutoddgProcessor` (processor.py)
```python
class StreamingAutoddgProcessor:
    def process_dataset(self, crawled: CrawledDataset, use_readme: bool) -> ProcessingResult:
        """Process a single dataset through the 9-step pipeline."""

    def process_stream(self, crawled_datasets, use_readme: bool) -> List[ProcessingResult]:
        """Concurrent processing via ThreadPoolExecutor."""
```

#### `ImageFolderProcessor` (image_processor.py)
```python
class ImageFolderProcessor:
    def process_folder(self, image_folder: ImageFolder,
                       sample_size: int, seed: int) -> ImageProcessingResult:
        """Process a single image folder via Vision LLM."""

    def process_stream(self, image_folders: List[ImageFolder],
                       sample_size: int, seed: int) -> List[ImageProcessingResult]:
        """Concurrent processing via ThreadPoolExecutor."""
```

### Concurrent Processing Strategy

```python
# Both pipelines use ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(process_item, item) for item in items]
    results = [f.result() for f in as_completed(futures)]
```

- Dataset pipeline: processes each dataset in a separate thread
- Image pipeline: processes each image folder in a separate thread
- Both pipelines are completely decoupled and can run independently

### Image Description Pipeline (`image_folder_description.py`)

Key functions added in the latest version:

| Function | Purpose |
|----------|---------|
| `collect_folder_metadata()` | Extract structural facts (count, resolution, naming pattern) |
| `format_folder_context()` | Format metadata as verified-facts block for LLM |
| `describe_image_folder()` | Main entry: sample → chunk → merge → catalog description |
| `synthesize_final_description()` | Merge N independent descriptions into one consensus |
| `run_stability_experiment()` | Seed-drift experiment to measure description consistency |

---

## Output Structure

### Dataset Output

```
data/
├── {dataset_id}/
│   ├── description.txt                    # Full description
│   ├── search_focused_description.txt     # Search-optimized version
│   ├── metadata.json                      # Original metadata
│   ├── scores_with_readme.json           # Evaluation scores (with README)
│   └── scores_without_readme.json        # Evaluation scores (without README)
└── ...
```

#### scores_*.json Schema

```json
{
  "id": "dataset_id",
  "has_readme": true,
  "accuracy": {
    "bertscore": { "available": true, "precision": 0.85, "recall": 0.82, "f1": 0.83 },
    "rouge": { "available": true, "rouge1": 0.45, "rouge2": 0.32, "rougeL": 0.48 },
    "llm_judge": { "available": true, "similarity": 0.75, "reason": "..." }
  },
  "quality": {
    "general": { "completeness": 0.82, "conciseness": 0.78, "readability": 0.85 },
    "search":  { "completeness": 0.79, "conciseness": 0.81, "readability": 0.83 }
  }
}
```

### Image Output

```
img_output/
├── {folder_name}/
│   ├── image_description.txt     # Image folder description
│   └── image_metadata.txt        # Sampling info (count, seed, time)
└── ...
```

---

## Evaluation Metrics

| Metric | Description | Range | Interpretation |
|--------|-------------|-------|----------------|
| **BERTScore F1** | Semantic similarity via BERT | 0-1 | Higher = more semantically similar |
| **ROUGE-L** | Longest common subsequence | 0-1 | Higher = more n-gram overlap |
| **LLM Judge** | GPT-4o-mini judgment | 0-1 | Higher = more aligned with original |
| **Completeness** | Coverage of dataset info | 0-1 | Higher = more comprehensive |
| **Conciseness** | Appropriate length | 0-1 | Higher = right level of detail |
| **Readability** | Clarity and structure | 0-1 | Higher = easier to understand |

---

## Examples

### Example 1: Quick Test (All Sources)
```bash
python end_to_end_new.py --source all --num-datasets 1 --workers 2
```

### Example 2: README Impact Study
```powershell
python end_to_end_new.py `
  --source nyu-violet `
  --num-datasets 10 `
  --workers 4 `
  --mode both
```
Output: `data/*/scores_with_readme.json` vs `data/*/scores_without_readme.json`

### Example 3: Reproducible NYC Open Data Sampling
```powershell
python end_to_end_new.py `
  --source nyc-open-data `
  --num-datasets 60 `
  --workers 4 `
  --random-seed 42 `
  --nyc-pool-size 120 `
  --nyc-sample-size 60
```
Same parameters → Same 60 datasets selected every time.

### Example 4: Large-Scale Image Processing
```bash
python end_to_end_new.py \
  --source img_data \
  --num-datasets 100 \
  --image-sample-size 48 \
  --workers 8
```

### Example 5: Large-Scale Evaluation
```powershell
python end_to_end_new.py `
  --source both `
  --num-datasets 50 `
  --workers 8 `
  --mode both `
  --socrata-token "your_token_here" `
  --random-seed 42 `
  --nyc-pool-size 200
```

### Expected Console Output

```
======================================================================
  NYU Violet - WITH README
======================================================================
  Step 1: Crawling datasets...
  Step 2: Processing with AutoDDG...
Progress: 100%|████████████| 10/10 [00:58<00:00, 5.82s/dataset]
======================================================================
  NYU Violet (WITH README) - COMPLETE
  Results: 9 succeeded, 1 failed
  Total time: 58.23s | Avg: 5.82s/dataset
======================================================================

======================================================================
  Image Data Processing
======================================================================
  Processing 5 image folders  |  Sample size: 24  |  Seed: 42
Processing image folders: 100%|████████████| 5/5 [00:42<00:00, 8.40s/folder]
======================================================================
  Image Data - COMPLETE
  Results: 5 succeeded, 0 failed
  Total time: 42.00s | Avg: 8.40s/folder
======================================================================
```

---

## Performance Notes

### Typical Processing Times

| Source | Dataset Count | Avg Time/Dataset | Total Time (4 workers) |
|--------|---------------|-----------------|----------------------|
| NYU Violet | 10 | ~5-7s | ~20-25s |
| NYC Open Data | 10 | ~5-7s | ~20-25s |
| Image Folders | 10 | ~8-10s | ~25-30s |

> **Note**: Times vary with dataset size, network speed, and OpenAI API latency. These are estimates — run your own benchmarks with `--random-seed 42 --nyc-sample-size 60 --nyc-pool-size 120` for reproducible NYC results.

### Cost Estimation (OpenAI GPT-4o-mini)

| Task | Cost per Call |
|------|---------------|
| Dataset Description | $0.01-0.05 |
| Image Description (24 images) | $0.05-0.10 |

### Concurrency Benchmarks

```
Dataset processing (4 workers, 20 datasets):
  Sequential:   ~110s
  Concurrent:   ~28s   (4x speedup)

Image processing (4 workers, 10 folders):
  Sequential:   ~80s
  Concurrent:   ~20s   (4x speedup)
```

---

## Troubleshooting

### Import Errors

**Error**: `ModuleNotFoundError: No module named 'openai'`
```bash
pip install openai bert-score rouge-score
```

### API Key Issues

**Error**: `OPENAI_API_KEY not found`
```powershell
$env:OPENAI_API_KEY = "sk-your-actual-key-here"
```

### NYC Open Data: 429 Too Many Requests

Get a Socrata token from https://dev.socrata.com:
```powershell
python end_to_end_new.py --source nyc-open-data --socrata-token "your_token"
```

### Image Folder Not Found

```bash
mkdir img_data
# Then add subfolders with images:
# img_data/folder_1/image1.jpg, image2.png, ...
```

### Large Dataset Timeout (NYC Open Data)

Increase timeout in `end_to_end.py` around the requests call:
```python
resp = requests.get(url, params={"$limit": 10000}, timeout=120)  # increased from 60
```

### Out of Memory with Many Workers

```powershell
python end_to_end_new.py --workers 2
```

---

### BERTScore Meta Tensor Error

**Error**:
```
bertscore available: false
error: "Cannot copy out of meta tensor; no data! ..."
```

**Fix 1: Upgrade packages (recommended)**
```powershell
pip install --upgrade torch transformers bert-score
```

**Fix 2: Clear cache and reinstall**
```powershell
Remove-Item -Path $env:USERPROFILE\.cache\huggingface -Recurse -Force -ErrorAction SilentlyContinue
pip uninstall -y bert-score torch transformers
pip install bert-score torch transformers
```

**Fix 3: Force CPU-only PyTorch**
```powershell
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Verify the fix**:
```powershell
python test_bertscore_fix.py
# Expected: BERTScore available: True  F1: 1.000
```

**Workaround**: The system gracefully skips BERTScore if unavailable — ROUGE and LLM Judge scores still work:
```json
{
  "accuracy": {
    "bertscore": { "available": false, "error": "..." },
    "rouge": { ... },
    "llm_judge": { ... }
  }
}
```

**Root cause**: `evaluator.py` now explicitly uses `device="cpu"` in `calculate_bertscore()` to avoid the meta tensor issue on systems with mismatched CUDA/PyTorch versions.

**Rollback if dependencies break**:
```powershell
pip install torch==2.0.1 transformers==4.30.2 bert-score==0.3.13
```

---

## Changelog & Verification

### Architecture Changes (May 2026)

| Component | Before | After |
|-----------|--------|-------|
| **Architecture** | Integrated (mixed) | Parallel independent pipelines |
| **Image handling** | Embedded in `processor.py` | Dedicated `image_processor.py` |
| **Data sources** | NYU/NYC only | NYU + NYC + `img_data` |
| **CLI** | Limited options | `--source {nyu-violet,nyc-open-data,img_data,all}` |
| **Data models** | Single `ProcessingResult` | Separate `ProcessingResult` + `ImageProcessingResult` |
| **BERTScore** | Crashes on meta tensor | Graceful fallback with CPU mode |

### Files Modified

| File | Change |
|------|--------|
| `processor.py` | Removed image processing code; now CSV-only |
| `models.py` | Added `ImageProcessingResult` dataclass |
| `image_processor.py` | New: `ImageFolder`, `ImageFolderCrawler`, `ImageFolderProcessor` |
| `end_to_end_new.py` | Refactored to support 3 independent sources |
| `evaluator.py` | Enhanced BERTScore with CPU device + graceful fallback |
| `src/autoddg/image_folder_description.py` | Added structural metadata, reference descriptions, consensus synthesis |
| `src/autoddg/image_folder_stability.py` | Added `original_description` parameter |

### Verification Checklist

```powershell
# Syntax check
python -m py_compile processor.py
python -m py_compile models.py
python -m py_compile image_processor.py
python -m py_compile end_to_end_new.py

# Import verification
python verify_imports.py

# BERTScore test
python test_bertscore_fix.py

# Quick end-to-end test
python end_to_end_new.py --source nyu-violet --num-datasets 1 --workers 2
python end_to_end_new.py --source img_data --num-datasets 1

# Verify outputs
ls ./data/
ls ./img_output/
```

---

## How to Cite

```bibtex
@article{autoddg-sigmod2026,
  Author  = {Haoxiang Zhang and Yurong Liu and Wei-Lun Hung and Aécio Santos and Juliana Freire},
  Title   = {AutoDDG: Automated Dataset Description Generation using Large Language Models},
  Journal = {Proceedings of the ACM on Management of Data},
  Year    = {2026},
  Note    = {To appear},
}
```

Preprint: https://arxiv.org/abs/2502.01050

---

## License

`AutoDDG` is released under the [Apache License 2.0](./LICENSE).

---

**Last Updated**: May 2026
