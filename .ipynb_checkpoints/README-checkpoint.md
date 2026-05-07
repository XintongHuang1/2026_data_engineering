# 🏷️ AutoDDG: Automated Dataset Description Generation using Large Language Models

> **Automated Dataset Description Generation** using LLMs  
> Supports multiple data sources: NYC APIs, local images, CSV datasets

---

## 📚 Overview

AutoDDG is a framework for automatically generating **comprehensive, accurate, readable, and concise dataset descriptions** using large language models. The system provides a modular, end-to-end pipeline for:

1. **Dataset Processing** - Generate descriptions from CSV data (NYU Violet, NYC Open Data APIs)
2. **Image Processing** - Generate descriptions from image folders
3. **Quality Evaluation** - Score descriptions using BERTScore, ROUGE, and LLM-based metrics

### Key Features

- ✅ **Parallel Independent Pipelines** - Dataset and image processing run independently
- ✅ **Multiple Data Sources** - Support for APIs (NYU, NYC) and local data (images, CSVs)
- ✅ **Flexible Processing Modes** - Single source, multiple sources, or all at once
- ✅ **Concurrent Processing** - ThreadPoolExecutor-based parallel execution
- ✅ **Quality Metrics** - BERTScore, ROUGE, LLM Judge, Completeness, Conciseness, Readability
- ✅ **Vision LLM Support** - Generate descriptions from image samples using GPT-4o-mini
- ✅ **Reproducible** - Seed-based sampling for consistent results

---

## 🏗️ Architecture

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

**Two completely independent pipelines:**
- Run separately or together
- Each optimized independently
- Easy to extend with new sources

---

## 📦 Installation

### Prerequisites
- Python 3.10+
- OpenAI API key

### Setup

```bash
# Clone and navigate to project
cd AutoDDG-main-15_32_May5/AutoDDG-main-15_32_May5

# Install the package with dependencies
pip install -e .

# Set OpenAI API key
export OPENAI_API_KEY="sk-your-actual-key"
```

For Windows PowerShell:
```powershell
$env:OPENAI_API_KEY="sk-your-actual-key"
```

### Verify Installation
```bash
python verify_imports.py
```

Expected output:
```
🧪 Starting import verification...
✅ models              OK
✅ crawlers            OK
✅ processor           OK
✅ image_processor     OK
✅ evaluator          OK
Results: 5 passed, 0 failed
```

---

## 🚀 Quick Start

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

Output will include both modes side-by-side for comparison.

---

## 📋 CLI Parameters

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

## 📁 Project Structure

```
.
├── end_to_end_new.py           ← Main entry point
├── processor.py                ← Dataset processing (CSV → descriptions)
├── image_processor.py          ← Image processing (images → descriptions)
├── crawlers.py                 ← Data source crawlers (NYU, NYC, local)
├── models.py                   ← Data models (ProcessingResult, ImageProcessingResult)
├── evaluator.py                ← Evaluation metrics (BERTScore, ROUGE, LLM Judge)
├── verify_imports.py           ← Import verification script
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
├── img_output/                 ← Output: image descriptions
├── pyproject.toml              ← Package configuration
├── requirements.txt            ← Python dependencies
└── [Documentation files]
    ├── QUICK_START_NEW_ARCHITECTURE.md
    ├── ARCHITECTURE_CORRECTED.md
    ├── TECHNICAL_ARCHITECTURE.md
    ├── COMPLETION_SUMMARY.md
    └── VERIFICATION_CHECKLIST.md
```

---

## 📊 Data Processing Flows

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
Vision LLM API Calls (GPT-4o-mini with detail="low")
  ↓
Image Description Generation
  ↓
Result Saving (./img_output/{folder_name}/)
```

---

## 📤 Output Structure

### Dataset Output

```
data/
├── {dataset_id_1}/
│   ├── description.txt                    # Full description
│   ├── search_focused_description.txt     # Search-optimized version
│   ├── metadata.json                      # Original metadata
│   ├── scores_with_readme.json           # Evaluation scores (with README)
│   └── scores_without_readme.json        # Evaluation scores (without README)
├── {dataset_id_2}/
│   └── [same structure]
└── ...
```

**Description Files Content Example:**
```
Title: NYC Traffic Data

Main Description:
This dataset contains real-time traffic information collected from sensors 
across New York City... [detailed description]

Key Features:
- Timestamp, location coordinates, traffic volume
- Speed measurements, congestion levels
- Coverage: 2020-2024

Potential Uses:
- Urban planning and traffic management
- Route optimization algorithms
- Transportation research
```

### Image Output

```
img_output/
├── {folder_1}/
│   ├── image_description.txt              # Image folder description
│   └── image_metadata.txt                 # Sampling info
├── {folder_2}/
│   └── [same structure]
└── ...
```

**Image Metadata Example:**
```
Folder: CIFAR-100 Training
Total images: 50000
Sampled: 24
Processing time: 8.45s
```

---

## 🎯 Evaluation Metrics

### Accuracy Metrics
- **BERTScore** - Semantic similarity using contextual embeddings (Precision, Recall, F1)
- **ROUGE** - N-gram and LCS overlap (ROUGE-1, ROUGE-2, ROUGE-L)
- **LLM Judge** - GPT-4o-mini semantic similarity rating (0-1 scale)

### Quality Metrics
- **Completeness** - Coverage of important dataset information
- **Conciseness** - Appropriate length without verbosity
- **Readability** - Clarity and coherence for human readers

---

## 🔧 Examples

### Example 1: Quick Test (All Sources, 1 dataset each)

```bash
python end_to_end_new.py --source all --num-datasets 1 --workers 2
```

### Example 2: Compare with/without README

```bash
python end_to_end_new.py \
  --source nyu-violet \
  --num-datasets 20 \
  --mode both \
  --workers 4
```

Outputs:
```
NYU Violet (WITH README):    18 succeeded, 2 failed
NYU Violet (WITHOUT README): 19 succeeded, 1 failed
```

### Example 3: Large-Scale Image Processing

```bash
python end_to_end_new.py \
  --source img_data \
  --num-datasets 100 \
  --image-sample-size 48 \
  --workers 8
```

### Example 4: NYC Open Data with Custom Sampling

```bash
python end_to_end_new.py \
  --source nyc-open-data \
  --num-datasets 50 \
  --nyc-sample-size 50 \
  --nyc-pool-size 200 \
  --random-seed 42 \
  --workers 4
```

---

## 📚 Documentation

- **[QUICK_START_NEW_ARCHITECTURE.md](./QUICK_START_NEW_ARCHITECTURE.md)** - Detailed quick start guide with common problems
- **[ARCHITECTURE_CORRECTED.md](./ARCHITECTURE_CORRECTED.md)** - Architecture explanation and three-source design
- **[TECHNICAL_ARCHITECTURE.md](./TECHNICAL_ARCHITECTURE.md)** - Deep technical dive into implementation
- **[COMPLETION_SUMMARY.md](./COMPLETION_SUMMARY.md)** - Summary of all modifications
- **[VERIFICATION_CHECKLIST.md](./VERIFICATION_CHECKLIST.md)** - Complete verification checklist

---

## 🔄 Processing Examples Output

### Example: Dataset Processing

```
======================================================================
📊 NYU Violet - WITH README
======================================================================
📥 Step 1: Crawling datasets...
⚙️  Step 2: Processing with AutoDDG...

[Processing 10 datasets with 4 workers...]
Progress: 100%|████████████| 10/10 [00:58<00:00, 5.82s/dataset]

======================================================================
✨ NYU Violet (WITH README) - COMPLETE
📈 Results: 9 succeeded, 1 failed
⏱️  Total time: 58.23s | Avg: 5.82s/dataset
======================================================================
```

### Example: Image Processing

```
======================================================================
🖼️  Image Data Processing
======================================================================
📥 Step 1: Crawling image folders...
📂 Found 5 image folders
⚙️  Step 2: Processing with Vision LLM...

Processing image folders: 100%|████████████| 5/5 [00:42<00:00, 8.40s/folder]

======================================================================
✨ Image Data - COMPLETE
📈 Results: 5 succeeded, 0 failed
⏱️  Total time: 42.00s | Avg: 8.40s/folder
======================================================================
```

---

## 🐛 Troubleshooting

### Import Errors

**Error**: `ModuleNotFoundError: No module named 'openai'`

**Solution**:
```bash
pip install openai bert-score rouge-score
```

### API Key Issues

**Error**: `❌ ERROR: OPENAI_API_KEY not found!`

**Solution**:
```bash
# Linux/Mac
export OPENAI_API_KEY="sk-your-actual-key"

# Windows PowerShell
$env:OPENAI_API_KEY="sk-your-actual-key"
```

### Image Folder Not Found

**Error**: `Root directory does not exist: ./img_data`

**Solution**:
```bash
# Make sure img_data folder exists
mkdir img_data

# Add your image folders
# img_data/
#   ├── folder_1/
#   │   ├── image1.jpg
#   │   ├── image2.png
#   │   └── ...
#   └── folder_2/
#       ├── image1.jpg
#       └── ...
```

---

## 📊 Performance Notes

### Typical Processing Times

| Source | Dataset Count | Avg Time/Dataset | Total Time (4 workers) |
|--------|---------------|-----------------|----------------------|
| NYU Violet | 10 | ~5-7s | ~20-25s |
| NYC Open Data | 10 | ~5-7s | ~20-25s |
| Image Folders | 10 | ~8-10s | ~25-30s |

### Cost Estimation (OpenAI GPT-4o-mini)

| Task | Cost per Call |
|------|---------------|
| Dataset Description | $0.01-0.05 |
| Image Description (24 images) | $0.05-0.10 |

---

## 🎓 Architecture Highlights

### Independent Pipelines

```python
# Dataset pipeline (can run alone)
processor = StreamingAutoddgProcessor(api_key=api_key)
results = processor.process_stream(crawled_datasets, use_readme=True)

# Image pipeline (can run alone, parallel)
image_processor = ImageFolderProcessor(api_key=api_key)
results = image_processor.process_stream(image_folders, sample_size=24)
```

### Concurrent Processing

```python
# Each pipeline uses ThreadPoolExecutor for parallel processing
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(process_item, item) for item in items]
    results = [f.result() for f in as_completed(futures)]
```

### Data Models

```python
# Dataset processing result
ProcessingResult(
    dataset_id="uuid-123",
    success=True,
    description="...",
    accuracy_scores={"bertscore_f1": 0.75, ...},
    quality_scores={"completeness": 0.85, ...},
    processing_time=5.23
)

# Image processing result  
ImageProcessingResult(
    folder_id="images_folder_1",
    success=True,
    image_description="...",
    sample_size=24,
    total_images=1000,
    processing_time=8.45
)
```

---

## 📝 License

See LICENSE file for details.

---

## 🔗 References

- AutoDDG Paper: [arXiv:2502.01050](https://arxiv.org/abs/2502.01050)
- OpenAI API: [https://platform.openai.com/](https://platform.openai.com/)
- NYU Violet OpenData: [https://ultraviolet.library.nyu.edu/](https://ultraviolet.library.nyu.edu/)
- NYC Open Data: [https://data.cityofnewyork.us/](https://data.cityofnewyork.us/)

---

**Last Updated**: May 2026  
**Status**: Production Ready ✅
```bash
uv sync --extra local-llm
```

Using pip:
```bash
pip install git+https://github.com/VIDA-NYU/AutoDDG@main[local-llm]
# or
pip install git+https://github.com/VIDA-NYU/AutoDDG@main transformers torch
```

> [!CAUTION]
> This installation method is temporary. A **PyPI release** of `AutoDDG` will soon be available. The `git+https` method will be deprecated in favor of the PyPI index.

---

## Getting Started

AutoDDG supports both **API-based** (OpenAI) and **local LLM** (transformers) modes.

### Using OpenAI API

The simplest way to use AutoDDG is with an OpenAI API client:

```python
from openai import OpenAI
from autoddg import AutoDDG

# Setup OpenAI client
client = OpenAI(api_key="sk-...")

# Initialize AutoDDG
autoddg = AutoDDG(client=client, model_name="gpt-4o-mini")

# Generate description from a small CSV sample
sample_csv = """Case_ID,Age,BMI
C3L-00004,72,22.8
C3L-00010,30,34.15
"""

prompt, description = autoddg.describe_dataset(dataset_sample=sample_csv)

print(description)
# >>> This dataset contains medical information about patients, including their unique Case_ID, Age, and Body Mass Index (BMI). etc.
```

### Using Local LLM

AutoDDG also supports local LLMs via transformers (Qwen, Llama, etc.):

```python
from autoddg import AutoDDG

# Initialize AutoDDG with local LLM
autoddg = AutoDDG(
    client=None,
    model_name="Qwen/Qwen2.5-7B-Instruct",  # or any HuggingFace model
    use_local_llm=True,
    local_llm_device="cuda",  # or "cpu" if no GPU
    local_llm_dtype="bfloat16",  # or "float16", "float32"
)

# Generate description
sample_csv = """Case_ID,Age,BMI
C3L-00004,72,22.8
C3L-00010,30,34.15
"""

prompt, description = autoddg.describe_dataset(dataset_sample=sample_csv)
print(description)
```

**Note:** For local LLM support, ensure you have installed the optional dependencies:
```bash
pip install transformers torch
```

### Semantic Profiler Processing Modes

AutoDDG provides multiple processing modes for semantic profiling to optimize performance based on your use case:

| Mode | OpenAI API | Local LLM | Description |
|------|------------|-----------|-------------|
| **Sequential** | ✅ | ✅ | Default mode, processes columns one by one |
| **Multi-threading** | ✅ | ❌ | Concurrent processing for faster execution |
| **Group-prompting** | ✅ | ✅ | Processes multiple columns in one prompt |
| **Batch processing** | ❌ | ✅ | Efficient GPU utilization for local models |

#### Sequential Mode (Default)

The default mode processes columns sequentially. Works with both API and local LLMs:

```python
# Sequential mode (default)
semantic_profile = autoddg.analyze_semantics(dataframe)
```

#### Multi-threading Mode (OpenAI API Only)

Use multi-threading to process columns concurrently for faster execution. **Only available for OpenAI API clients:**

```python
# Multi-threading mode (OpenAI API only)
semantic_profile = autoddg.analyze_semantics(
    dataframe,
    use_multi_threading=True,
    max_workers=32,  # Optional: number of concurrent workers
)
```

#### Group-prompting Mode (Both API and Local LLM)

Process multiple columns in a single prompt to reduce API calls. Efficient for both API and local LLMs:

```python
# Group-prompting: process all columns at once
semantic_profile = autoddg.analyze_semantics(
    dataframe,
    use_group_prompting=True,
    group_size=0,  # 0 = all columns at once, >0 = group size
)

# Or process in groups of 5 columns
semantic_profile = autoddg.analyze_semantics(
    dataframe,
    use_group_prompting=True,
    group_size=5,
)
```

#### Batch Processing Mode (Local LLM Only)

For local LLMs, use batch processing for efficient GPU utilization. **Only available for local LLMs:**

```python
# Batch processing mode (Local LLM only)
semantic_profile = autoddg.analyze_semantics(
    dataframe,
    use_batch_processing=True,
    batch_size=32,  # Number of columns to process per batch
)
```

**Important Notes:**
- Multi-threading is only available for OpenAI API clients
- Batch processing is only available for local LLMs
- Group-prompting works with both API and local LLMs
- Batch processing takes precedence over other modes if enabled

### Quick Jupyter Notebook Start

For a much better introduction, we **highly recommend** starting with the [quick_start notebook with an example dataset](./examples/quick_start.ipynb).

---

## 🚀 End-to-End Pipeline: Multi-Source Data Collection & Description Generation

### Overview

The **`end_to_end.py`** script provides a complete pipeline for:
1. **Crawling datasets** from multiple data sources (NYU Violet or NYC Open Data)
2. **Streaming processing** without intermediate file storage
3. **Automatic description generation** using AutoDDG
4. **Multi-metric evaluation** (BERTScore, ROUGE, LLM Judge)
5. **Comparative analysis** with/without README files

### Data Sources

#### 🏫 NYU Violet Library
- **URL**: https://ultraviolet.library.nyu.edu
- **Datasets**: Hundreds of research-oriented datasets
- **README Support**: ✅ Yes (often includes comprehensive documentation)
- **Best for**: Academic research data analysis

#### 🏙️ NYC Open Data (Socrata)
- **URL**: https://data.cityofnewyork.us
- **Datasets**: 23,000+ government public datasets
- **README Support**: ❌ No (descriptions only)
- **Best for**: City governance, public health, crime statistics, etc.

### Quick Start

```powershell
# Basic: Process 3 NYU Violet datasets
python end_to_end.py --num-datasets 3 --workers 4

# Compare NYU Violet sources with README variations
python end_to_end.py --source nyu-violet --num-datasets 5 --workers 4 --mode both

# NYC Open Data only
python end_to_end.py --source nyc-open-data --num-datasets 10 --workers 4
```

### Command Line Reference

```
python end_to_end.py [OPTIONS]
```

#### Source Selection
```
--source {nyu-violet|nyc-open-data|both}
    Data source to crawl (default: nyu-violet)
    
--socrata-token TOKEN
    Socrata app token for NYC Open Data (higher rate limits)
    Uses $SOCRATA_APP_TOKEN env var if not provided
```

#### Processing Options
```
--num-datasets N
    Number of datasets per source (default: 10)
    
--workers N
    Concurrent processing threads, 1-16 (default: 4)
    Recommended: 4-8 for optimal I/O performance
    
--mode {with-readme|without-readme|both}
    README usage mode (default: with-readme)
    - with-readme: Use README files in generation
    - without-readme: Use only metadata
    - both: Run two separate experiments
```

#### NYC Open Data Sampling (Reproducible Dataset Selection)
```
--random-seed SEED
    Random seed for reproducible NYC Open Data sampling (optional)
    Example: --random-seed 42 for consistent dataset selection
    
--nyc-sample-size N
    Number of datasets to randomly sample from NYC pool (default: same as --num-datasets)
    
--nyc-pool-size N
    Size of NYC dataset pool to sample from (default: 120)
    Larger pool = more diverse selection, slower fetching
```

#### Authentication
```
--api-key KEY
    OpenAI API key (uses $OPENAI_API_KEY env var if not provided)
```

### Usage Examples

#### 1. Quick Test
```powershell
$env:OPENAI_API_KEY = "sk-your-key-here"
python end_to_end.py --num-datasets 1 --workers 2
```
**Purpose**: Verify system setup and API connectivity

#### 2. README Impact Study
```powershell
python end_to_end.py `
  --source nyu-violet `
  --num-datasets 10 `
  --workers 4 `
  --mode both
```
**Purpose**: Compare generation quality with and without README files

**Output**: 
- `data/*/scores_with_readme.json` - Results using README
- `data/*/scores_without_readme.json` - Results without README
- Can analyze: Does README improve description quality?

#### 3. Reproducible NYC Open Data Sampling
```powershell
python end_to_end.py `
  --source nyc-open-data `
  --num-datasets 60 `
  --workers 4 `
  --random-seed 42 `
  --nyc-pool-size 120 `
  --nyc-sample-size 60
```
**Purpose**: Reproducible random sampling of NYC Open Data

**Explanation**:
- `--random-seed 42`: Use fixed seed for reproducibility
- `--nyc-pool-size 120`: Fetch 120 candidate datasets
- `--nyc-sample-size 60`: Randomly select 60 from the pool
- Same command → Same 60 datasets selected (ideal for comparative studies)

#### 4. Large-Scale Evaluation (2+ hours)
```powershell
python end_to_end.py `
  --source both `
  --num-datasets 50 `
  --workers 8 `
  --mode both `
  --socrata-token "your_token_here" `
  --random-seed 42 `
  --nyc-pool-size 200
```
**Purpose**: Collect comprehensive statistics for publication

### Output Structure

```
data/
├── dataset_id_1/
│   ├── description.txt                  # Generated general 
│   ├── search_focused_description.txt   # Search-optimized version
│   ├── metadata.json                    # Dataset metadata
│   ├── scores_with_readme.json          # Evaluation WITH README (if readme is available)
│   └── scores_without_readme.json       # Evaluation WITHOUT README
│
└── dataset_id_2/
    └── [same structure]
```

#### scores_*.json Schema

```json
{
  "id": "dataset_id",
  "has_readme": true,
  "accuracy": {
    "bertscore": {
      "available": true,
      "precision": 0.85,
      "recall": 0.82,
      "f1": 0.83
    },
    "rouge": {
      "available": true,
      "rouge1": 0.45,
      "rouge2": 0.32,
      "rougeL": 0.48
    },
    "llm_judge": {
      "available": true,
      "similarity": 0.75,
      "reason": "Generated description captures key dataset aspects..."
    }
  },
  "quality": {
    "general": {
      "completeness": 0.82,
      "conciseness": 0.78,
      "readability": 0.85
    },
    "search": {
      "completeness": 0.79,
      "conciseness": 0.81,
      "readability": 0.83
    }
  }
}
```

### Evaluation Metrics Explained

| Metric | Description | Range | Interpretation |
|--------|-------------|-------|-----------------|
| **BERTScore F1** | Semantic similarity via BERT | 0-1 | Higher = more semantically similar |
| **ROUGE-L** | Longest common subsequence | 0-1 | Higher = more n-gram overlap |
| **LLM Judge** | GPT-4o-mini judgment | 0-1 | Higher = more aligned with original |
| **Completeness** | Coverage of dataset info | 0-1 | Higher = more comprehensive |
| **Conciseness** | Appropriate length | 0-1 | Higher = right level of detail |
| **Readability** | Clarity and structure | 0-1 | Higher = easier to understand |

### Performance Benchmarks

**⚠️ Note**: These values are **estimated** and have not yet been validated. Actual performance will depend on dataset sizes, network latency, and OpenAI API response times. Please run your own benchmarks with `--random-seed 42 --nyc-sample-size 60 --nyc-pool-size 120` for reproducible NYC Open Data sampling.

Estimated performance on Intel i7 CPU with 4 workers:

| Dataset Count | Source | Mode | Time | Notes |
|---------------|--------|------|------|-------|
| 3 | NYU Violet | with-readme | ~3 min | Quick validation |
| 10 | NYC Open Data | without-readme | ~10 min | Large datasets |
| 20 | Both | both | ~40 min | Full comparison |
| 50 | Both | both | ~120 min | Research dataset |

**Note**: Time varies based on dataset size, network speed, and OpenAI API latency.

### Troubleshooting

#### Issue: `OPENAI_API_KEY not found`
```powershell
$env:OPENAI_API_KEY = "sk-your-actual-key-here"
```

#### Issue: `429 Too Many Requests` (NYC Open Data)
Get Socrata token from https://dev.socrata.com:
```powershell
python end_to_end.py --source nyc-open-data --socrata-token "your_token"
```

#### Issue: Large dataset timeout (NYC Open Data)
Increase timeout in `end_to_end.py` line ~320:
```python
resp = requests.get(url, params={"$limit": 10000}, timeout=120)  # increased from 60
```

#### Issue: Out of memory with many workers
Reduce worker count:
```powershell
python end_to_end.py --workers 2  # was 4
```

#### Issue: Want reproducible NYC Open Data results
Use random seed and fixed pool size:
```powershell
python end_to_end.py `
  --source nyc-open-data `
  --random-seed 42 `
  --nyc-pool-size 120 `
  --nyc-sample-size 60
```
Same parameters = Same datasets selected every time. Great for comparative studies!

### Related Documentation

- [DUAL_SOURCE_GUIDE.md](DUAL_SOURCE_GUIDE.md) - Detailed dual-source comparison
- [QUICKSTART_DUAL_SOURCE.md](QUICKSTART_DUAL_SOURCE.md) - Quick reference
- [END_TO_END_GUIDE.md](END_TO_END_GUIDE.md) - Complete technical guide
- [explore_nyc_api.ipynb](explore_nyc_api.ipynb) - API exploration notebook

### Logging

Detailed logs are saved to `end_to_end.log`:

```log
2026-05-04 12:00:00,123 - INFO - Fetching datasets from NYU Violet...
2026-05-04 12:00:05,456 - INFO - Found: dataset_id_1 - Dataset Title
2026-05-04 12:00:10,789 - INFO - [START] dataset_id_1 (use_readme=True)
2026-05-04 12:00:45,012 - INFO - [DONE] dataset_id_1 (35.22s)
2026-05-04 12:01:20,345 - INFO - ✓ Successful: 1/1 (100.0%)
```

Monitor progress in real-time:
```powershell
tail -f end_to_end.log
```

---

## How to Cite

If you use `AutoDDG` in your research, please cite our work:

```bibtex
@article{autoddg-sigmod2026,
Author = {Haoxiang Zhang and Yurong Liu and Wei-Lun Hung and Aécio Santos and Juliana Freire},
Title = {AutoDDG: Automated Dataset Description Generation using Large Language Models},
Journal = {Proceedings of the ACM on Management of Data},
Year = {2026},
Note = {To appear},
}
```

A preprint of the paper is available on arxiv: https://arxiv.org/abs/2502.01050
```bibtex
@misc{2502.01050,
Author = {Haoxiang Zhang and Yurong Liu and Wei-Lun Hung and Aécio Santos and Juliana Freire},
Title = {AutoDDG: Automated Dataset Description Generation using Large Language Models},
Year = {2025},
Eprint = {arXiv:2502.01050},
}
```

---

## License

`AutoDDG` is released under the [Apache License 2.0](./LICENSE).
