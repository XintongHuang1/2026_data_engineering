"""Data models for AutoDDG end-to-end pipeline"""

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any


@dataclass
class CrawledDataset:
    """Dataset crawled from NYU OpenData"""

    dataset_id: str
    title: str
    description: str  # Original description from dataset metadata
    csv_data: str  # CSV content as string (from API)
    readme_content: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    original_description: Optional[str] = None  # Used for accuracy comparison (same as description if not provided)


@dataclass
class ProcessingResult:
    """Result of processing a single dataset"""

    dataset_id: str
    has_readme: bool = False
    success: bool = False
    description: Optional[str] = None
    search_description: Optional[str] = None
    original_description: Optional[str] = None
    accuracy_scores: Optional[Dict[str, Any]] = None  # BERTScore, ROUGE, LLM Judge
    quality_scores: Optional[Dict[str, Any]] = None  # Completeness, Conciseness, Readability
    error_message: Optional[str] = None
    processing_time: float = 0.0
    llm_calls: int = 0  # Number of LLM API calls


@dataclass
class ImageProcessingResult:
    """Result of processing a single image folder"""

    folder_id: str  # Identifier for the image folder
    success: bool = False
    image_description: Optional[str] = None  # Description generated from images
    sample_size: int = 0  # Number of images sampled
    total_images: int = 0  # Total images found
    error_message: Optional[str] = None
    processing_time: float = 0.0
    llm_calls: int = 0  # Number of LLM API calls (usually 1 per folder)
