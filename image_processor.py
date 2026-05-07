"""Image folder processor with AutoDDG"""

import logging
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Generator

from openai import OpenAI

from models import ImageProcessingResult

# Add src directory to path to import directly from autoddg source
src_path = Path(__file__).parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Import directly from the module to avoid loading the full autoddg package
import importlib.util
spec = importlib.util.spec_from_file_location(
    "autoddg.image_folder_description",
    src_path / "autoddg" / "image_folder_description.py"
)
image_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image_module)

describe_image_folder = image_module.describe_image_folder
collect_image_paths = image_module.collect_image_paths
sample_image_paths = image_module.sample_image_paths

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

logger = logging.getLogger(__name__)


class ImageFolder:
    """Represents a single image folder to be processed"""

    def __init__(self, folder_id: str, folder_path: str):
        """
        Initialize image folder
        
        Args:
            folder_id: Unique identifier for the folder
            folder_path: Path to the image folder
        """
        self.folder_id = folder_id
        self.folder_path = Path(folder_path)


class ImageFolderCrawler:
    """Stream image folders from a root directory"""

    def __init__(self, root_dir: str = "./img_data", limit: int = None):
        """
        Initialize crawler
        
        Args:
            root_dir: Root directory containing image folders
            limit: Maximum number of folders to crawl (None for all)
        """
        self.root_dir = Path(root_dir)
        self.limit = limit

    def stream_folders(self) -> Generator[ImageFolder, None, None]:
        """Stream image folders from root directory"""
        if not self.root_dir.exists():
            logger.warning(f"Root directory does not exist: {self.root_dir}")
            return

        count = 0
        for folder in sorted(self.root_dir.iterdir()):
            if not folder.is_dir():
                continue

            # Skip special directories
            if folder.name.startswith('.'):
                continue

            yield ImageFolder(folder_id=folder.name, folder_path=str(folder))
            count += 1
            if self.limit and count >= self.limit:
                break


class ImageFolderProcessor:
    """Process image folders with AutoDDG"""

    def __init__(self, api_key: str, max_workers: int = 4):
        """
        Initialize processor
        
        Args:
            api_key: OpenAI API key
            max_workers: Number of concurrent workers
        """
        self.api_key = api_key
        self.max_workers = max_workers
        self.client = OpenAI(api_key=api_key)

    def process_folder(
        self,
        image_folder: ImageFolder,
        sample_size: int = 24,
        seed: int = 42,
    ) -> ImageProcessingResult:
        """
        Process a single image folder
        
        Args:
            image_folder: ImageFolder object
            sample_size: Number of images to sample
            seed: Random seed for reproducible sampling
        """
        start_time = time.time()
        result = ImageProcessingResult(folder_id=image_folder.folder_id, success=False)

        try:
            logger.info(f"[START] {image_folder.folder_id}")

            # 1. Collect all images
            all_paths = collect_image_paths(
                image_folder.folder_path,
                extensions=(".jpg", ".jpeg", ".png", ".gif", ".webp"),
                recursive=True
            )
            
            if not all_paths:
                raise ValueError(f"No images found in {image_folder.folder_path}")

            result.total_images = len(all_paths)
            logger.info(f"  Found {len(all_paths)} images")

            # 2. Sample images
            sampled = sample_image_paths(all_paths, sample_size=min(sample_size, len(all_paths)), seed=seed)
            result.sample_size = len(sampled)
            logger.info(f"  Sampled {len(sampled)} images")

            # 3. Generate description
            image_description = describe_image_folder(
                root=image_folder.folder_path,
                client=self.client,
                sample_size=sample_size,
                seed=seed,
                model_name="gpt-4o-mini",
                temperature=0.15,
                detail="low",
            )
            result.llm_calls = 1  # describe_image_folder

            result.success = True
            result.image_description = image_description
            result.processing_time = time.time() - start_time
            logger.info(f"[DONE] {image_folder.folder_id} ({result.processing_time:.2f}s) - {len(image_description)} chars")

            # Save result
            output_dir = Path(f"./img_output/{image_folder.folder_id}")
            output_dir.mkdir(parents=True, exist_ok=True)

            with open(output_dir / "image_description.txt", "w", encoding="utf-8") as f:
                f.write(image_description)

            with open(output_dir / "image_metadata.txt", "w", encoding="utf-8") as f:
                f.write(f"Folder: {image_folder.folder_id}\n")
                f.write(f"Total images: {result.total_images}\n")
                f.write(f"Sampled: {result.sample_size}\n")
                f.write(f"Processing time: {result.processing_time:.2f}s\n")

        except Exception as e:
            result.error_message = str(e)
            result.processing_time = time.time() - start_time
            logger.error(f"[FAIL] {image_folder.folder_id}: {e}", exc_info=True)

        return result

    def process_stream(self, image_folders: List[ImageFolder], sample_size: int = 24, seed: int = 42) -> List[ImageProcessingResult]:
        """
        Process image folders concurrently
        
        Args:
            image_folders: List of ImageFolder objects
            sample_size: Number of images to sample per folder
            seed: Random seed for reproducible sampling
        """
        results = []

        print(f"\n{'='*70}")
        print(f"🖼️  Processing {len(image_folders)} image folders")
        print(f"⚙️  Workers: {self.max_workers}")
        print(f"📊 Sample size: {sample_size} images per folder")
        print(f"🎲 Seed: {seed}")
        print(f"{'='*70}\n")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_id = {
                executor.submit(self.process_folder, folder, sample_size, seed): folder.folder_id
                for folder in image_folders
            }

            if HAS_TQDM:
                with tqdm(
                    total=len(image_folders),
                    desc="Processing image folders",
                    unit="folder",
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                ) as pbar:
                    for future in as_completed(future_to_id):
                        result = future.result()
                        results.append(result)
                        pbar.update(1)
            else:
                for future in as_completed(future_to_id):
                    result = future.result()
                    results.append(result)
                    completed = len(results)
                    print(f"Progress: {completed}/{len(image_folders)}")

        return results
