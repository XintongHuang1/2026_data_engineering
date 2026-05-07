"""Dataset processor with AutoDDG"""

import json
import logging
import sys
import time
from io import StringIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import pandas as pd
from openai import OpenAI

# Add src directory to path to import directly from autoddg source
src_path = Path(__file__).parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

try:
    from autoddg import AutoDDG, GPTEvaluator
    from autoddg.utils import get_sample
except ImportError:
    # Fallback if dependencies are not available
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "autoddg.autoddg",
        src_path / "autoddg" / "autoddg.py"
    )
    if spec and spec.loader:
        try:
            autoddg_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(autoddg_module)
            AutoDDG = autoddg_module.AutoDDG
        except:
            pass
    
    spec_utils = importlib.util.spec_from_file_location(
        "autoddg.utils",
        src_path / "autoddg" / "utils" / "__init__.py"
    )
    if spec_utils and spec_utils.loader:
        try:
            utils_module = importlib.util.module_from_spec(spec_utils)
            spec_utils.loader.exec_module(utils_module)
            get_sample = utils_module.get_sample
        except:
            pass

from models import CrawledDataset, ProcessingResult
from evaluator import calculate_bertscore, calculate_rouge, llm_judge_similarity

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

logger = logging.getLogger(__name__)


class StreamingAutoddgProcessor:
    """Process crawled datasets with AutoDDG"""

    def __init__(self, api_key: str, max_workers: int = 4, use_original_for_comparison: bool = True):
        """
        Initialize processor

        Args:
            api_key: OpenAI API key
            max_workers: Number of concurrent workers
            use_original_for_comparison: Use original_description for accuracy scoring
        """
        self.api_key = api_key
        self.max_workers = max_workers
        self.use_original_for_comparison = use_original_for_comparison
        self.client = OpenAI(api_key=api_key)
        self.autoddg = AutoDDG(
            client=self.client,
            model_name="gpt-4o-mini",
        )
        try:
            self.autoddg.set_evaluator(
                GPTEvaluator(gpt4_api_key=api_key)
            )
            self.enable_evaluation = True
        except:
            self.enable_evaluation = False
            logger.warning("Evaluation disabled - API key issues")

    def process_dataset(self, crawled: CrawledDataset, use_readme: bool = True) -> ProcessingResult:
        """Process a single crawled dataset
        
        Args:
            crawled: CrawledDataset object
            use_readme: Whether to use README content in processing
        """
        start_time = time.time()
        # has_readme is True only if we actually have README content AND use_readme is enabled
        has_readme = crawled.readme_content is not None and use_readme
        
        # Use original_description if provided, otherwise use description
        original_desc = crawled.original_description or crawled.description
        
        result = ProcessingResult(
            dataset_id=crawled.dataset_id,
            has_readme=has_readme,
            original_description=original_desc,
            success=False,
        )

        try:
            logger.info(f"[START] {crawled.dataset_id} (use_readme={use_readme})")

            # 1. Parse CSV from string (no file I/O)
            csv_df = pd.read_csv(StringIO(crawled.csv_data))
            sample_df, dataset_sample = get_sample(csv_df, sample_size=100)

            # 2. Profile dataset
            basic_profile, structural_profile = self.autoddg.profile_dataframe(
                csv_df
            )

            # 3. Generate topic (optionally with README)
            readme_for_topic = crawled.readme_content if use_readme else None
            data_topic = self.autoddg.generate_topic(
                title=crawled.title,
                original_description=crawled.description,
                dataset_sample=dataset_sample,
            )

            # 4. Analyze semantics
            semantic_details = self.autoddg.analyze_semantics(
                sample_df,
                use_multi_threading=True,
                max_workers=32,
            )
            semantic_profile = "\n".join(
                s for s in [structural_profile, semantic_details] if s
            )

            # 5. Generate description
            _, description = self.autoddg.describe_dataset(
                dataset_sample=dataset_sample,
                dataset_profile=basic_profile,
                use_profile=True,
                semantic_profile=semantic_profile,
                use_semantic_profile=True,
                data_topic=data_topic,
                use_topic=True,
            )
            result.llm_calls += 1  # describe_dataset

            # 6. Generate search-focused description
            _, search_description = self.autoddg.expand_description_for_search(
                description=description,
                topic=data_topic,
            )
            result.llm_calls += 1  # expand_description_for_search

            # 7. Calculate accuracy scores (compare with original description)
            # Decide comparison baseline based on use_original_for_comparison setting
            if self.use_original_for_comparison:
                # WITH: Use original_description if available
                original_for_comparison = crawled.original_description or crawled.description
            else:
                # WITHOUT: Use crawled.description (metadata description)
                original_for_comparison = crawled.description
            
            accuracy_scores = {
                "bertscore": calculate_bertscore(description, original_for_comparison),
                "rouge": calculate_rouge(description, original_for_comparison),
                "llm_judge": llm_judge_similarity(
                    self.autoddg.client, description, original_for_comparison
                ),
            }
            result.llm_calls += 1  # llm_judge_similarity

            # 8. Evaluate quality
            quality_scores = {"general": {}, "search": {}}
            if self.enable_evaluation:
                try:
                    general_quality = self.autoddg.evaluate_description(description)
                    search_quality = self.autoddg.evaluate_description(
                        search_description
                    )
                    result.llm_calls += 2  # evaluate_description x2
                    
                    # Handle different return types (string, dict, number)
                    if isinstance(general_quality, dict):
                        quality_scores["general"] = general_quality
                    else:
                        quality_scores["general"] = {"score": general_quality}
                    
                    if isinstance(search_quality, dict):
                        quality_scores["search"] = search_quality
                    else:
                        quality_scores["search"] = {"score": search_quality}
                    
                    logger.info(
                        f"  Quality scores: general={general_quality} search={search_quality}"
                    )
                except Exception as e:
                    logger.warning(f"  Quality evaluation failed: {e}")

            # 9. Save only final results
            output_dir = Path(f"./data/{crawled.dataset_id}")
            output_dir.mkdir(parents=True, exist_ok=True)

            # Save description files (only on first run or overwrite)
            if use_readme:
                with open(output_dir / "description.txt", "w", encoding="utf-8") as f:
                    f.write(description)
                with open(
                    output_dir / "search_focused_description.txt",
                    "w",
                    encoding="utf-8",
                ) as f:
                    f.write(search_description)

                # Save metadata
                with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "id": crawled.dataset_id,
                            "title": crawled.title,
                            "description": crawled.description,
                        },
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )

            # 10. Save scores with filename based on use_original_for_comparison setting
            scores_filename = (
                "scores_with_original_description.json" 
                if self.use_original_for_comparison 
                else "scores_without_original_description.json"
            )
            scores_data = {
                "id": crawled.dataset_id,
                "has_readme": result.has_readme,
                "use_original_for_comparison": self.use_original_for_comparison,
                "accuracy": accuracy_scores,
                "quality": quality_scores,
            }
            with open(
                output_dir / scores_filename, "w", encoding="utf-8"
            ) as f:
                json.dump(scores_data, f, indent=2, ensure_ascii=False)

            result.success = True
            result.description = description
            result.search_description = search_description
            result.accuracy_scores = accuracy_scores
            result.quality_scores = quality_scores
            result.processing_time = time.time() - start_time
            logger.info(f"[DONE] {crawled.dataset_id} ({result.processing_time:.2f}s)")

        except Exception as e:
            result.error_message = str(e)
            result.processing_time = time.time() - start_time
            logger.error(f"[FAIL] {crawled.dataset_id}: {e}", exc_info=True)

        return result

    def process_stream(self, crawled_datasets, use_readme: bool = True) -> List[ProcessingResult]:
        """Process crawled datasets concurrently
        
        Args:
            crawled_datasets: Generator or list of CrawledDataset objects
            use_readme: Whether to use README content in processing
        """
        results = []
        dataset_list = list(crawled_datasets)

        mode_str = "WITH README" if use_readme else "WITHOUT README"
        print(f"\n{'='*70}")
        print(f"🚀 Processing {len(dataset_list)} datasets ({mode_str})")
        print(f"⚙️  Workers: {self.max_workers}")
        print(f"{'='*70}\n")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_id = {
                executor.submit(self.process_dataset, ds, use_readme): ds.dataset_id
                for ds in dataset_list
            }

            if HAS_TQDM:
                with tqdm(
                    total=len(dataset_list),
                    desc=f"Processing ({mode_str})",
                    unit="dataset",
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
                    print(f"Progress: {completed}/{len(dataset_list)}")

        return results
