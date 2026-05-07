"""
End-to-End AutoDDG: Crawl multiple sources and generate descriptions in real-time

Supports three independent data sources:
  - NYU Violet API → CSV → Dataset descriptions
  - NYC Open Data API → CSV → Dataset descriptions  
  - img_data folder → Images → Image descriptions
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from datetime import timedelta

# Add src directory to path to import directly from autoddg source
src_path = Path(__file__).parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from crawlers import NYUVioletCrawler, NYCOpenDataCrawler
from image_processor import ImageFolderCrawler, ImageFolderProcessor
from processor import StreamingAutoddgProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("end_to_end.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def format_time(seconds: float) -> str:
    """Format seconds to human-readable time string (e.g., '5m 23s' or '42s')"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    else:
        td = timedelta(seconds=seconds)
        minutes, seconds = divmod(int(td.total_seconds()), 60)
        return f"{minutes}m {seconds}s"


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="End-to-End: Crawl Open Data + Generate Descriptions"
    )
    parser.add_argument(
        "--source",
        choices=["nyu-violet", "nyc-open-data", "img_data", "all"],
        default="nyu-violet",
        help="Data source: nyu-violet, nyc-open-data, img_data, or all (default: nyu-violet)",
    )
    parser.add_argument(
        "--num-datasets",
        type=int,
        default=10,
        help="Number of datasets to crawl and process per source (default: 10)",
    )
    parser.add_argument(
        "--image-sample-size",
        type=int,
        default=24,
        help="Number of images to sample per folder for image_data source (default: 24)",
    )
    parser.add_argument(
        "--image-seed",
        type=int,
        default=42,
        help="Random seed for reproducible image sampling (default: 42)",
    )
    parser.add_argument(
        "--img-data-dir",
        type=str,
        default="./img_data",
        help="Path to img_data root directory (default: ./img_data)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent workers (default: 4)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="OpenAI API key (uses OPENAI_API_KEY env var if not provided)",
    )
    parser.add_argument(
        "--socrata-token",
        default=None,
        help="Socrata app token for NYC Open Data (uses SOCRATA_APP_TOKEN env var if not provided)",
    )
    parser.add_argument(
        "--mode",
        choices=["with-readme", "without-readme", "both"],
        default="with-readme",
        help="Processing mode: with-readme, without-readme, or both (default: with-readme)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Random seed for reproducible NYC Open Data sampling (default: None)",
    )
    parser.add_argument(
        "--nyc-sample-size",
        type=int,
        default=None,
        help="Number of datasets to randomly sample from NYC pool (default: same as --num-datasets)",
    )
    parser.add_argument(
        "--nyc-pool-size",
        type=int,
        default=120,
        help="Pool size for NYC Open Data random sampling (default: 120)",
    )
    parser.add_argument(
        "--comparison-mode",
        choices=["with", "without", "both"],
        default="both",
        help="Comparison baseline: 'with' original_description, 'without', or 'both' (default: both)",
    )

    args = parser.parse_args()

    # Get API key
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n❌ ERROR: OPENAI_API_KEY not found!")
        print("\n📍 Set it in PowerShell with:")
        print("   $env:OPENAI_API_KEY=\"sk-your-actual-key-here\"")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"🚀 AutoDDG End-to-End Pipeline")
    print(f"{'='*70}")
    print(f"📊 Data source: {args.source}")
    print(f"📊 Datasets per source: {args.num_datasets}")
    print(f"⚙️  Workers: {args.workers}")
    print(f"📝 Mode: {args.mode}")
    if args.source in ["img_data", "all"]:
        print(f"🖼️  Image Processing Enabled:")
        print(f"   - Sample size: {args.image_sample_size} images")
        print(f"   - Seed: {args.image_seed}")
    if args.source in ["nyc-open-data", "all"]:
        print(f"🎲 NYC Random Seed: {args.random_seed or 'None (random)'}")
        print(f"🎲 NYC Pool Size: {args.nyc_pool_size}")
        print(f"🎲 NYC Sample Size: {args.nyc_sample_size or args.num_datasets}")
    print(f"🔍 Comparison mode: {args.comparison_mode}")
    print(f"�📝 Log file: end_to_end.log")
    print(f"💾 Output: ./data/dataset_id/scores_*.json")
    print(f"{'='*70}\n")

    # Determine which sources to run
    sources_to_run = []
    if args.source == "nyu-violet":
        sources_to_run = ["nyu-violet"]
    elif args.source == "nyc-open-data":
        sources_to_run = ["nyc-open-data"]
    elif args.source == "img_data":
        sources_to_run = ["img_data"]
    else:  # all
        sources_to_run = ["nyu-violet", "nyc-open-data", "img_data"]

    # Determine which modes to run (only for dataset sources)
    modes_to_run = []
    if args.mode == "with-readme":
        modes_to_run = [True]
    elif args.mode == "without-readme":
        modes_to_run = [False]
    else:  # both
        modes_to_run = [True, False]
    
    # Determine which comparison modes to run
    comparison_modes_to_run = []
    if args.comparison_mode == "with":
        comparison_modes_to_run = [True]
    elif args.comparison_mode == "without":
        comparison_modes_to_run = [False]
    else:  # both
        comparison_modes_to_run = [True, False]

    all_results = {}

    # ================== DATASET SOURCES (NYU & NYC) ==================
    dataset_sources = [s for s in sources_to_run if s in ["nyu-violet", "nyc-open-data"]]
    
    for source in dataset_sources:
        source_label = "NYU Violet" if source == "nyu-violet" else "NYC Open Data"
        
        for use_readme in modes_to_run:
            mode_name = "WITH README" if use_readme else "WITHOUT README"
            
            print(f"\n{'='*70}")
            print(f"📊 {source_label} - {mode_name}")
            print(f"{'='*70}")
            print("📥 Step 1: Crawling datasets...")

            # Create appropriate crawler
            if source == "nyu-violet":
                crawler = NYUVioletCrawler(num_datasets=args.num_datasets)
            else:
                # NYC Open Data with random sampling
                sample_size = args.nyc_sample_size or args.num_datasets
                crawler = NYCOpenDataCrawler(
                    num_datasets=args.num_datasets,
                    app_token=args.socrata_token,
                    random_seed=args.random_seed,
                    sample_size=sample_size,
                    pool_size=args.nyc_pool_size,
                )

            # Convert stream to list so we can reuse it for multiple comparison modes
            crawled_list = list(crawler.stream_datasets())

            # Process with each comparison mode
            for use_original in comparison_modes_to_run:
                comp_name = "WITH original_description" if use_original else "WITHOUT original_description"
                combo_key = f"{source_label} ({mode_name}) ({comp_name})"
                
                print(f"\n⚙️  Step 2: Processing with AutoDDG... [{comp_name}]\n")
                processor = StreamingAutoddgProcessor(
                    api_key=api_key,
                    max_workers=args.workers,
                    use_original_for_comparison=use_original,
                )
                # Use the same crawled_list for consistent data
                results = processor.process_stream(iter(crawled_list), use_readme=use_readme)

                all_results[combo_key] = results

                # Summary for this combination
                successful = sum(1 for r in results if r.success)
                failed = sum(1 for r in results if not r.success)
                total_time = sum(r.processing_time for r in results)
                avg_time = total_time / len(results) if results else 0
                total_llm_calls = sum(r.llm_calls for r in results)
                avg_llm_calls = total_llm_calls / len(results) if results else 0

                print(f"\n{'='*70}")
                print(f"✨ {source_label} ({mode_name}) {comp_name} - COMPLETE")
                print(f"{'='*70}")
                print(f"📈 Results: {successful} succeeded, {failed} failed")
                print(f"⏱️  Total time: {format_time(total_time)} | Avg: {format_time(avg_time)}/dataset")
                print(f"🤖 LLM calls: {total_llm_calls} total | Avg: {avg_llm_calls:.1f}/dataset")
                print(f"{'='*70}\n")

    # ================== IMAGE SOURCE (img_data) ==================
    if "img_data" in sources_to_run:
        print(f"\n{'='*70}")
        print(f"🖼️  Image Data Processing")
        print(f"{'='*70}")
        print("📥 Step 1: Crawling image folders...")

        image_crawler = ImageFolderCrawler(
            root_dir=args.img_data_dir,
            limit=args.num_datasets,
        )
        image_folders = list(image_crawler.stream_folders())

        print(f"📂 Found {len(image_folders)} image folders")
        print(f"⚙️  Step 2: Processing with Vision LLM...\n")

        image_processor = ImageFolderProcessor(
            api_key=api_key,
            max_workers=args.workers,
        )
        image_results = image_processor.process_stream(
            image_folders,
            sample_size=args.image_sample_size,
            seed=args.image_seed,
        )

        all_results["Image Data"] = image_results

        # Summary for image processing
        successful = sum(1 for r in image_results if r.success)
        failed = sum(1 for r in image_results if not r.success)
        total_time = sum(r.processing_time for r in image_results)
        avg_time = total_time / len(image_results) if image_results else 0
        total_llm_calls = sum(r.llm_calls for r in image_results)
        avg_llm_calls = total_llm_calls / len(image_results) if image_results else 0

        print(f"\n{'='*70}")
        print(f"✨ Image Data - COMPLETE")
        print(f"{'='*70}")
        print(f"📈 Results: {successful} succeeded, {failed} failed")
        print(f"⏱️  Total time: {format_time(total_time)} | Avg: {format_time(avg_time)}/folder")
        print(f"🤖 LLM calls: {total_llm_calls} total | Avg: {avg_llm_calls:.1f}/folder")
        print(f"{'='*70}\n")

    # Final summary
    print(f"\n{'='*70}")
    print(f"🎉 ALL PROCESSING COMPLETE")
    print(f"{'='*70}\n")

    total_time_all = 0
    total_items = 0
    total_llm_all = 0
    
    for combo_key, results in all_results.items():
        successful = sum(1 for r in results if r.success)
        time_sum = sum(r.processing_time for r in results)
        llm_sum = sum(r.llm_calls for r in results)
        print(f"📊 {combo_key}:")
        print(f"   ✅ {successful}/{len(results)} succeeded")
        print(f"   ⏱️  Time: {format_time(time_sum)}")
        print(f"   🤖 LLM calls: {llm_sum}")
        
        total_time_all += time_sum
        total_items += len(results)
        total_llm_all += llm_sum

    print(f"\n{'='*70}")
    print(f"📈 OVERALL STATISTICS")
    print(f"{'='*70}")
    print(f"📊 Total items processed: {total_items}")
    print(f"⏱️  Total time: {format_time(total_time_all)}")
    print(f"⏱️  Average time per item: {format_time(total_time_all / total_items if total_items > 0 else 0)}")
    print(f"🤖 Total LLM calls: {total_llm_all}")
    print(f"🤖 Average LLM calls per item: {total_llm_all / total_items if total_items > 0 else 0:.1f}")
    print(f"{'='*70}\n")

    logger.info("=" * 70)
    logger.info("ALL PROCESSING COMPLETE")
    for combo_key, results in all_results.items():
        successful = sum(1 for r in results if r.success)
        logger.info(f"{combo_key}: {successful}/{len(results)} processed successfully")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
