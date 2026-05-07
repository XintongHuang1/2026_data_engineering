"""Dataset crawlers for NYU Violet, NYC Open Data, and Local directories"""

import os
import json
import logging
import re
import requests
import pandas as pd
from pathlib import Path
from typing import Generator

from models import CrawledDataset

logger = logging.getLogger(__name__)

# Constants - NYU Violet
NYU_VIOLET_BASE_URL = "https://ultraviolet.library.nyu.edu"
NYU_VIOLET_COMMUNITY = "opendata"


class NYUVioletCrawler:
    """Stream datasets from NYU Violet Library (formerly NYU OpenData)"""

    def __init__(self, num_datasets: int = 10, batch_size: int = 25):
        """
        Initialize crawler

        Args:
            num_datasets: Total number of datasets to fetch
            batch_size: Page size for API requests
        """
        self.num_datasets = num_datasets
        self.batch_size = batch_size

    def fetch_dataset_list(self):
        """Fetch dataset metadata from NYU Violet"""
        datasets = []
        page = 1

        while len(datasets) < self.num_datasets:
            try:
                logger.info(f"Fetching page {page} from NYU Violet...")
                resp = requests.get(
                    f"{NYU_VIOLET_BASE_URL}/api/communities/{NYU_VIOLET_COMMUNITY}/records",
                    params={"size": self.batch_size, "page": page, "sort": "newest"},
                    timeout=30,
                )
                resp.raise_for_status()
                hits = resp.json()["hits"]["hits"]

                if not hits:
                    break

                for hit in hits:
                    if len(datasets) >= self.num_datasets:
                        break

                    dataset_id = hit["id"]
                    metadata = hit["metadata"]
                    files = hit.get("files", {}).get("entries", {})

                    # Find CSV files
                    csvs = [
                        name
                        for name in files
                        if name.lower().endswith(".csv")
                    ]
                    if not csvs:
                        continue

                    # Find README files
                    readmes = [
                        name for name in files if "readme" in name.lower()
                    ]

                    datasets.append(
                        {
                            "id": dataset_id,
                            "title": metadata.get("title", ""),
                            "description": metadata.get("description", ""),
                            "csv_files": csvs,
                            "readme_files": readmes,
                            "metadata": metadata,
                        }
                    )
                    logger.info(
                        f"  Found: {dataset_id} - {metadata.get('title', '')[:50]}"
                    )

                page += 1

            except Exception as e:
                logger.error(f"Error fetching page {page}: {e}")
                break

        return datasets[:self.num_datasets]

    def download_csv_as_string(self, dataset_id: str, csv_filename: str) -> str:
        """Download CSV file and return as string"""
        file_url = (
            f"{NYU_VIOLET_BASE_URL}/api/records/{dataset_id}/files/{csv_filename}/content"
        )
        try:
            resp = requests.get(file_url, timeout=60)
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            logger.error(f"Failed to download {dataset_id}/{csv_filename}: {e}")
            raise

    def download_readme_as_string(self, dataset_id: str, readme_filename: str) -> str:
        """Download README file and return as string"""
        file_url = (
            f"{NYU_VIOLET_BASE_URL}/api/records/{dataset_id}/files/{readme_filename}/content"
        )
        try:
            resp = requests.get(file_url, timeout=60)
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            logger.warning(f"Failed to download {dataset_id}/{readme_filename}: {e}")
            return None

    def stream_datasets(self) -> Generator[CrawledDataset, None, None]:
        """Generator: yield CrawledDataset objects (no local file storage)"""
        datasets = self.fetch_dataset_list()
        logger.info(f"Total datasets to process: {len(datasets)}\n")

        for dataset_info in datasets:
            dataset_id = dataset_info["id"]

            try:
                # Download primary CSV
                csv_filename = dataset_info["csv_files"][0]
                csv_data = self.download_csv_as_string(dataset_id, csv_filename)

                # Download README if available
                readme_content = None
                if dataset_info["readme_files"]:
                    readme_filename = dataset_info["readme_files"][0]
                    readme_content = self.download_readme_as_string(
                        dataset_id, readme_filename
                    )

                yield CrawledDataset(
                    dataset_id=dataset_id,
                    title=dataset_info["title"],
                    description=dataset_info["description"],
                    csv_data=csv_data,
                    readme_content=readme_content,
                    metadata=dataset_info["metadata"],
                    original_description=dataset_info["description"],  # Same as description for NYU Violet
                )

            except Exception as e:
                logger.error(f"Error processing {dataset_id}: {e}")
                continue


class NYCOpenDataCrawler:
    """Stream datasets from NYC Open Data (Socrata API via /api/catalog/v1)"""

    def __init__(
        self,
        num_datasets: int = 10,
        app_token: str = None,
        random_seed: int = None,
        sample_size: int = None,
        pool_size: int = 120,
    ):
        """
        Initialize crawler

        Args:
            num_datasets: Total number of datasets to fetch
            app_token: Socrata application token for higher rate limits (optional)
            random_seed: Random seed for reproducible sampling (optional)
            sample_size: Number of datasets to sample from pool (optional, defaults to num_datasets)
            pool_size: Size of dataset pool to sample from (default: 120)
        """
        import random
        
        self.num_datasets = num_datasets
        self.app_token = app_token or os.getenv("SOCRATA_APP_TOKEN")
        self.headers = {}
        if self.app_token:
            self.headers["X-App-Token"] = self.app_token
            logger.info(f"Using Socrata app token for higher rate limits")
        
        # Random sampling setup
        if random_seed is not None:
            random.seed(random_seed)
            logger.info(f"Using random seed: {random_seed}")
        
        self.sample_size = sample_size or num_datasets
        self.pool_size = pool_size
        self.random = random
        
        self.catalog_url = "https://data.cityofnewyork.us/api/catalog/v1"

    def fetch_dataset_list(self):
        """Fetch dataset metadata from NYC Open Data catalog API with random sampling"""
        all_datasets = []
        batch_size = 50
        
        # Fetch larger pool for random sampling
        target_pool = self.pool_size
        logger.info(f"Fetching pool of {target_pool} datasets for random sampling (sample_size={self.sample_size})...")

        while len(all_datasets) < target_pool:
            try:
                # Use catalog API endpoint
                resp = requests.get(
                    self.catalog_url,
                    params={"limit": batch_size},
                    headers=self.headers,
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
                results = data.get("results", [])

                if not results:
                    logger.info("No more datasets available")
                    break

                for item in results:
                    if len(all_datasets) >= target_pool:
                        break

                    try:
                        resource = item.get("resource", {})
                        metadata = item.get("metadata", {})

                        # Filter 1: Only tabular datasets
                        if resource.get("type") != "dataset":
                            continue

                        # Filter 2: Must have columns
                        columns = resource.get("columns_name", [])
                        if len(columns) == 0:
                            continue

                        dataset_id = resource.get("id", "")
                        domain = metadata.get("domain", "data.cityofnewyork.us")
                        title = resource.get("name", "")
                        description = resource.get("description", "")

                        if not dataset_id or not title:
                            continue

                        # Verify we can access the data
                        test_url = f"https://{domain}/resource/{dataset_id}.json"
                        try:
                            test_resp = requests.get(test_url, params={"$limit": 1}, timeout=5)
                            test_data = test_resp.json()
                            
                            # Only add if it returns tabular data (list of dicts)
                            if not isinstance(test_data, list):
                                logger.debug(f"  Skipped {title}: not tabular")
                                continue
                        except Exception as e:
                            logger.debug(f"  Skipped {title}: {e}")
                            continue

                        all_datasets.append(
                            {
                                "id": dataset_id,
                                "title": title,
                                "description": description,
                                "domain": domain,
                                "resource_id": dataset_id,
                                "metadata": resource,
                            }
                        )
                        logger.info(f"  Found: {dataset_id} - {title[:60]}")

                    except Exception as e:
                        logger.debug(f"Error processing item: {e}")
                        continue

                # API returns paginated results, but /api/catalog/v1 doesn't support offset
                # So we can only get one batch. To get more, we'd need to use different API
                logger.info("Note: /api/catalog/v1 returns limited results. To get more datasets, consider using SoQL API.")
                break

            except Exception as e:
                logger.error(f"Error fetching datasets: {e}")
                break

        # 👉 Randomly sample from the pool
        logger.info(f"\n📊 Fetched {len(all_datasets)} valid datasets")
        if len(all_datasets) > self.sample_size:
            logger.info(f"🎲 Randomly sampling {self.sample_size} from {len(all_datasets)} datasets...")
            sampled = self.random.sample(all_datasets, self.sample_size)
            logger.info(f"✓ Selected {len(sampled)} datasets for processing")
            return sampled
        else:
            logger.info(f"⚠️  Pool size ({len(all_datasets)}) < sample_size ({self.sample_size}). Using all {len(all_datasets)} datasets")
            return all_datasets

    def download_json_as_csv(self, dataset_id: str, domain: str) -> str:
        """Download JSON data from dataset API and convert to CSV string"""
        try:
            # Use SoQL API to fetch data as JSON
            url = f"https://{domain}/resource/{dataset_id}.json"
            resp = requests.get(url, params={"$limit": 10000}, timeout=60, headers=self.headers)
            resp.raise_for_status()
            data = resp.json()

            if not isinstance(data, list) or len(data) == 0:
                raise ValueError("No data returned or not in expected format")

            # Convert to DataFrame then to CSV string
            df = pd.DataFrame(data)
            csv_string = df.to_csv(index=False)
            return csv_string

        except Exception as e:
            logger.error(f"Failed to download {dataset_id} data: {e}")
            raise

    def stream_datasets(self) -> Generator[CrawledDataset, None, None]:
        """Generator: yield CrawledDataset objects (no local file storage)"""
        datasets = self.fetch_dataset_list()
        logger.info(f"Total datasets to process: {len(datasets)}\n")

        for dataset_info in datasets:
            dataset_id = dataset_info["id"]
            domain = dataset_info.get("domain", "data.cityofnewyork.us")

            try:
                # Download JSON and convert to CSV
                csv_data = self.download_json_as_csv(dataset_id, domain)

                yield CrawledDataset(
                    dataset_id=dataset_id,
                    title=dataset_info["title"],
                    description=dataset_info["description"],
                    csv_data=csv_data,
                    readme_content=None,  # NYC Open Data doesn't have separate README files
                    metadata=dataset_info["metadata"],
                    original_description=dataset_info["description"],  # NYC Open Data description from resource
                )

            except Exception as e:
                logger.error(f"Error processing {dataset_id}: {e}")
                continue


class LocalDatasetCrawler:
    """Load datasets from local directory - same interface as API crawlers"""

    HTML_RE = re.compile(r"<[^>]+>")

    def __init__(self, data_dir: str = "./data"):
        """
        Initialize crawler

        Args:
            data_dir: Directory containing dataset folders
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise ValueError(f"Directory not found: {data_dir}")
        logger.info(f"Initialized LocalDatasetCrawler with data_dir: {data_dir}")

    @staticmethod
    def strip_html(text: str) -> str:
        """Remove HTML tags from text"""
        return LocalDatasetCrawler.HTML_RE.sub(" ", text or "").strip()

    def stream_datasets(self) -> Generator[CrawledDataset, None, None]:
        """
        Generator: yield CrawledDataset objects from local directories.
        
        Expected structure:
            data/
            ├── dataset_id_1/
            │   ├── metadata.json (required)
            │   ├── data.csv (required)
            │   └── README* (optional)
            ├── dataset_id_2/
            ...
        """
        dataset_count = 0
        
        for folder in sorted(self.data_dir.iterdir()):
            if not folder.is_dir():
                continue

            dataset_id = folder.name
            metadata_file = folder / "metadata.json"

            # Skip if no metadata
            if not metadata_file.exists():
                logger.warning(f"Skipping {dataset_id}: no metadata.json")
                continue

            # Load metadata
            try:
                with open(metadata_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
            except Exception as e:
                logger.error(f"Failed to load metadata for {dataset_id}: {e}")
                continue

            # Find CSV file
            csv_files = list(folder.glob("*.csv"))
            if not csv_files:
                logger.warning(f"Skipping {dataset_id}: no CSV found")
                continue

            csv_path = csv_files[0]

            # Read CSV as string
            try:
                with open(csv_path, "r", encoding="utf-8") as f:
                    csv_data = f.read()
            except Exception as e:
                logger.error(f"Failed to read {csv_path}: {e}")
                continue

            # Load README if exists
            readme_content = None
            for readme_file in folder.glob("README*"):
                try:
                    with open(readme_file, "r", encoding="utf-8", errors="ignore") as f:
                        readme_content = f.read()
                    break
                except Exception as e:
                    logger.warning(f"Failed to read {readme_file}: {e}")

            # Extract description from metadata
            description = self.strip_html(metadata.get("description", ""))
            title = metadata.get("title", dataset_id)

            dataset_count += 1
            logger.info(f"  Found: {dataset_id} - {title[:60]}")

            yield CrawledDataset(
                dataset_id=dataset_id,
                title=title,
                description=description,
                csv_data=csv_data,
                readme_content=readme_content,
                metadata=metadata,
                original_description=description,  # From metadata
            )

        logger.info(f"Total datasets found: {dataset_count}\n")
