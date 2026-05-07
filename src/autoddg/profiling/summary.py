from __future__ import annotations

from datetime import datetime

import datamart_profiler
from beartype import beartype
from pandas import DataFrame


@beartype
def profile_dataset(data_frame: DataFrame) -> tuple[str, str]:
    """
    Run datamart profiling and produce short textual summaries

    Ref: https://pypi.org/project/datamart-profiler/

    Args:
        data_frame: Input frame

    Returns:
        (profile_text, semantic_notes)
    """

    metadata = datamart_profiler.process_dataset(data_frame)
    profile_summary: list[str] = []

    for column_meta in metadata.get("columns", []):
        column_summary = f"**{column_meta['name']}**: "

        structural_type = column_meta.get("structural_type", "Unknown")
        column_summary += f"Data is of type {structural_type.split('/')[-1].lower()}. "

        if "num_distinct_values" in column_meta:
            num_distinct_values = column_meta["num_distinct_values"]
            column_summary += f"There are {num_distinct_values} unique values. "

        if "coverage" in column_meta:
            low = 0
            high = 0
            for coverage in column_meta["coverage"]:
                lower_bound = coverage["range"].get("gte", low)
                upper_bound = coverage["range"].get("lte", high)
                low = min(low, lower_bound)
                high = max(high, upper_bound)
            column_summary += f"Coverage spans from {low} to {high}. "

        profile_summary.append(column_summary)

    final_profile_summary = (
        "The key data profile information for this dataset includes:\n" + "\n".join(profile_summary)
    )

    semantic_summary: list[str] = []
    if "temporal_coverage" in metadata:
        for temp_cov in metadata["temporal_coverage"]:
            column_names = ", ".join(temp_cov.get("column_names", []))
            temporal_resolution = temp_cov.get("temporal_resolution", "unknown")
            range_values = [
                entry["range"].get("gte")
                for entry in temp_cov.get("ranges", [])
                if entry.get("range")
            ] + [
                entry["range"].get("lte")
                for entry in temp_cov.get("ranges", [])
                if entry.get("range")
            ]
            range_values = [value for value in range_values if value is not None]
            if range_values:
                try:
                    min_ts = min(range_values)
                    max_ts = max(range_values)
                    
                    # Validate timestamp range (must be between 1970-01-01 and 2100-01-01)
                    # Unix timestamp for 1970-01-01 = 0, for 2100-01-01 ≈ 4102444800
                    if not (0 <= min_ts <= 4102444800 and 0 <= max_ts <= 4102444800):
                        # Invalid timestamp range, skip this temporal coverage
                        continue
                    
                    min_value = datetime.fromtimestamp(min_ts).strftime("%Y-%m-%d")
                    max_value = datetime.fromtimestamp(max_ts).strftime("%Y-%m-%d")
                    date_range = f"from {min_value} to {max_value}"
                    semantic_summary.append(
                        f"**Temporal coverage** for columns {column_names} with resolution "
                        f"{temporal_resolution}, covering {date_range}."
                    )
                except (OSError, ValueError, OverflowError):
                    # Invalid timestamp values (e.g., integer column misidentified as timestamp)
                    # Skip this temporal coverage to avoid processing errors
                    continue

    if "spatial_coverage" in metadata:
        for spatial_cov in metadata["spatial_coverage"]:
            column_names = ", ".join(spatial_cov.get("column_names", []))
            spatial_resolution = spatial_cov.get("type", "unknown")
            semantic_summary.append(
                f"**Spatial coverage** for columns {column_names}, "
                f"with type {spatial_resolution}."
            )

    final_semantic_summary = "\n".join(semantic_summary)
    return final_profile_summary, final_semantic_summary
