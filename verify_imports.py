#!/usr/bin/env python3
"""
验证脚本：检查所有模块能否正确导入
"""

import sys
from pathlib import Path

def test_imports():
    """Test all module imports"""
    print("🧪 Starting import verification...\n")
    
    tests = [
        ("models", "from models import CrawledDataset, ProcessingResult, ImageProcessingResult"),
        ("crawlers", "from crawlers import NYUVioletCrawler, NYCOpenDataCrawler"),
        ("processor", "from processor import StreamingAutoddgProcessor"),
        ("image_processor", "from image_processor import ImageFolderCrawler, ImageFolderProcessor, ImageFolder"),
        ("evaluator", "from evaluator import calculate_bertscore, calculate_rouge, llm_judge_similarity"),
    ]
    
    passed = 0
    failed = 0
    
    for name, import_stmt in tests:
        try:
            exec(import_stmt)
            print(f"✅ {name:<20} OK")
            passed += 1
        except Exception as e:
            print(f"❌ {name:<20} FAILED: {e}")
            failed += 1
    
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'='*50}")
    
    return failed == 0

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)
