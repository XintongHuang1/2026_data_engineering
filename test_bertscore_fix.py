#!/usr/bin/env python3
"""
Quick test script to verify BERTScore works after fix
"""

import sys

def test_bertscore():
    """Test BERTScore calculation"""
    print("🧪 Testing BERTScore...")
    
    try:
        from bert_score import score
        print("  ✅ bert_score imported successfully")
    except ImportError as e:
        print(f"  ❌ Failed to import bert_score: {e}")
        return False
    
    try:
        print("  Testing calculation...")
        P, R, F1 = score(
            ["This is a test sentence"],
            ["This is a test sentence"],
            lang="en",
            device="cpu",
            verbose=False
        )
        f1_score = float(F1[0])
        print(f"  ✅ BERTScore works! F1={f1_score:.3f}")
        return True
    except Exception as e:
        print(f"  ❌ BERTScore calculation failed: {e}")
        return False

def test_evaluator():
    """Test evaluator module"""
    print("\n🧪 Testing evaluator module...")
    
    try:
        from evaluator import calculate_bertscore, calculate_rouge, llm_judge_similarity
        print("  ✅ Evaluator imported successfully")
        
        result = calculate_bertscore("test", "test")
        print(f"  BERTScore available: {result.get('available', False)}")
        
        if not result['available']:
            print(f"    Error: {result.get('error', 'unknown')}")
        else:
            print(f"    F1: {result['f1']:.3f}")
        
        return result['available']
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False

def main():
    print("=" * 60)
    print("🔧 BERTScore Fix Verification")
    print("=" * 60)
    
    bertscore_ok = test_bertscore()
    evaluator_ok = test_evaluator()
    
    print("\n" + "=" * 60)
    if bertscore_ok and evaluator_ok:
        print("✅ All tests passed! Ready to run end_to_end_new.py")
        return 0
    else:
        print("❌ Some tests failed. See BERTSCORE_FIX.md for solutions")
        return 1

if __name__ == "__main__":
    sys.exit(main())
