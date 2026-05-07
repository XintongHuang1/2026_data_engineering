"""Evaluation functions for dataset description quality"""

import json
import logging
from typing import Dict, Any

from openai import OpenAI

try:
    from bert_score import score as bert_score
    HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False

try:
    from rouge_score import rouge_scorer
    HAS_ROUGE = True
except ImportError:
    HAS_ROUGE = False

logger = logging.getLogger(__name__)


def calculate_bertscore(generated: str, reference: str) -> Dict[str, Any]:
    """Calculate BERTScore between generated and reference
    
    Note: BERTScore requires downloading pretrained models on first use.
    If you encounter meta tensor errors, ensure torch and transformers are properly installed.
    """
    if not HAS_BERTSCORE:
        return {"available": False}
    
    try:
        # Validate inputs
        if not generated or not reference:
            logger.warning("BERTScore: Empty text provided")
            return {"available": False, "error": "Empty text"}
        
        if len(generated.strip()) < 3 or len(reference.strip()) < 3:
            logger.warning("BERTScore: Text too short")
            return {"available": False, "error": "Text too short"}
        
        # Calculate BERTScore with CPU device to avoid meta tensor issues
        try:
            P, R, F1 = bert_score(
                [generated], 
                [reference], 
                lang="en", 
                verbose=False,
                device="cpu"  # Explicit CPU device
            )
        except TypeError:
            # Fallback if device parameter not supported in this version
            P, R, F1 = bert_score(
                [generated], 
                [reference], 
                lang="en", 
                verbose=False
            )
        
        return {
            "available": True,
            "precision": float(P[0]),
            "recall": float(R[0]),
            "f1": float(F1[0]),
        }
    except Exception as e:
        error_msg = str(e)
        logger.warning(f"BERTScore calculation failed: {error_msg}")
        
        # Specific handling for meta tensor error
        if "meta tensor" in error_msg.lower():
            logger.warning("BERTScore meta tensor issue detected. Models may not have loaded properly.")
            logger.info("Try: pip install --upgrade torch transformers")
        
        return {"available": False, "error": error_msg}


def calculate_rouge(generated: str, reference: str) -> Dict[str, Any]:
    """Calculate ROUGE scores between generated and reference"""
    if not HAS_ROUGE:
        return {"available": False}
    
    try:
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        scores = scorer.score(reference, generated)
        return {
            "available": True,
            "rouge1": float(scores["rouge1"].fmeasure),
            "rouge2": float(scores["rouge2"].fmeasure),
            "rougeL": float(scores["rougeL"].fmeasure),
        }
    except Exception as e:
        logger.warning(f"ROUGE calculation failed: {e}")
        return {"available": False, "error": str(e)}


def llm_judge_similarity(client: OpenAI, generated: str, reference: str) -> Dict[str, Any]:
    """Use LLM to judge similarity between generated and reference descriptions"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert in evaluating dataset descriptions. Compare the two descriptions and provide a similarity score from 0-1, where 1 means they describe the exact same thing.",
                },
                {
                    "role": "user",
                    "content": f"""Compare these two dataset descriptions and provide a similarity score (0-1):

Original Description:
{reference}

Generated Description:
{generated}

Respond with ONLY a JSON object like: {{"similarity": 0.85, "reason": "brief explanation"}}""",
                },
            ],
            temperature=0.3,
            max_tokens=200,
        )
        
        try:
            result = json.loads(response.choices[0].message.content)
            return {
                "available": True,
                "similarity": float(result.get("similarity", 0)),
                "reason": result.get("reason", ""),
            }
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM judge response")
            return {"available": False, "error": "JSON parse error"}
    except Exception as e:
        logger.warning(f"LLM judge failed: {e}")
        return {"available": False, "error": str(e)}
