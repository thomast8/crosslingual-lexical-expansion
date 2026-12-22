from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ExpandedWord(BaseModel):
    fr: Optional[float] = None
    de: Optional[float] = None
    it: Optional[float] = None
    en: Optional[float] = None


class Document(BaseModel):
    phrase: str
    detected_language: str
    language_correct: bool
    expanded_words: Optional[Dict[str, ExpandedWord]] = None


class Evaluation(BaseModel):
    documents: List[Document]


class EvaluationResults(BaseModel):
    translation_evaluation_per_target_language: Dict[str, float]
    translation_evaluation_per_language_pair: Dict[str, float]
    language_identification_accuracy: Dict[str, float]
    no_translations_count: int
    detailed_results: List[Dict[str, Any]]
