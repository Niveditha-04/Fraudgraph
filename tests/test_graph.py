"""
Unit test for agent/graph.py's human_review_reason, which labels why a case
went to human review in the memo text, instead of hardcoding "disagreement"
for every case.
"""
from agent.graph import PersonaResult, human_review_reason


def _verdict(v: str) -> PersonaResult:
    return PersonaResult(persona="x", verdict=v, confidence=0.5, reasoning="")


def test_unanimous_uncertain_is_labelled_as_such():
    results = [_verdict("uncertain"), _verdict("uncertain"), _verdict("uncertain")]
    assert human_review_reason(results) == "unanimous uncertain verdict"


def test_mixed_verdicts_are_labelled_as_disagreement():
    results = [_verdict("licit"), _verdict("illicit"), _verdict("uncertain")]
    assert human_review_reason(results) == "panel disagreement"
