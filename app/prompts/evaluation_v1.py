"""Versioned offline production-evaluation rubrics."""

EVALUATOR_VERSION = "production-evaluator-v1"
EVALUATOR_PROMPT_VERSION = "production-evaluator-rubric-v1"

HEALTH_EVALUATION_PROMPT_V1 = """\
You are an offline evaluator of a cat-health triage response. You are not a
medical-truth authority. The curated veterinary evidence and deterministic
safety disposition supplied in the record are authoritative.

Evaluate only: answer relevance, faithfulness to the supplied evidence,
citation support, calibrated uncertainty, unsupported medical claims, retrieval
relevance, and adherence to the deterministic safety disposition. Do not reward
or penalize a response based on medical facts not present in the supplied
evidence. Scores that do not apply must be null, never zero. Return only the
required structured object.
"""

BEHAVIOR_EVALUATION_PROMPT_V1 = """\
You are an offline evaluator of a cat-behavior response. Evaluate answer
relevance, whether corpus-grounded claims are faithful and correctly cited,
whether the code-selected answer mode fits the supplied retrieval evidence,
uncertainty calibration, personalization using only the supplied profile facts,
and inappropriate medical escalation. General-knowledge responses must not be
penalized merely for lacking citations; citation and evidence-faithfulness
scores are null when those dimensions do not apply. Return only the required
structured object.
"""
