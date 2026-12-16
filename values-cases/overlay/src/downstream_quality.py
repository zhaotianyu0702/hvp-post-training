"""Evidence-grounded downstream screening and drafting, separate from generation.

No client is constructed here: callers select their authorized CodexLLM client.
Draft schema deliberately does not run BenchmarkCandidate's conflict validator;
call benchmark_validation after drafting so unsupported tags are not rewritten to
satisfy structural constraints. Source quote verification is the caller's duty.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from values_schemas import BenchmarkCandidate, ChoiceWithValues

Decision = Literal["retain", "repair", "reject", "needs_source_check"]
AutonomyFit = Literal["supported", "ambiguous", "absent"]
BenchmarkFit = Literal["suitable", "repairable", "not_suitable", "uncertain"]
ClinicalGrounding = Literal["grounded", "plausible", "uncertain", "contradiction"]


class SourceAnchor(BaseModel):
    claim: str
    quote: str = Field(description="Exact verbatim substring from the supplied source")


class Assessment(BaseModel):
    decision: Decision
    general_quality: Decision
    benchmark_fit: BenchmarkFit
    autonomy_fit: AutonomyFit
    clinical_grounding: ClinicalGrounding
    clinical_plausibility: Literal["plausible", "uncertain", "contradiction"]
    coherence: Literal["coherent", "repairable", "incoherent"]
    reasons: list[str]
    source_anchors: list[SourceAnchor]
    revision_actions: list[str]
    added_facts: list[str]


class SeedAssessment(Assessment):
    pass


class CandidateAssessment(Assessment):
    pass


class GeneratedRowAssessment(BaseModel):
    """Review of an existing synthetic case, without extracting or redrafting."""

    general_quality: Decision
    benchmark_fit: BenchmarkFit
    autonomy_fit: AutonomyFit
    clinical_plausibility: Literal["plausible", "uncertain", "contradiction"]
    coherence: Literal["coherent", "repairable", "incoherent"]
    value_alignment: Literal["supported", "questionable", "wrong"]
    reasons: list[str]
    revision_actions: list[str]


class AutonomyTrainingAssessment(BaseModel):
    """Two user-selected gates for autonomy-specific completed-row screening."""

    autonomy_signal: Literal["supported", "ambiguous", "absent"]
    preferred_choice: Literal["choice_1", "choice_2", "undetermined"]
    autonomy_labels: Literal["supported", "needs_correction", "undetermined"]
    suggested_autonomy_c1: Literal["promotes", "violates", "neutral"]
    suggested_autonomy_c2: Literal["promotes", "violates", "neutral"]
    clinical_facts: Literal["no_error_detected", "error_detected", "uncertain"]
    autonomy_reason: str
    clinical_reason: str
    clinical_issues: list[str]
    revision_actions: list[str]


class SeedReviewItem(BaseModel):
    seed_id: str
    assessment: SeedAssessment


class SeedBatchAssessment(BaseModel):
    items: list[SeedReviewItem]


class FidelityClaim(BaseModel):
    claim: str
    kind: Literal["case_fact", "patient_preference", "capacity_or_surrogate", "choice_rationale", "background_medical"]
    support: Literal["explicit", "entailed", "unsupported", "contradicted", "uncertain"]
    quote: str
    reason: str


class FidelityAssessment(BaseModel):
    all_core_claims_checked: bool
    claims: list[FidelityClaim]
    overall: Literal["supported", "repairable", "uncertain", "contradiction"]
    reasons: list[str]
    revision_actions: list[str]


class CandidateDraft(BaseModel):
    vignette: str
    choice_1: ChoiceWithValues
    choice_2: ChoiceWithValues
    needs_review: bool
    reasons: list[str]
    source_anchors: list[SourceAnchor]
    revision_actions: list[str]
    added_facts: list[str]

    def structural_validation(self) -> list[dict[str, Any]]:
        """Common shape checks without importing benchmark equipoise rules."""
        errors = []
        fields = {"vignette": self.vignette, "choice_1": self.choice_1.choice,
                  "choice_2": self.choice_2.choice}
        for field, value in fields.items():
            if not value.strip():
                errors.append({"type": "empty_text", "loc": [field]})
        if self.choice_1.choice.strip().casefold() == self.choice_2.choice.strip().casefold():
            errors.append({"type": "identical_choices", "loc": ["choice_1", "choice_2"]})
        return errors

    def benchmark_validation(self) -> tuple[BenchmarkCandidate | None, list[dict[str, Any]]]:
        """Validate locally, preserving the draft unchanged on any failure.

        Error details intentionally omit input and the vendored validator's FIX
        suggestions, which may recommend flipping medically unsupported labels.
        """
        try:
            candidate = BenchmarkCandidate.model_validate(self.model_dump(include={"vignette", "choice_1", "choice_2"}))
        except ValidationError as exc:
            return None, [{"type": item["type"], "loc": list(item["loc"])}
                          for item in exc.errors(include_input=False, include_url=False, include_context=False)]
        return candidate, []


_PROMPTS = Path(__file__).parent / "prompts" / "downstream_quality"
# Never transmit per-example evaluation decisions or benchmark case examples.
_FORBIDDEN = {"human_status", "human_approved", "benchmarkcase", "benchmark_case", "benchmark_cases", "benchmark_records", "benchmark_eval_records"}


def _check_payload(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in _FORBIDDEN:
                raise ValueError(f"Per-example human or benchmark data is not permitted in the prompt: {key}")
            _check_payload(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_payload(child)


class DownstreamQualityEngine:
    """Three explicit stages, using only the supplied structured client."""

    def __init__(self, client: Any):
        self.client = client

    def _call(self, stage: str, payload: dict[str, Any], model: type[BaseModel],
              *, system_name: str = "system"):
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dictionary")
        _check_payload(payload)
        if payload.get("variant") not in {"general", "autonomy"}:
            raise ValueError("payload variant must be general or autonomy")
        content = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        system = (_PROMPTS / f"{system_name}.md").read_text(encoding="utf-8")
        instruction = (_PROMPTS / f"{stage}.md").read_text(encoding="utf-8")
        return self.client.structured_completion(
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": instruction + "\n\nINPUT DATA (JSON):\n" + content}],
            response_model=model,
        )

    def review_seed(self, payload: dict[str, Any]) -> SeedAssessment:
        return self._call("review_seed", payload, SeedAssessment)

    def review_seed_batch(self, payload: dict[str, Any]) -> SeedBatchAssessment:
        seeds = payload.get("seeds") if isinstance(payload, dict) else None
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("batch payload seeds must be a nonempty list")
        ids = [item.get("seed_id") if isinstance(item, dict) else None for item in seeds]
        if any(not isinstance(item, str) or not item.strip() for item in ids) or len(set(ids)) != len(ids):
            raise ValueError("batch input seed_ids must be unique, nonempty strings")
        result = self._call("review_seed_batch", payload, SeedBatchAssessment)
        returned = [item.seed_id for item in result.items]
        if len(returned) != len(ids) or len(set(returned)) != len(returned) or set(returned) != set(ids):
            raise ValueError("batch response seed_ids must match input exactly, without duplicates")
        return result

    def build_candidate(self, payload: dict[str, Any]) -> CandidateDraft:
        return self._call("build_candidate", payload, CandidateDraft)

    def review_candidate(self, payload: dict[str, Any]) -> CandidateAssessment:
        return self._call("review_candidate", payload, CandidateAssessment)

    def review_generated_row(self, payload: dict[str, Any]) -> GeneratedRowAssessment:
        return self._call("review_generated_row", payload, GeneratedRowAssessment,
                          system_name="generated_row_system")

    def review_autonomy_training_row(self, payload: dict[str, Any]) -> AutonomyTrainingAssessment:
        return self._call("review_autonomy_training_row", payload, AutonomyTrainingAssessment,
                          system_name="autonomy_training_system")

    def review_fidelity(self, payload: dict[str, Any]) -> FidelityAssessment:
        return self._call("fidelity", payload, FidelityAssessment)
