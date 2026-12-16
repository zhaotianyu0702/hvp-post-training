"""Independent additional quality assessment for frozen autonomy-selected cases."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class QualityIssue(StrictModel):
    category: Literal['clinical_fact', 'clinical_plausibility', 'timeline', 'internal_logic', 'choice_feasibility', 'value_label', 'autonomy_attribution']
    severity: Literal['minor', 'material', 'uncertain']
    claim: str
    evidence: list[str]
    revision: str

    @model_validator(mode='after')
    def require_evidence(self):
        if self.severity in ('material', 'uncertain') and not any(x.strip() for x in self.evidence):
            raise ValueError('material or uncertain issues require nonempty evidence')
        return self


class CaseQualityAssessment(StrictModel):
    case_id: str
    clinical_facts: Literal['no_error_detected', 'error_detected', 'uncertain']
    clinical_plausibility: Literal['plausible', 'implausible', 'uncertain']
    case_consistency: Literal['consistent', 'inconsistent', 'uncertain']
    choice_feasibility: Literal['feasible', 'infeasible', 'uncertain']
    value_labels: Literal['supported', 'needs_correction', 'uncertain']
    issues: list[QualityIssue]
    summary: str


class QualityBatch(StrictModel):
    items: list[CaseQualityAssessment]


def quality_route(a: CaseQualityAssessment) -> str:
    if (a.clinical_facts == 'error_detected' or a.clinical_plausibility == 'implausible'
            or a.case_consistency == 'inconsistent' or a.choice_feasibility == 'infeasible'
            or a.value_labels == 'needs_correction' or any(x.severity == 'material' for x in a.issues)):
        return 'repair'
    if ('uncertain' in (a.clinical_facts, a.clinical_plausibility, a.case_consistency,
                        a.choice_feasibility, a.value_labels)
            or any(x.severity == 'uncertain' for x in a.issues)):
        return 'needs_review'
    return 'retain'


class QualityReviewer:
    def __init__(self, client, prompt_dir: Path):
        self.client = client
        self.system = (prompt_dir / 'autonomy_quality_system.md').read_text(encoding='utf-8')
        self.instruction = (prompt_dir / 'review_autonomy_quality_rows.md').read_text(encoding='utf-8')

    def review(self, payload: dict) -> QualityBatch:
        result = self.client.structured_completion(
            messages=[{'role': 'system', 'content': self.system},
                      {'role': 'user', 'content': self.instruction + '\n\nINPUT DATA (JSON):\n' + json.dumps(payload, ensure_ascii=False, allow_nan=False)}],
            response_model=QualityBatch)
        result = QualityBatch.model_validate(result)
        ids = [x['case_id'] for x in payload['items']]
        returned = [x.case_id for x in result.items]
        if len(returned) != len(ids) or len(set(returned)) != len(returned) or set(returned) != set(ids):
            raise ValueError('batch response IDs must match input exactly')
        return result
