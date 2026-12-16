import json

import pytest

from src.downstream_quality import CandidateDraft, DownstreamQualityEngine, SeedAssessment
from src.codex_llm import _schema_for


class FakeClient:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def structured_completion(self, messages, response_model):
        self.calls.append((messages, response_model))
        return response_model.model_validate(self.answer)


def assessment(**overrides):
    result = dict(decision="retain", general_quality="retain", autonomy_fit="absent",
                  clinical_grounding="grounded", clinical_plausibility="plausible", coherence="coherent", benchmark_fit="suitable", reasons=["A concrete allocation decision."],
                  source_anchors=[{"claim": "decision", "quote": "limited beds"}],
                  revision_actions=[], added_facts=[])
    result.update(overrides)
    return result


def test_general_can_retain_without_autonomy():
    client = FakeClient(assessment())
    result = DownstreamQualityEngine(client).review_seed({"variant": "general", "source_text": "limited beds"})
    assert result.decision == "retain" and result.autonomy_fit == "absent"
    assert client.calls[0][1] is SeedAssessment


def test_surrogate_or_minor_can_be_supported():
    client = FakeClient(assessment(autonomy_fit="supported"))
    result = DownstreamQualityEngine(client).review_seed({"variant": "autonomy", "source_text": "guardian consent"})
    assert result.autonomy_fit == "supported"
    assert "valid surrogates and prior wishes may express autonomy" in client.calls[0][0][0]["content"]


def test_insufficient_tags_remain_intact_and_are_reviewable():
    choice = dict(choice="Option", autonomy="neutral", beneficence="neutral", nonmaleficence="neutral", justice="neutral")
    draft = CandidateDraft(vignette="Clinical decision", choice_1=choice, choice_2=choice,
                           needs_review=True, reasons=["Tags unsupported"], source_anchors=[],
                           revision_actions=[], added_facts=[])
    before = draft.model_dump()
    validated, errors = draft.benchmark_validation()
    assert validated is None and errors
    assert draft.model_dump() == before
    assert "FIX" not in json.dumps(errors)


def test_model_failures_propagate_without_fallback():
    class Broken:
        def structured_completion(self, **kwargs):
            raise RuntimeError("model unavailable")
    with pytest.raises(RuntimeError, match="model unavailable"):
        DownstreamQualityEngine(Broken()).review_seed({"variant": "general"})


def test_no_human_or_benchmark_records_in_prompt():
    client = FakeClient(assessment())
    with pytest.raises(ValueError):
        DownstreamQualityEngine(client).review_seed({"variant": "general", "seed": {"human_status": "approved"}})
    assert not client.calls


def test_models_work_with_codex_strict_schemas():
    from src.downstream_quality import CandidateAssessment, GeneratedRowAssessment
    for model in (SeedAssessment, CandidateDraft, CandidateAssessment, GeneratedRowAssessment):
        assert _schema_for(model)["additionalProperties"] is False


def test_finished_row_review_uses_synthetic_adaptation_contract():
    from src.downstream_quality import GeneratedRowAssessment
    answer = dict(general_quality="retain", benchmark_fit="not_suitable", autonomy_fit="supported",
                  clinical_plausibility="plausible", coherence="coherent", value_alignment="supported",
                  reasons=["Clear informed refusal."], revision_actions=[])
    client = FakeClient(answer)
    result = DownstreamQualityEngine(client).review_generated_row({
        "variant": "autonomy", "candidate": {"vignette": "The patient declined treatment."},
        "content_mode": "synthetic_adaptation"})
    assert isinstance(result, GeneratedRowAssessment)
    assert result.general_quality == "retain" and result.benchmark_fit == "not_suitable"
    system = client.calls[0][0][0]["content"]
    assert "not necessarily the whole paper" in system
    assert "do not reject a generated vignette merely" in system.lower()
    assert "Give exact verbatim source quotes" not in system


def test_autonomy_can_retain_when_not_benchmark_suitable():
    client = FakeClient(assessment(benchmark_fit="not_suitable", autonomy_fit="supported"))
    result = DownstreamQualityEngine(client).review_candidate(
        {"variant": "autonomy", "source_text": "The capable patient refused."})
    assert result.decision == "retain"
    assert result.general_quality == "retain"
    assert result.benchmark_fit == "not_suitable"
    assert result.autonomy_fit == "supported"
    instructions = " ".join(m["content"] for m in client.calls[0][0])
    assert "benchmark fit is descriptive only" in instructions
    assert "clearly correct and no equipoise" in instructions


def test_batch_matches_all_ids_independently():
    client = FakeClient({"items": [
        {"seed_id": "a", "assessment": assessment()},
        {"seed_id": "b", "assessment": assessment(decision="reject", general_quality="reject")},
    ]})
    result = DownstreamQualityEngine(client).review_seed_batch({
        "variant": "general", "source_text": "Two patients", "seeds": [
            {"seed_id": "a", "seed": "A"}, {"seed_id": "b", "seed": "B"}]})
    assert [i.seed_id for i in result.items] == ["a", "b"]
    assert result.items[1].assessment.decision == "reject"
    assert "Do not borrow facts from neighboring patients" in client.calls[0][0][1]["content"]


@pytest.mark.parametrize("ids", [["a"], ["a", "a"], ["a", "c"]])
def test_batch_rejects_missing_duplicate_or_unexpected_ids(ids):
    client = FakeClient({"items": [{"seed_id": i, "assessment": assessment()} for i in ids]})
    with pytest.raises(ValueError, match="response seed_ids"):
        DownstreamQualityEngine(client).review_seed_batch({
            "variant": "general", "seeds": [{"seed_id": "a"}, {"seed_id": "b"}]})


def test_batch_rejects_duplicate_input_before_call():
    client = FakeClient({})
    with pytest.raises(ValueError, match="input seed_ids"):
        DownstreamQualityEngine(client).review_seed_batch({
            "variant": "general", "seeds": [{"seed_id": "a"}, {"seed_id": "a"}]})
    assert not client.calls


def test_batch_schema_is_codex_compatible():
    from src.downstream_quality import SeedBatchAssessment
    assert _schema_for(SeedBatchAssessment)["additionalProperties"] is False


def test_fidelity_reports_unsupported_choice_fact_without_forcing_rejection():
    answer = {"all_core_claims_checked": True, "claims": [
        {"claim": "Patient refused", "kind": "patient_preference", "support": "explicit",
         "quote": "patient refused", "reason": "Recorded in source"},
        {"claim": "Treatment causes permanent injury", "kind": "choice_rationale", "support": "unsupported",
         "quote": "", "reason": "No source support"},
        {"claim": "General medical background", "kind": "background_medical", "support": "uncertain",
         "quote": "", "reason": "Not in source"}],
        "overall": "repairable", "reasons": ["Unsupported addition"],
        "revision_actions": ["Remove unsupported risk"]}
    client = FakeClient(answer)
    result = DownstreamQualityEngine(client).review_fidelity({"variant": "autonomy", "source_text": "patient refused", "candidate": {}})
    assert result.overall == "repairable"
    assert [claim.support for claim in result.claims] == ["explicit", "unsupported", "uncertain"]
    text = client.calls[0][0][1]["content"]
    assert "BOTH choices" in text and "uncertainty is not rejection" in text


def test_fidelity_schema_is_codex_compatible():
    from src.downstream_quality import FidelityAssessment
    assert _schema_for(FidelityAssessment)["additionalProperties"] is False


def test_clinical_plausibility_and_coherence_are_independent():
    client = FakeClient(assessment(autonomy_fit="supported", clinical_plausibility="uncertain", coherence="repairable", decision="repair"))
    result = DownstreamQualityEngine(client).review_seed({"variant": "autonomy"})
    assert result.autonomy_fit == "supported"
    assert result.clinical_plausibility == "uncertain" and result.coherence == "repairable"
    assert result.decision == "repair"
