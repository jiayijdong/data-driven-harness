import json

import pytest

from harness.annotator import Annotator
from harness.corpus import Paper, iter_papers
from harness.judge import Judge
from harness.llm import LLMOutputError, OpenAIChatModel
from harness.metrics import OVERALL
from harness.pipeline import read_jsonl, run_annotation, run_judging, score
from harness.schema import FIELD_NAMES, NULL

from .fakes import ScriptedModel, example_record, judged_fields

PAPER = Paper("paper-1", "Main text of the paper.", "Supporting information of the paper.")


def all_correct(system, user):
    return {"verdicts": {name: {"verdict": "correct", "reason": "ok"} for name in judged_fields(user)}}


def test_annotator_returns_a_complete_record_and_sees_the_whole_paper():
    model = ScriptedModel("annotator", lambda system, user: {"Ref_DOI": "10.0000/example", "Cell_architecture": "NIP"})
    record = Annotator(model).annotate(PAPER)
    assert list(record) == list(FIELD_NAMES)
    assert record["Cell_architecture"] == "NIP" and record["Perovskite_bandgap"] == NULL
    system, user = model.calls[0]
    assert "Main text of the paper." in user and "Supporting information of the paper." in user
    assert all(name in system for name in FIELD_NAMES)


def test_judge_receives_paper_candidate_and_field_instructions():
    model = ScriptedModel("judge", all_correct)
    verdicts = Judge(model).judge(PAPER, example_record())
    assert list(verdicts) == list(FIELD_NAMES)
    assert len(model.calls) == 1
    _, user = model.calls[0]
    assert "Main text of the paper." in user
    assert judged_fields(user) == example_record()
    assert "- Perovskite_bandgap: " in user


def test_judge_batches_fields_and_asks_again_for_skipped_ones():
    def skip_one_field_once(system, user):
        names = list(judged_fields(user))
        skipped = {"Ref_DOI"} if len(names) > 1 else set()
        return {"verdicts": {name: {"verdict": "incorrect", "reason": ""} for name in names if name not in skipped}}

    model = ScriptedModel("judge", skip_one_field_once)
    verdicts = Judge(model, fields_per_call=50).judge(PAPER, example_record())
    assert len(model.calls) == 3  # 50 + 47 fields, then the skipped field again
    assert all(entry["verdict"] == "incorrect" for entry in verdicts.values())


def test_judge_fails_when_verdicts_stay_missing():
    model = ScriptedModel("judge", lambda system, user: {"verdicts": {}})
    with pytest.raises(LLMOutputError):
        Judge(model).judge(PAPER, example_record())


def test_openai_model_retries_until_it_gets_a_json_object():
    class Completions:
        def __init__(self):
            self.replies = ["not json", "[1, 2]", '{"ok": true}']
            self.requests = []

        def create(self, **request):
            self.requests.append(request)
            message = type("Message", (), {"content": self.replies.pop(0)})
            return type("Response", (), {"choices": [type("Choice", (), {"message": message})]})

    completions = Completions()
    client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})})
    model = OpenAIChatModel("gpt-5-mini", client=client)
    assert model.complete_json("system", "user") == {"ok": True}
    assert len(completions.requests) == 3
    assert completions.requests[0]["model"] == "gpt-5-mini"
    assert completions.requests[0]["response_format"] == {"type": "json_object"}


def test_corpus_workflow_resumes_and_scores(tmp_path):
    corpus = tmp_path / "papers"
    for paper_id in ("paper-a", "paper-b"):
        (corpus / paper_id).mkdir(parents=True)
        (corpus / paper_id / "main.txt").write_text(f"Main text of {paper_id}.")
        (corpus / paper_id / "si.md").write_text(f"Supporting information of {paper_id}.")
    (corpus / "paper-c.txt").write_text("Main text of paper-c.")
    papers = list(iter_papers(corpus))
    assert [paper.paper_id for paper in papers] == ["paper-a", "paper-b", "paper-c"]
    assert papers[0].supporting_text and not papers[2].supporting_text

    records_path, verdicts_path = tmp_path / "out" / "records.jsonl", tmp_path / "out" / "verdicts.jsonl"
    annotator_model = ScriptedModel("annotator", lambda system, user: example_record())
    assert run_annotation(papers, Annotator(annotator_model), records_path, workers=2) == 0
    assert run_annotation(papers, Annotator(annotator_model), records_path) == 0
    assert len(annotator_model.calls) == 3  # the second run finds every paper done
    assert len(list(read_jsonl(records_path))) == 3

    def strict(system, user):
        # Rejects the reported PCE and claims the paper reports a bandgap the annotator left Null.
        wrong = {"JV_measured_reverse_scan_PCE", "Perovskite_bandgap"}
        return {
            "verdicts": {
                name: {"verdict": "incorrect" if name in wrong else "correct", "reason": ""}
                for name in judged_fields(user)
            }
        }

    judges = [Judge(ScriptedModel("lenient", all_correct)), Judge(ScriptedModel("strict", strict))]
    assert run_judging(papers, records_path, judges, verdicts_path, workers=2) == 0
    assert run_judging(papers, records_path, judges, verdicts_path) == 0
    assert len(list(read_jsonl(verdicts_path))) == 6

    rows = {row["category"]: row for row in score(records_path, verdicts_path)}
    # lenient judge: 100 %; strict judge: 95 of 97 fields correct.
    strict_accuracy = 100 * 95 / 97
    assert rows[OVERALL]["accuracy_mean"] == pytest.approx((100 + strict_accuracy) / 2)
    assert rows[OVERALL]["accuracy_std"] == pytest.approx((100 - strict_accuracy) / 2)
    assert rows["Reference Data"]["accuracy_mean"] == pytest.approx(100.0)
    assert rows["Reference Data"]["accuracy_std"] == pytest.approx(0.0)
    assert json.loads(records_path.read_text().splitlines()[0])["record"]["ETL_stack_sequence"] == "SnO2"
