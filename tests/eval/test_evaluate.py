from groundset.eval.cases import Case
from groundset.eval.evaluate import evaluate
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from tests.pipeline.conftest import judge_reply, make_config, verdict_reply


def case(label: str, sample_type: str = "factual", n: int = 1) -> Case:
    return Case(
        id=f"{sample_type}-{label}-{n}",
        sample_type=sample_type,
        chunk_text="The kettle boils water in two minutes.",
        question="How long does the kettle take?",
        answer="Two minutes",
        label=label,
        origin="labels",
    )


def judge(*replies: str) -> ModelClient:
    return ModelClient(StubBackend(list(replies)))


def test_the_judge_agrees_with_a_matching_label_and_misses_when_it_accepts_a_bad_one() -> None:
    cases = [case("good"), case("bad")]

    report = evaluate(cases, make_config(), judge(judge_reply(), judge_reply()))

    assert report.overall.total == 2
    assert report.overall.agree == 1
    assert report.overall.accepted_bad == 1
    assert report.overall.rejected_good == 0
    assert report.by_type["factual"].agree == 1


def test_a_rejected_good_sample_is_counted_apart_from_an_accepted_bad_one() -> None:
    cases = [case("good", "factual"), case("good", "unanswerable")]
    replies = [
        judge_reply(5, 2, 5),
        verdict_reply(answer_absent=5, on_topic=5, declines_to_answer=5),
    ]

    report = evaluate(cases, make_config(), judge(*replies))

    assert report.overall.rejected_good == 1
    assert report.by_type["factual"].rejected_good == 1
    assert report.by_type["unanswerable"].agree == 1
    assert report.by_type["unanswerable"].rejected_good == 0


def test_a_reply_the_judge_cannot_give_in_the_right_shape_is_no_verdict_not_a_disagreement() -> (
    None
):
    report = evaluate([case("good")], make_config(), judge("not json", "still not json"))

    assert report.overall.no_verdict == 1
    assert report.overall.agree == 0
    assert report.overall.rejected_good == 0
