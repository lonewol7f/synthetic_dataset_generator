from groundset.eval.cases import Case
from groundset.eval.evaluate import evaluate
from groundset.models.client import ModelClient
from tests.pipeline.conftest import make_config, verdict_reply


class SchemaRecorder:
    model = "recorder"

    def __init__(self) -> None:
        self.schemas: list[dict[str, object]] = []

    def complete(self, prompt: str, json_schema: dict[str, object]) -> str:
        self.schemas.append(json_schema)
        return verdict_reply(answer_absent=5, on_topic=5, declines_to_answer=5)


def test_the_unanswerable_judge_is_asked_for_its_rationale_before_its_score() -> None:
    backend = SchemaRecorder()
    case = Case(
        id="u",
        sample_type="unanswerable",
        chunk_text="Text.",
        question="Q?",
        answer="The passage does not say.",
        label="good",
        origin="test",
    )

    evaluate([case], make_config(), ModelClient(backend))

    definitions = backend.schemas[0]["$defs"]
    assert isinstance(definitions, dict)
    [shape] = definitions.values()
    assert list(shape["properties"]) == ["rationale", "score"]
