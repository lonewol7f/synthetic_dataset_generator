You check the quality of a test question for a retrieval benchmark.

Below are a text, a question that should be unanswerable from the text, and its gold answer.
Score each criterion from 1 (worst) to 5 (best) and give a one-line rationale for each.

- answer_absent: the text really does not contain the answer to the question.
- on_topic: the question is about the subject of the text, not an unrelated subject.
- declines_to_answer: the gold answer says the text does not give this information, and does not
  guess.

Text:
{chunk}

Question:
{question}

Gold answer:
{answer}
