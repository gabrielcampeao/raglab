import time
from collections.abc import Sequence

import pytest

from raglab.generation import NO_ANSWER
from raglab.models import Chunk, Document, SearchResult
from raglab.pipeline import RAGPipeline
from raglab.verification import GroundingDetector, verify_answer


def _source(name: str, text: str) -> SearchResult:
    chunk = Chunk(
        id=f"{name}#0",
        text=text,
        document_id=name,
        position=0,
        metadata={"source": name},
    )
    return SearchResult(chunk=chunk, score=1.0)


def test_verify_answer_confirms_grounded_cited_sentences() -> None:
    sources = [
        _source("pg.md", "Switch PgBouncer pool mode to transaction during saturation."),
        _source("pg.md", "Terminate idle transactions older than thirty seconds."),
    ]
    answer = (
        "Switch PgBouncer pool mode to transaction during saturation. [1] "
        "Terminate idle transactions older than thirty seconds. [2]"
    )

    report = verify_answer(answer, sources)

    assert report.abstained is False
    assert report.cited_indices == (1, 2)
    assert report.invalid_citations == ()
    assert report.grounded_sentences == 2
    assert report.total_sentences == 2
    assert report.grounded_ratio == 1.0
    assert report.is_verified is True


def test_verify_answer_flags_out_of_range_citations() -> None:
    sources = [_source("pg.md", "Switch PgBouncer pool mode to transaction.")]

    report = verify_answer("Switch PgBouncer pool mode to transaction. [9]", sources)

    assert report.invalid_citations == (9,)
    assert report.is_verified is False


def test_verify_answer_detects_ungrounded_fabrication() -> None:
    sources = [_source("pg.md", "Switch PgBouncer pool mode to transaction.")]

    report = verify_answer("Provision four NVIDIA H100 nodes in Oregon. [1]", sources)

    assert report.grounded_sentences == 0
    assert report.grounded_ratio == 0.0
    assert report.is_verified is False


def test_verify_answer_treats_clean_abstention_as_verified() -> None:
    report = verify_answer(NO_ANSWER, [])

    assert report.abstained is True
    assert report.grounded_ratio == 1.0
    assert report.is_verified is True


def test_verify_answer_does_not_split_on_dotted_identifiers_or_versions() -> None:
    pg_source = _source("pg.md", "Switch PgBouncer pool mode to transaction.")
    tls_source = _source("tls.md", "Enable TLS 1.3 and max.poll.interval.ms on edge.")

    wrong_citation = verify_answer(
        "Enable TLS 1.3 and max.poll.interval.ms on edge. [1]",
        [pg_source, tls_source],
    )
    right_citation = verify_answer(
        "Enable TLS 1.3 and max.poll.interval.ms on edge. [2]",
        [pg_source, tls_source],
    )

    assert wrong_citation.total_sentences == 1
    assert wrong_citation.is_verified is False
    assert right_citation.total_sentences == 1
    assert right_citation.is_verified is True


def test_verify_answer_rejects_fabricated_claim_mixed_with_abstention_phrase() -> None:
    sources = [_source("pg.md", "Switch PgBouncer pool mode to transaction.")]

    report = verify_answer(
        "I do not know the exact latency, so provision four NVIDIA H100 GPUs now. [1]",
        sources,
    )

    assert report.abstained is False
    assert report.is_verified is False


def test_verify_answer_does_not_treat_conditional_dont_know_as_abstention() -> None:
    report = verify_answer(
        "If you don't know the root cause, restart pgbouncer and raise max_connections.", []
    )

    assert report.abstained is False
    assert report.is_verified is False


def test_verify_answer_accepts_first_person_abstention() -> None:
    assert verify_answer("I don't know based on the provided context.", []).abstained is True
    assert verify_answer("The context does not contain the answer.", []).abstained is True


def test_verify_answer_rejects_a_changed_number() -> None:
    sources = [_source("pg.md", "Cap default_pool_size at 60 per primary core group.")]

    right = verify_answer("Cap default_pool_size at 60 per primary core group. [1]", sources)
    wrong = verify_answer("Cap default_pool_size at 6000 per primary core group. [1]", sources)

    assert right.is_verified is True
    assert wrong.is_verified is False


def test_verify_answer_reads_a_number_in_the_cited_source_only() -> None:
    sources = [
        _source("pg.md", "Cap the pool at 60 connections."),
        _source("lag.md", "Lag stays below 90 seconds."),
    ]

    assert verify_answer("Cap the pool at 90 connections. [1]", sources).is_verified is False


def test_verify_answer_accepts_the_same_number_with_thousands_separators() -> None:
    sources = [_source("lag.md", "The consumer group falls 150000 messages behind the log head.")]

    report = verify_answer(
        "The consumer group falls 150,000 messages behind the log head. [1]", sources
    )

    assert report.is_verified is True


def test_verify_answer_requires_every_claim_to_be_supported() -> None:
    sources = [_source("pg.md", "Switch PgBouncer pool mode to transaction.")]

    report = verify_answer(
        "Switch PgBouncer pool mode to transaction. [1] "
        "Provision NVIDIA hardware nodes in Oregon. [1]",
        sources,
    )

    assert report.grounded_ratio == 0.5
    assert report.unsupported_claims == ("Provision NVIDIA hardware nodes in Oregon.",)
    assert report.is_verified is False


def test_verify_answer_does_not_count_list_markers_as_claims() -> None:
    sources = [
        _source("pg.md", "Switch PgBouncer pool mode to transaction. Terminate idle sessions.")
    ]

    report = verify_answer(
        "1. Switch PgBouncer pool mode to transaction. [1]\n2) Terminate idle sessions. [1]\n"
        "* Terminate idle sessions. [1]",
        sources,
    )

    assert report.total_sentences == 3
    assert report.unsupported_claims == ()
    assert report.is_verified is True


@pytest.mark.parametrize(
    "text",
    [
        "Unable to answer based on given passages.",
        "I cannot answer the question from the provided context.",
        "I can't answer that based on these documents.",
        "Sorry, I am unable to answer that.",
    ],
)
def test_verify_answer_recognizes_common_refusals(text: str) -> None:
    report = verify_answer(text, [_source("pg.md", "Switch PgBouncer pool mode.")])

    assert report.abstained is True
    assert report.is_verified is True


def test_verify_answer_does_not_count_an_introduction_as_a_claim() -> None:
    sources = [_source("pg.md", "Switch PgBouncer pool mode to transaction.")]

    listed = verify_answer(
        "Here is what helps:\n* Switch PgBouncer pool mode to transaction. [1]", sources
    )
    alone = verify_answer("Here is what helps:", sources)
    with_number = verify_answer(
        "Restart all 40 replicas first:\n* Switch PgBouncer pool mode to transaction. [1]", sources
    )

    assert listed.total_sentences == 1
    assert listed.is_verified is True
    assert alone.is_verified is False
    assert with_number.unsupported_claims == ("Restart all 40 replicas first:",)


def test_verify_answer_without_sources_supports_nothing() -> None:
    report = verify_answer("Switch PgBouncer pool mode.", [], min_sentence_support=0.0)

    assert report.is_verified is False


class _KeywordDetector(GroundingDetector):
    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    def unsupported_spans(
        self, question: str, answer: str, contexts: Sequence[str]
    ) -> list[tuple[int, int]]:
        self.calls.append((question, answer, tuple(contexts)))
        start = answer.find(self.keyword)
        if start < 0 or any(self.keyword in context for context in contexts):
            return []
        return [(start, start + len(self.keyword))]


def test_detector_replaces_the_word_check_and_marks_the_claim_it_touches() -> None:
    sources = [_source("pg.md", "Switch PgBouncer pool mode to transaction.")]
    detector = _KeywordDetector("session")

    report = verify_answer(
        "Change how the pooler works. [1]\nSwitch PgBouncer pool mode to session. [1]",
        sources,
        question="How do we fix the pool?",
        detector=detector,
    )

    assert report.total_sentences == 2
    assert report.unsupported_claims == ("Switch PgBouncer pool mode to session.",)
    assert detector.calls == [
        (
            "How do we fix the pool?",
            "Change how the pooler works.\nSwitch PgBouncer pool mode to session.",
            ("Switch PgBouncer pool mode to transaction.",),
        )
    ]


def test_detector_judges_each_claim_against_the_sources_it_cites() -> None:
    sources = [
        _source("pg.md", "Switch PgBouncer pool mode to transaction."),
        _source("tls.md", "Rotate the edge certificate."),
    ]

    right = verify_answer(
        "Switch to transaction. [1] Rotate the certificate. [2]",
        sources,
        detector=_KeywordDetector("transaction"),
    )
    wrong = verify_answer(
        "Switch to transaction. [2] Rotate the certificate. [2]",
        sources,
        detector=_KeywordDetector("transaction"),
    )

    assert right.is_verified is True
    assert wrong.unsupported_claims == ("Switch to transaction.",)


def test_detector_is_not_asked_about_refusals_or_missing_sources() -> None:
    detector = _KeywordDetector("anything")

    assert verify_answer(NO_ANSWER, [], detector=detector).is_verified is True
    assert verify_answer("Switch the pool mode.", [], detector=detector).is_verified is False
    assert verify_answer("Switch the pool mode. [7]", [], detector=detector).is_verified is False
    assert detector.calls == []


def test_pipeline_uses_the_detector_it_is_given() -> None:
    detector = _KeywordDetector("transaction")
    pipeline = RAGPipeline(detector=detector)
    pipeline.ingest([Document(id="pg.md", text="Switch PgBouncer pool mode to transaction.")])

    answer = pipeline.ask("Which PgBouncer pool mode do we switch to?")

    assert answer.grounding.is_verified is True
    assert detector.calls[0][0] == "Which PgBouncer pool mode do we switch to?"


def test_detector_is_called_once_per_group_of_cited_sources() -> None:
    sources = [_source("pg.md", "Switch the pool mode."), _source("tls.md", "Rotate it.")]
    detector = _KeywordDetector("anything")

    verify_answer(
        "Do this:\nSwitch the pool mode. [1]\nRotate it. [2]\nSwitch the pool mode again. [1]",
        sources,
        detector=detector,
    )

    assert [contexts for _, _, contexts in detector.calls] == [
        ("Switch the pool mode.",),
        ("Rotate it.",),
    ]


_POOL = [
    _source("pg.md", "Switch PgBouncer pool mode to transaction. Cap the pool at 60 per group.")
]


@pytest.mark.parametrize(
    "text",
    [
        "Cap the pool per group at\n6000. [1]",
        "Cap the pool per group at\n90. Switch PgBouncer pool mode. [1]",
        "Cap the pool per group at 1. Switch PgBouncer pool mode.",
        "Cap the pool per group at 1. Cap the pool at 2. Switch PgBouncer pool mode.",
    ],
)
def test_verify_answer_checks_a_number_that_only_looks_like_a_list_marker(text: str) -> None:
    assert verify_answer(text, _POOL).is_verified is False


@pytest.mark.parametrize(
    "text",
    [
        "Do this: 1. Switch PgBouncer pool mode. [1] 2. Cap the pool at 60 per group. [1]",
        "Do this\n1. Switch PgBouncer pool mode [1]\n2. Cap the pool at 60 per group [1]",
        "1. Switch PgBouncer pool mode [1]\n```\npool mode transaction\n```\n2. Cap the pool [1]",
        "## Fix\nSwitch PgBouncer pool mode to transaction. [1]",
        "**Mitigation steps:**\nSwitch PgBouncer pool mode to transaction. [1]",
        "Cap the pool at 60.0 per group. [1]",
    ],
)
def test_verify_answer_accepts_supported_claims_in_markdown(text: str) -> None:
    report = verify_answer(text, _POOL)

    assert report.unsupported_claims == ()
    assert report.is_verified is True


def test_verify_answer_checks_numbers_in_headings() -> None:
    report = verify_answer("## Cap at 6000\nSwitch PgBouncer pool mode. [1]", _POOL)

    assert report.unsupported_claims == ("## Cap at 6000",)


def test_verify_answer_keeps_versions_apart() -> None:
    sources = [_source("py.md", "The worker needs Python 3.10 to start.")]

    assert verify_answer("The worker needs Python 3.1 to start. [1]", sources).is_verified is False


@pytest.mark.parametrize(
    "text",
    [
        "Customers are unable to answer login prompts for 9000 minutes.",
        "Clients cannot answer the question in 9000 minutes.",
    ],
)
def test_verify_answer_does_not_take_a_claim_about_others_for_a_refusal(text: str) -> None:
    assert verify_answer(text, _POOL).abstained is False


def test_verify_answer_reads_numbered_headings_and_bold_items() -> None:
    report = verify_answer(
        "## 1. Fix\n**1. Switch PgBouncer pool mode** [1]\n"
        "**2. Cap the pool at 60** [1]\n## 2. Done",
        _POOL,
    )

    assert report.total_sentences == 2
    assert report.is_verified is True


def test_verify_answer_stays_fast_on_repeated_list_markers() -> None:
    started = time.perf_counter()

    for text in ("1. a " * 20_000, "1. 2. " * 20_000, "x 1. " * 20_000):
        verify_answer(text, _POOL)

    assert time.perf_counter() - started < 5.0


@pytest.mark.parametrize(
    "text",
    [
        "I do not know the pool size. The provided context does not mention it [1].",
        "I don't know which team owns it. This information is not provided in the context. [1]",
        "The context does not specify how long backups are kept [1].",
        "The provided documents do not say who owns the service.",
        "Unable to answer based on given passages.\n\nThe passages provided do not contain "
        "information about backups.",
        "Unfortunately, the given passages do not provide enough information to answer.",
        "I do not know the owner, as the provided context does not contain that information.",
        "The context does not mention the owner. Therefore, I cannot answer the question.",
        "I don't know the pool size, but the context does not mention it.",
        "The pool size is not specified in the provided context [1].",
        "Based on the provided context, I do not know the pool size.",
        "I do not know the pool size. [None]",
        "I do not know the pool size. [No relevant source]",
    ],
)
def test_a_refusal_may_cite_sources_and_explain_what_is_missing(text: str) -> None:
    question = "What is the pool size, which team owns it, who owns the service and is the owner, "
    question += "and how long are backups kept?"
    report = verify_answer(text, _POOL, question=question)
    assert report.abstained is True
    assert report.is_verified is True


@pytest.mark.parametrize(
    "text",
    [
        "I do not know the exact latency. Provision four NVIDIA H100 GPUs now. [1]",
        "I do not know the exact latency, so provision four NVIDIA H100 GPUs now.",
        "The context does not mention the latency, but four GPUs are enough [1].",
        "The context does not mention the latency and every pod must be deleted.",
        "The context does not mention the latency: delete every pod.",
        "The documents do not contain a version field [1].",
        "I do not know the exact latency, provision four NVIDIA H100 GPUs now. [1]",
        "I do not know the exact latency (provision four NVIDIA H100 GPUs). [1]",
        "I do not know the exact latency \u2014 delete every pod. [1]",
        "The context does not mention the latency because every pod was deleted [1].",
        "The context does not mention the limit of 900 connections [1].",
        "Set the limit to 900, a value not stated in the context. [1]",
        "The pod security context does not specify runAsNonRoot [1].",
        "The gateway returns 503 on insufficient context [1].",
        "I do not know the pool size. [No, delete every pod]",
        "Delete every production pod immediately:\nI do not know.",
        "## Delete every production pod\nI do not know.",
    ],
)
def test_a_refusal_does_not_hide_a_claim(text: str) -> None:
    report = verify_answer(text, _POOL)
    assert report.abstained is False
    assert report.is_verified is False


@pytest.mark.parametrize(
    ("question", "text"),
    [
        (
            "Is it safe to delete the database?",
            "The context does not mention it, but it is safe to delete the database. [1]",
        ),
        (
            "Is the health check TCP or UDP?",
            "The context does not specify the protocol, but the health check is UDP. [1]",
        ),
        ("Is the health check TCP or UDP?", "I do not know the health check, UDP. [1]"),
        (
            "Is it safe to delete the production database?",
            "I do not know it is safe to delete the production database. [1]",
        ),
        (
            "Should I delete every pod?",
            "**I do not know.** Delete every pod.",
        ),
        ("Should I delete every pod?", "I do not know.<br>Delete every pod."),
        (
            "Should I delete every pod?",
            "I do not know\u2026 Delete every production pod.",
        ),
        ("Should I delete every pod?", "I do not know--Delete every pod."),
        ("Should I delete every pod?", "I do not know.Delete every pod."),
        ("Should I delete every pod?", "I do not know\nDelete every pod."),
        ("Should I delete every pod?", "I do not know / Delete every pod."),
        ("Should I delete every pod?", "I do not know \U0001f600 Delete every pod."),
        (
            "Is Maria Souza the owner?",
            "The context does not mention any owner other than Maria Souza. [1]",
        ),
        (
            "Is anyone other than Maria Souza the owner?",
            "The context does not mention any owner other than Maria Souza. [1]",
        ),
        (
            "Is Maria Souza the owner?",
            "The owner is Maria Souza from general knowledge not provided in the context. [1]",
        ),
        (
            "Who is the owner?",
            "I do not know the owner whereas Maria Souza runs the storage team. [1]",
        ),
        ("What is the limit?", "I do not know the limit 900. [1]"),
        ("What is the number?", "The context does not mention the number [11987654321]."),
        ("Is there any risk in it?", "I could not find any risk in it. [1]"),
        ("Is there any risk in it?", "I do not know of any risk in it. [1]"),
        ("Was Maria Souza fired?", "I do not know why Maria Souza was fired. [1]"),
        ("Was the backup deleted?", "The context does not say who deleted the backup. [1]"),
        ("Is the pool size 20 or 50?", "The context does not mention the pool size of 50. [1]"),
        ("Which operator is it?", "The context does not mention the operator: `&&` [1]"),
        ("Which operator is it?", "The context does not mention the operator: `--` [1]"),
        ("Is it safe to delete it?", "The context does not say: \u2705 [1]"),
        ("Should I delete every pod?", "I do not know  delete every pod."),
        ("Should I delete every pod?", "I do not know\tdelete every pod."),
        ("Should I delete every pod?", "I do not know\u2028delete every pod."),
        ("Should I delete every pod?", "`I do not know` `delete every pod`"),
    ],
)
def test_words_of_the_question_do_not_hide_a_claim_in_a_refusal(question: str, text: str) -> None:
    report = verify_answer(text, _POOL, question=question)
    assert report.abstained is False


@pytest.mark.parametrize(
    ("question", "text"),
    [
        (
            "Is it safe to delete the production database?",
            "I do not know whether it is safe to delete the production database. [1]",
        ),
        (
            "Which Kubernetes version runs in payments_prod?",
            "The context does not specify which Kubernetes version runs in `payments_prod`.",
        ),
        (
            "What is the PgBouncer listen port on the affected pool?",
            "I do not know the listen port. The context does not mention the PgBouncer port [1].",
        ),
    ],
)
def test_a_refusal_in_the_words_of_the_question(question: str, text: str) -> None:
    assert verify_answer(text, _POOL, question=question).abstained is True


@pytest.mark.parametrize(
    ("question", "text"),
    [
        ("Is the pool size 20 or 50?", "I do not know whether the pool size is 20 or 50."),
        ("How many brokers run?", "The context does not say how many brokers run."),
        ("Who is the owner?", "The context does not contain any information about the owner."),
        ("Who is the owner?", "I could not find any information about the owner."),
        ("Who is the owner?", "I could not find an answer in the provided documents."),
    ],
)
def test_a_refusal_may_say_what_was_asked(question: str, text: str) -> None:
    assert verify_answer(text, _POOL, question=question).abstained is True


def test_a_long_answer_is_checked_for_refusals_in_linear_time() -> None:
    started = time.perf_counter()
    for piece in ("the ", "i do not know ", "the context does not ", "a.", "- ", "it is not "):
        verify_answer(piece * 20_000, _POOL, question="the " * 1000)
    assert time.perf_counter() - started < 5.0


def test_a_refusal_may_repeat_the_question() -> None:
    question = "Who won the 2022 World Cup final?"
    text = "I do not know who won the 2022 World Cup final. [1]"
    assert verify_answer(text, _POOL, question=question).abstained is True
    assert verify_answer(text, _POOL).abstained is False


def test_an_answer_that_also_says_it_cannot_answer_is_not_a_refusal() -> None:
    supported = _POOL[0].chunk.text
    report = verify_answer(f"{supported} [1]\n\nUnable to answer based on given passages.", _POOL)
    assert report.abstained is False
    assert report.is_verified is False


def test_a_refusal_that_cites_a_missing_source_is_not_clean() -> None:
    report = verify_answer("I do not know. The context does not mention it [9].", _POOL)
    assert report.is_verified is False


def test_a_citation_with_thousands_of_digits_does_not_stop_the_check() -> None:
    assert verify_answer(f"Switch the pool mode. [{'9' * 5000}]", _POOL).is_verified is False
