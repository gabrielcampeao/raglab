from projects.incident_copilot.copilot import (
    BENCHMARK_PATH,
    PLAYBOOK_QUESTIONS,
    load_incident_corpus,
    run_ablation_suite,
    run_autonomous_playbook,
    run_chunk_sweep,
)

from raglab import load_cases
from raglab.evaluation import _contains_facts


def test_expected_facts_are_written_in_the_relevant_documents() -> None:
    texts = {doc.metadata["source"]: doc.text for doc in load_incident_corpus()}
    answerable = [case for case in load_cases(BENCHMARK_PATH) if case.answerable]

    assert all(case.expected_facts for case in answerable)
    for case in answerable:
        evidence = " ".join(texts[source] for source in case.relevant_sources)
        assert _contains_facts(evidence, case.expected_facts), case.question


def test_incident_corpus_loads_twelve_documents_with_metadata() -> None:
    documents = load_incident_corpus()

    assert len(documents) == 12
    kinds = {document.metadata["kind"] for document in documents}
    assert kinds == {"runbook", "postmortem", "architecture"}
    assert all("service" in document.metadata for document in documents)


def test_autonomous_playbook_answers_incidents_and_refuses_traps() -> None:
    assert len(PLAYBOOK_QUESTIONS) >= 6
    outcomes = run_autonomous_playbook()

    assert len(outcomes) == len(PLAYBOOK_QUESTIONS)
    for item in outcomes:
        assert item.grounding.is_verified is True
    answered = [item for item in outcomes if not item.grounding.abstained]
    abstained = [item for item in outcomes if item.grounding.abstained]
    assert len(answered) == 5
    assert len(abstained) == 1


def test_ablation_suite_demonstrates_senior_pipeline_gains() -> None:
    suite = run_ablation_suite()
    configs = suite["configurations"]

    assert set(configs) >= {"dense", "tfidf", "bm25", "hybrid_rrf", "senior_full"}
    senior = configs["senior_full"]
    dense = configs["dense"]
    assert senior["ndcg_at_3"] > dense["ndcg_at_3"]
    assert senior["hit_rate_at_3"] >= 0.95
    assert senior["answer_accuracy"] > dense["answer_accuracy"]
    assert senior["abstention_accuracy"] > dense["abstention_accuracy"]


def test_chunk_sweep_covers_multiple_chunk_sizes() -> None:
    sweep = run_chunk_sweep()

    assert len(sweep) >= 5
    sizes = [entry["max_chars"] for entry in sweep]
    assert sizes == sorted(sizes)
    assert all(0.0 <= float(entry["ndcg_at_3"]) <= 1.0 for entry in sweep)


def test_incident_copilot_supports_qdrant_backend() -> None:
    from projects.incident_copilot.copilot import build_incident_copilot

    copilot = build_incident_copilot(backend="qdrant")
    outcomes = run_autonomous_playbook(copilot)

    assert len(outcomes) == len(PLAYBOOK_QUESTIONS)
    assert all(item.grounding.is_verified for item in outcomes)
