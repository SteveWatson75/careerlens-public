"""Unit tests for deterministic BM25 evidence retrieval.

Synthetic evidence and competency fixtures only: no private data, no
evaluation annotations and no gold classifications are referenced
anywhere in this module.
"""

import inspect
import json
import math

import pytest

from careerlens.retrieval import (
    DEFAULT_B,
    DEFAULT_K1,
    DEFAULT_TOP_K,
    BM25Index,
    RetrievalConfig,
    evidence_document,
    retrieve,
    tokenize,
)
from careerlens.schemas import CareerEvidence


# --- Synthetic fixtures ------------------------------------------------


def make_record(
    record_id,
    text,
    *,
    organisation="",
    situation="",
    action=".",
    outcome=None,
    source="Synthetic test fixture",
    limitations=None,
):
    """One synthetic record whose searchable document is ``text``.

    ``action`` is punctuation-only and the optional fields are empty
    or absent, so ``evidence_document`` reduces to the title text and
    the document token count is easy to verify by hand.
    """

    return CareerEvidence(
        id=record_id,
        title=text,
        organisation=organisation,
        situation=situation,
        action=action,
        outcome=outcome,
        source=source,
        limitations=limitations if limitations is not None else [],
    )


def make_competency(competency_id, requirement):
    return {
        "id": competency_id,
        "track": "TECH",
        "level": "L3",
        "pillar": "Delivery",
        "requirement": requirement,
        "source_page": 1,
    }


# --- Tokenisation ------------------------------------------------------


def test_case_normalisation():
    assert tokenize("Alpha BETA gamma") == (
        "alpha",
        "beta",
        "gamma",
    )
    assert tokenize("ALPHA") == tokenize("alpha")
    assert tokenize("\u00df") == ("ss",)  # casefold


def test_punctuation_handling():
    assert tokenize("alpha, beta — gamma_2!") == (
        "alpha",
        "beta",
        "gamma",
        "2",
    )
    assert tokenize("co-operate, don't") == (
        "co",
        "operate",
        "don",
        "t",
    )
    assert tokenize("...") == ()


def test_unicode_text():
    assert tokenize("\u00c9COLE") == ("\u00e9cole",)
    # NFKC folds compatibility and decomposed forms together.
    assert tokenize("\uff21\uff2c\uff30\uff28\uff21") == (
        "alpha",
    )
    assert tokenize("e\u0301") == tokenize("\u00e9")
    assert tokenize("\u039b\u039f\u0393\u039f\u03a3") == (
        "\u03bb\u03bf\u03b3\u03bf\u03c3",
    )


def test_tokenisation_is_deterministic():
    text = "Alpha, BETA \u2014 gamma 2!"
    assert tokenize(text) == tokenize(text)


def test_query_and_documents_use_identical_rules():
    query_tokens = tokenize("Alpha! BETA")
    document_tokens = tokenize("alpha beta")
    assert set(query_tokens) == set(document_tokens)


# --- Configuration validation ------------------------------------------


def test_default_configuration():
    config = RetrievalConfig()
    assert config.k1 == DEFAULT_K1 == 1.5
    assert config.b == DEFAULT_B == 0.75
    assert config.top_k == DEFAULT_TOP_K == 5


@pytest.mark.parametrize("k1", [0, -1, 0.0, -0.5])
def test_rejects_non_positive_k1(k1):
    with pytest.raises(ValueError, match="k1"):
        RetrievalConfig(k1=k1)


@pytest.mark.parametrize("b", [-0.1, 1.1, -1, 2])
def test_rejects_b_outside_unit_interval(b):
    with pytest.raises(ValueError, match="b"):
        RetrievalConfig(b=b)


@pytest.mark.parametrize(
    "field,value",
    [
        ("k1", math.nan),
        ("k1", math.inf),
        ("k1", -math.inf),
        ("b", math.nan),
        ("b", math.inf),
        ("b", -math.inf),
    ],
)
def test_rejects_non_finite_parameters(field, value):
    with pytest.raises(ValueError, match="finite"):
        RetrievalConfig(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("k1", True),
        ("k1", "1.5"),
        ("k1", None),
        ("b", False),
        ("b", "0.5"),
        ("b", None),
    ],
)
def test_rejects_non_numeric_parameters(field, value):
    with pytest.raises(ValueError, match="finite"):
        RetrievalConfig(**{field: value})


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_rejects_non_positive_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        RetrievalConfig(top_k=top_k)


@pytest.mark.parametrize("top_k", [True, False, 5.0, "5"])
def test_rejects_boolean_or_non_integer_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        RetrievalConfig(top_k=top_k)


def test_accepts_boundary_configuration_values():
    assert RetrievalConfig(k1=2, b=0.0, top_k=1).b == 0.0
    assert RetrievalConfig(b=1.0).b == 1.0


# --- Document construction ---------------------------------------------


def test_document_uses_substantive_fields():
    record = CareerEvidence(
        id="EXP-TEST-001",
        title="Title token",
        organisation="Organisation token",
        situation="Situation token",
        action="Action token",
        outcome="Outcome token",
        source="Provenance token",
        limitations=["Limitation token"],
    )

    document = evidence_document(record)

    for token in (
        "Title token",
        "Organisation token",
        "Situation token",
        "Action token",
        "Outcome token",
        "Limitation token",
    ):
        assert token in document
    assert "Provenance token" not in document
    assert "EXP-TEST-001" not in document


def test_document_nullable_fields_are_handled():
    without_outcome = make_record(
        "EXP-TEST-001", "alpha", outcome=None
    )
    with_outcome = make_record(
        "EXP-TEST-002", "alpha", outcome="omega"
    )

    assert "omega" not in evidence_document(without_outcome)
    assert "omega" in evidence_document(with_outcome)
    assert tokenize(evidence_document(without_outcome)) == (
        "alpha",
    )
    assert tokenize(evidence_document(with_outcome)) == (
        "alpha",
        "omega",
    )


def test_document_drops_empty_optional_strings():
    record = make_record("EXP-TEST-001", "alpha", situation="")

    assert tokenize(evidence_document(record)) == ("alpha",)


def test_ids_and_source_are_not_searchable_features():
    first = make_record(
        "EXP-TEST-001", "alpha beta", source="source one"
    )
    second = make_record(
        "EXP-TEST-002", "alpha beta", source="source two"
    )

    assert evidence_document(first) == evidence_document(second)

    score_first = BM25Index([first]).search("alpha").selected[0]
    score_second = BM25Index([second]).search("alpha").selected[0]
    assert score_first.score == score_second.score


def test_retrieval_api_exposes_no_gold_annotation_input():
    parameters = set(
        inspect.signature(retrieve).parameters
    )
    assert parameters == {
        "competency_requirement",
        "evidence",
        "config",
    }


# --- Corpus statistics --------------------------------------------------


def test_corpus_statistics():
    records = [
        make_record("EXP-TEST-001", "alpha beta"),
        make_record("EXP-TEST-002", "alpha alpha gamma"),
    ]

    index = BM25Index(records)

    assert index.corpus_size == 2
    assert index.average_document_length == 2.5
    assert index.vocabulary_size == 3


def test_duplicate_evidence_ids_are_rejected():
    record = make_record("EXP-TEST-001", "alpha")

    with pytest.raises(ValueError, match="Duplicate"):
        BM25Index([record, record])


# --- BM25 scoring -------------------------------------------------------
#
# Hand calculation for the two-document corpus used below.
# Documents: D1 = "alpha beta" (|d| = 2), D2 = "alpha alpha gamma"
# (|d| = 3). Query: "alpha". N = 2, avgdl = 2.5, df(alpha) = 2.
#
#   IDF(alpha) = ln(1 + (2 - 2 + 0.5) / (2 + 0.5)) = ln(1.2)
#
#   D1: tf = 1, norm = 1 - 0.75 + 0.75 * (2 / 2.5) = 0.85
#       score = ln(1.2) * (1 * 2.5) / (1 + 1.5 * 0.85)
#             = ln(1.2) * 2.5 / 2.275
#   D2: tf = 2, norm = 1 - 0.75 + 0.75 * (3 / 2.5) = 1.15
#       score = ln(1.2) * (2 * 2.5) / (2 + 1.5 * 1.15)
#             = ln(1.2) * 5 / 3.725


def test_bm25_scores_match_hand_calculation():
    records = [
        make_record("EXP-TEST-001", "alpha beta"),
        make_record("EXP-TEST-002", "alpha alpha gamma"),
    ]

    result = BM25Index(records).search("alpha")

    expected_d1 = math.log(1.2) * 2.5 / 2.275
    expected_d2 = math.log(1.2) * 5 / 3.725

    assert result.matched_count == 2
    by_id = {
        item.evidence_id: item.score for item in result.selected
    }
    assert by_id["EXP-TEST-001"] == pytest.approx(
        expected_d1, rel=1e-12
    )
    assert by_id["EXP-TEST-002"] == pytest.approx(
        expected_d2, rel=1e-12
    )
    # Independent transcription of the documented formula.
    idf = math.log(
        1 + (2 - 2 + 0.5) / (2 + 0.5)
    )
    assert by_id["EXP-TEST-001"] == pytest.approx(
        idf * (1 * (1.5 + 1)) / (1 + 1.5 * (1 - 0.75 + 0.75 * (2 / 2.5))),
        rel=1e-12,
    )
    assert by_id["EXP-TEST-002"] == pytest.approx(
        idf * (2 * (1.5 + 1)) / (2 + 1.5 * (1 - 0.75 + 0.75 * (3 / 2.5))),
        rel=1e-12,
    )
    # Pinned to values computed from the hand calculation above.
    assert by_id["EXP-TEST-001"] == pytest.approx(
        0.20035335911423582, rel=1e-12
    )
    assert by_id["EXP-TEST-002"] == pytest.approx(
        0.24472692187107997, rel=1e-12
    )


def test_bm25_multiple_query_terms_sum_contributions():
    # |d| = 2 for both documents, avgdl = 2, df = 1 per term:
    # score = ln(1 + 1.5/1.5) * (1 * 2.5) / (1 + 1.5 * 1) per term.
    records = [
        make_record("EXP-TEST-001", "alpha beta"),
        make_record("EXP-TEST-002", "gamma delta"),
    ]

    result = BM25Index(records).search("alpha gamma")

    per_term = math.log(2) * 2.5 / 2.5
    scores = {
        item.evidence_id: item.score for item in result.selected
    }
    assert scores["EXP-TEST-001"] == pytest.approx(per_term)
    assert scores["EXP-TEST-002"] == pytest.approx(per_term)


def test_rare_terms_weigh_more_than_common_terms():
    records = [
        make_record("EXP-TEST-001", "rare filler filler"),
        make_record("EXP-TEST-002", "common filler filler"),
        make_record("EXP-TEST-003", "common other filler"),
    ]
    index = BM25Index(records)

    rare_score = index.search("rare").selected[0].score
    common_score = index.search("common").selected[0].score

    assert rare_score > common_score


def test_term_frequency_saturates():
    # Same length (10 tokens) so length normalisation cancels:
    # tf = 1 -> IDF * 2.5 / 2.5 = IDF
    # tf = 10 -> IDF * 25 / (10 + 1.5) = 2.174 * IDF
    records = [
        make_record("EXP-TEST-001", "alpha " + "x " * 9),
        make_record("EXP-TEST-002", "alpha " * 10),
    ]
    index = BM25Index(records)

    score_ten = index.search("alpha").selected[0].score
    score_one = index.search("alpha").selected[1].score

    assert score_ten > score_one
    # Ten occurrences must not multiply the score by ten.
    assert score_ten < 10 * score_one
    expected_ratio = (10 * 2.5 / (10 + 1.5)) / (2.5 / 2.5)
    assert score_ten / score_one == pytest.approx(
        expected_ratio, rel=1e-12
    )


def test_document_length_normalisation_penalises_long_documents():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record(
            "EXP-TEST-002",
            "alpha " + "filler " * 40,
        ),
    ]
    index = BM25Index(records)

    result = index.search("alpha")

    assert [
        item.evidence_id for item in result.selected
    ] == ["EXP-TEST-001", "EXP-TEST-002"]
    assert (
        result.selected[0].score > result.selected[1].score
    )


def test_zero_b_disables_length_normalisation():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record(
            "EXP-TEST-002", "alpha " + "filler " * 40
        ),
    ]
    index = BM25Index(records)

    result = index.search(
        "alpha", config=RetrievalConfig(b=0.0)
    )

    scores = [item.score for item in result.selected]
    assert scores[0] == pytest.approx(scores[1], rel=1e-12)


# --- Ranking -----------------------------------------------------------


def test_ties_break_by_ascending_evidence_id():
    records = [
        make_record("EXP-TEST-002", "alpha beta"),
        make_record("EXP-TEST-001", "alpha beta"),
    ]

    result = BM25Index(records).search("alpha")

    assert [
        item.evidence_id for item in result.selected
    ] == ["EXP-TEST-001", "EXP-TEST-002"]
    assert (
        result.selected[0].score == result.selected[1].score
    )


def test_rankings_are_repeatable():
    records = [
        make_record("EXP-TEST-001", "alpha beta"),
        make_record("EXP-TEST-002", "alpha alpha gamma"),
        make_record("EXP-TEST-003", "delta"),
    ]
    index = BM25Index(records)

    first = index.search("alpha gamma")
    second = index.search("alpha gamma")

    assert [
        (item.evidence_id, item.rank, item.score)
        for item in first.selected
    ] == [
        (item.evidence_id, item.rank, item.score)
        for item in second.selected
    ]


def test_input_order_does_not_affect_results():
    records = [
        make_record("EXP-TEST-001", "alpha beta"),
        make_record("EXP-TEST-002", "alpha alpha gamma"),
        make_record("EXP-TEST-003", "alpha delta"),
        make_record("EXP-TEST-004", "epsilon"),
        make_record("EXP-TEST-005", "beta gamma"),
    ]

    forward = BM25Index(records).search("alpha beta")
    backward = BM25Index(list(reversed(records))).search(
        "alpha beta"
    )

    assert [
        (item.evidence_id, item.score)
        for item in forward.selected
    ] == [
        (item.evidence_id, item.score)
        for item in backward.selected
    ]
    assert forward.metadata() == backward.metadata()


# --- Top-k and match-count behaviour ------------------------------------


def test_top_k_limits_selection_but_not_match_count():
    records = [
        make_record(f"EXP-TEST-00{position}", "alpha filler")
        for position in range(1, 6)
    ]

    result = BM25Index(records).search(
        "alpha", config=RetrievalConfig(top_k=2)
    )

    assert result.corpus_size == 5
    assert result.matched_count == 5
    assert result.selected_count == 2
    assert result.truncated_count == 3
    assert result.excluded_count == 3
    assert [item.rank for item in result.selected] == [1, 2]


def test_top_k_larger_than_corpus():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record("EXP-TEST-002", "alpha beta"),
        make_record("EXP-TEST-003", "alpha gamma"),
    ]

    result = BM25Index(records).search(
        "alpha", config=RetrievalConfig(top_k=99)
    )

    assert result.selected_count == 3
    assert result.truncated_count == 0
    assert result.excluded_count == 0


def test_fewer_than_k_positive_matches():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record("EXP-TEST-002", "beta alpha"),
        make_record("EXP-TEST-003", "gamma"),
        make_record("EXP-TEST-004", "delta"),
        make_record("EXP-TEST-005", "epsilon"),
    ]

    result = BM25Index(records).search(
        "alpha", config=RetrievalConfig(top_k=5)
    )

    assert result.matched_count == 2
    assert result.selected_count == 2
    assert result.zero_score_count == 3
    assert result.excluded_count == 3


def test_zero_score_documents_are_excluded():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record("EXP-TEST-002", "beta"),
    ]

    result = BM25Index(records).search("alpha")

    assert [
        item.evidence_id for item in result.selected
    ] == ["EXP-TEST-001"]


# --- Empty and no-match behaviour ---------------------------------------


@pytest.mark.parametrize("query", ["", "   ", "...", "\u2014"])
def test_empty_query_returns_explicit_empty_result(query):
    records = [make_record("EXP-TEST-001", "alpha")]

    result = BM25Index(records).search(query)

    assert result.status == "empty_query"
    assert result.selected == ()
    assert result.records == ()
    assert result.matched_count == 0
    assert result.excluded_count == result.corpus_size == 1


def test_empty_corpus_returns_explicit_empty_result():
    result = BM25Index([]).search("alpha")

    assert result.status == "empty_corpus"
    assert result.corpus_size == 0
    assert result.selected == ()
    assert result.excluded_count == 0


def test_no_matching_documents_returns_explicit_empty_result():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record("EXP-TEST-002", "beta"),
    ]

    result = BM25Index(records).search("gamma")

    assert result.status == "no_matching_evidence"
    assert result.matched_count == 0
    assert result.selected == ()
    assert result.records == ()


def test_no_implicit_fallback_to_full_context():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record("EXP-TEST-002", "beta"),
    ]

    result = BM25Index(records).search("gamma")

    assert result.records == ()
    assert result.excluded_count == len(records)


# --- Record preservation ------------------------------------------------


def test_original_evidence_records_are_returned_and_unmutated():
    records = [
        make_record("EXP-TEST-001", "alpha beta"),
        make_record("EXP-TEST-002", "alpha alpha gamma"),
        make_record("EXP-TEST-003", "delta"),
    ]
    before = [
        record.model_dump(mode="json") for record in records
    ]

    result = BM25Index(records).search("alpha")

    assert result.records[0] is records[1]
    assert result.records[1] is records[0]
    assert [
        record.model_dump(mode="json") for record in records
    ] == before


# --- Metadata ------------------------------------------------------------


def test_metadata_distinguishes_corpus_match_selection_and_exclusion():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record("EXP-TEST-002", "alpha beta"),
        make_record("EXP-TEST-003", "gamma"),
    ]

    result = BM25Index(records).search(
        "alpha", config=RetrievalConfig(top_k=1)
    )
    metadata = result.metadata()

    assert metadata["status"] == "matched"
    assert metadata["corpus_size"] == 3
    assert metadata["matched_count"] == 2
    assert metadata["selected_count"] == 1
    assert metadata["truncated_count"] == 1
    assert metadata["zero_score_count"] == 1
    assert metadata["excluded_count"] == 2
    assert metadata["configuration"] == {
        "k1": 1.5,
        "b": 0.75,
        "top_k": 1,
    }
    assert metadata["query_token_count"] == 1
    assert len(metadata["query_sha256"]) == 64


def test_metadata_is_reproducible_and_keeps_full_precision():
    records = [
        make_record("EXP-TEST-001", "alpha beta"),
        make_record("EXP-TEST-002", "alpha alpha gamma"),
    ]
    index = BM25Index(records)

    first = index.search("alpha").metadata()
    second = index.search("alpha").metadata()

    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True
    )
    assert (
        first["ranked"][0]["score"]
        == index.search("alpha").selected[0].score
    )


def test_metadata_records_ranked_ids_ranks_and_scores():
    records = [
        make_record("EXP-TEST-001", "alpha"),
        make_record("EXP-TEST-002", "alpha alpha"),
    ]

    metadata = BM25Index(records).search("alpha").metadata()

    assert [
        entry["evidence_id"] for entry in metadata["ranked"]
    ] == ["EXP-TEST-002", "EXP-TEST-001"]
    assert [
        entry["rank"] for entry in metadata["ranked"]
    ] == [1, 2]
    assert all(
        entry["score"] > 0 for entry in metadata["ranked"]
    )
