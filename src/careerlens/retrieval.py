"""Deterministic BM25 evidence retrieval for CareerLens.

This module implements the context-selection mechanism investigated as
Configuration B (base SLM with retrieval). It is retrieval
infrastructure only: no model inference, no network access and no
stochastic behaviour. Everything here is pure, deterministic and
library-only (Python standard library plus the existing schema types).

Algorithm (standard BM25 with the positive IDF formulation):

    score(q, d) = sum over distinct query terms t present in d of
        IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |d| / avgdl))

    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

where ``tf`` is the term frequency of ``t`` in ``d``, ``df(t)`` is the
number of documents containing ``t``, ``N`` is the corpus size, ``|d|``
is the document length in tokens and ``avgdl`` is the mean document
length. See docs/retrieval.md for the parameter meanings, the exact
tokenisation rules and the ranking conventions.

The module never mutates the evidence records it indexes: searches
return the original :class:`~careerlens.schemas.CareerEvidence`
objects unchanged.
"""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from careerlens.schemas import CareerEvidence


DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
DEFAULT_TOP_K = 5

RETRIEVAL_STATUS_MATCHED = "matched"
RETRIEVAL_STATUS_EMPTY_QUERY = "empty_query"
RETRIEVAL_STATUS_EMPTY_CORPUS = "empty_corpus"
RETRIEVAL_STATUS_NO_MATCH = "no_matching_evidence"

# Substantive evidence fields that form the searchable document.
# Evidence IDs, provenance labels and anything derived from the
# evaluation annotations are deliberately excluded.
DOCUMENT_FIELDS = (
    "title",
    "organisation",
    "situation",
    "action",
    "outcome",
    "limitations",
)

# Runs of Unicode word characters except underscore: letters and
# digits in any script. Everything else — punctuation, whitespace,
# underscore — separates tokens.
_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalise text for lexical retrieval.

    Applies NFKC normalisation followed by full Unicode case folding.
    Deterministic and identical for queries and documents.
    """

    return unicodedata.normalize("NFKC", text).casefold()


def tokenize(text: str) -> tuple[str, ...]:
    """Deterministically tokenise text for lexical retrieval.

    Case-normalises the text and extracts maximal runs of Unicode
    letters and digits. Punctuation and underscores separate tokens.
    No stemming, synonym expansion, stop-word removal or other
    semantic enrichment is applied. The same rules are used for
    queries and documents.
    """

    return tuple(_TOKEN_PATTERN.findall(normalize_text(text)))


def evidence_document(record: CareerEvidence) -> str:
    """Build the searchable text for one evidence record.

    Uses only the substantive schema fields listed in
    :data:`DOCUMENT_FIELDS`. The nullable ``outcome`` field is
    skipped when absent and empty strings are dropped. Record IDs and
    the provenance ``source`` label are never searchable features.
    """

    parts = [
        record.title,
        record.organisation,
        record.situation,
        record.action,
        record.outcome,
        *record.limitations,
    ]
    return "\n".join(part for part in parts if part)


def _require_finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class RetrievalConfig:
    """Validated BM25 retrieval configuration.

    ``k1`` controls term-frequency saturation (how quickly repeated
    occurrences of a term stop adding score), ``b`` controls document
    length normalisation (0 disables it, 1 fully normalises) and
    ``top_k`` is the maximum number of selected records.
    """

    k1: float = DEFAULT_K1
    b: float = DEFAULT_B
    top_k: int = DEFAULT_TOP_K

    def __post_init__(self) -> None:
        k1 = _require_finite_number("k1", self.k1)
        if k1 <= 0:
            raise ValueError(
                "k1 must be a finite number greater than 0"
            )

        b = _require_finite_number("b", self.b)
        if not 0.0 <= b <= 1.0:
            raise ValueError(
                "b must be a finite number between 0 and 1"
            )

        if isinstance(self.top_k, bool) or not isinstance(
            self.top_k, int
        ):
            raise ValueError("top_k must be a positive integer")
        if self.top_k < 1:
            raise ValueError("top_k must be a positive integer")


@dataclass(frozen=True)
class RetrievedEvidence:
    """One selected evidence record with its retrieval trace."""

    evidence_id: str
    rank: int
    score: float
    record: CareerEvidence


@dataclass(frozen=True)
class RetrievalResult:
    """The explicit outcome of one retrieval query.

    An empty ``selected`` tuple is a real result: no evidence matched.
    Callers must never substitute the full evidence corpus for an
    empty retrieval result.
    """

    query: str
    query_tokens: tuple[str, ...]
    config: RetrievalConfig
    corpus_size: int
    matched_count: int
    selected: tuple[RetrievedEvidence, ...]

    @property
    def selected_count(self) -> int:
        return len(self.selected)

    @property
    def excluded_count(self) -> int:
        """Records not selected: the full corpus minus the selection."""
        return self.corpus_size - self.selected_count

    @property
    def truncated_count(self) -> int:
        """Positive-score matches dropped by the top-k limit."""
        return self.matched_count - self.selected_count

    @property
    def zero_score_count(self) -> int:
        """Records with no query term overlap at all."""
        return self.corpus_size - self.matched_count

    @property
    def records(self) -> tuple[CareerEvidence, ...]:
        """The original evidence records, in rank order."""
        return tuple(item.record for item in self.selected)

    @property
    def status(self) -> str:
        if not self.query_tokens:
            return RETRIEVAL_STATUS_EMPTY_QUERY
        if self.corpus_size == 0:
            return RETRIEVAL_STATUS_EMPTY_CORPUS
        if self.matched_count == 0:
            return RETRIEVAL_STATUS_NO_MATCH
        return RETRIEVAL_STATUS_MATCHED

    def metadata(self) -> dict:
        """Structured, JSON-serialisable retrieval metadata.

        Full score precision is preserved; human-readable display may
        round, but recorded metadata never does. The query is
        represented by a hash and a token count so metadata can be
        compared without copying private framework text.
        """

        return {
            "status": self.status,
            "configuration": {
                "k1": self.config.k1,
                "b": self.config.b,
                "top_k": self.config.top_k,
            },
            "query_sha256": hashlib.sha256(
                self.query.encode("utf-8")
            ).hexdigest(),
            "query_token_count": len(self.query_tokens),
            "corpus_size": self.corpus_size,
            "matched_count": self.matched_count,
            "selected_count": self.selected_count,
            "excluded_count": self.excluded_count,
            "truncated_count": self.truncated_count,
            "zero_score_count": self.zero_score_count,
            "ranked": [
                {
                    "evidence_id": item.evidence_id,
                    "rank": item.rank,
                    "score": item.score,
                }
                for item in self.selected
            ],
        }


class BM25Index:
    """Immutable BM25 index over a fixed evidence corpus.

    Build once and reuse for many queries. Corpus statistics use only
    integer counts (document lengths, term frequencies, document
    frequencies) and are therefore exactly independent of the order
    in which records are supplied; score accumulation runs over query
    terms in sorted order, so results are bit-for-bit reproducible.
    """

    def __init__(self, records: Sequence[CareerEvidence]) -> None:
        self._records = tuple(records)

        seen_ids: set[str] = set()
        documents: list[tuple[str, ...]] = []
        for record in self._records:
            if record.id in seen_ids:
                raise ValueError(
                    f"Duplicate evidence ID in corpus: {record.id}"
                )
            seen_ids.add(record.id)
            documents.append(tokenize(evidence_document(record)))

        self._documents = tuple(documents)
        self._lengths = tuple(len(tokens) for tokens in documents)
        self._term_frequencies = tuple(
            Counter(tokens) for tokens in documents
        )

        document_frequencies: Counter[str] = Counter()
        for tokens in documents:
            document_frequencies.update(set(tokens))
        self._document_frequencies = document_frequencies

        self._corpus_size = len(self._records)
        total_length = sum(self._lengths)
        self._average_document_length = (
            total_length / self._corpus_size
            if self._corpus_size
            else 0.0
        )

    @property
    def corpus_size(self) -> int:
        return self._corpus_size

    @property
    def average_document_length(self) -> float:
        return self._average_document_length

    @property
    def vocabulary_size(self) -> int:
        return len(self._document_frequencies)

    def search(
        self,
        query: str,
        *,
        config: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        """Rank the corpus against one query.

        Documents are scored only on distinct query terms, in sorted
        term order. Documents with a score of exactly zero (no query
        term overlap) are excluded from the result. The result keeps
        at most ``config.top_k`` records, in descending score order
        with ties broken by ascending evidence ID. Fewer than
        ``top_k`` records are returned when fewer match; an explicit
        empty result is returned when nothing matches.
        """

        config = config if config is not None else RetrievalConfig()
        query_tokens = tokenize(query)

        scored: list[tuple[float, CareerEvidence]] = []
        if query_tokens and self._corpus_size:
            terms = sorted(set(query_tokens))
            for index, record in enumerate(self._records):
                term_frequencies = self._term_frequencies[index]
                matched_terms = [
                    term
                    for term in terms
                    if term_frequencies.get(term, 0)
                ]
                if not matched_terms:
                    continue
                length_normalisation = (
                    1.0
                    - config.b
                    + config.b
                    * (
                        self._lengths[index]
                        / self._average_document_length
                    )
                )
                score = 0.0
                for term in matched_terms:
                    tf = term_frequencies[term]
                    df = self._document_frequencies[term]
                    idf = math.log(
                        1.0
                        + (self._corpus_size - df + 0.5)
                        / (df + 0.5)
                    )
                    score += idf * (tf * (config.k1 + 1.0)) / (
                        tf + config.k1 * length_normalisation
                    )
                if score > 0.0:
                    scored.append((score, record))

        scored.sort(key=lambda item: (-item[0], item[1].id))

        selected = tuple(
            RetrievedEvidence(
                evidence_id=record.id,
                rank=rank,
                score=score,
                record=record,
            )
            for rank, (score, record) in enumerate(
                scored[: config.top_k], start=1
            )
        )

        return RetrievalResult(
            query=query,
            query_tokens=query_tokens,
            config=config,
            corpus_size=self._corpus_size,
            matched_count=len(scored),
            selected=selected,
        )


def retrieve(
    competency_requirement: str,
    evidence: Sequence[CareerEvidence],
    config: RetrievalConfig | None = None,
) -> RetrievalResult:
    """Retrieve evidence for one competency requirement.

    Convenience wrapper that indexes ``evidence`` and queries it with
    the target competency requirement text. Build a
    :class:`BM25Index` directly when querying the same corpus more
    than once.
    """

    return BM25Index(evidence).search(
        competency_requirement, config=config
    )
