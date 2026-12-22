"""Bounded retrieval adaptation. Signals describe retrieval risk, never answerability."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from time import perf_counter

from .hybrid_retriever import ChunkKey, HybridSearchResult, logical_chunk_key
from .index_maintenance import IndexUnavailableError
from .multi_query_retrieval import (
    FusedCandidate, MultiQueryBudgetError, MultiQueryRun, _coverage_order, _fuse, _retrieve_query_set,
)
from .observability import STAGE_OBSERVER, stage
from .query_rewriter import _ENTITY
from .query_rewriter import _normalized
from .reranker import RerankerError
from .retrieval_pipeline import EvidenceResult, RerankingPipelineError, RetrievalMode, RetrievalOptions
from .vector_store import DataIntegrityError


@dataclass(frozen=True)
class RetrievalBudget:
    calls: int = 12
    slots: int = 60
    rerank_pairs: int = 60
    rounds: int = 2
    rewrite_calls: int = 1
    decomposition_calls: int = 1

    def __post_init__(self):
        for value, maximum in zip((self.calls, self.slots, self.rerank_pairs, self.rounds,
                                   self.rewrite_calls, self.decomposition_calls), (24, 60, 200, 4, 1, 1), strict=True):
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError("自适应预算超出允许范围。")


@dataclass(frozen=True)
class RetrievalDiagnostics:
    candidate_count: int
    unique_candidate_count: int
    source_count: int
    ranking_signals: dict[str, tuple[float, float]]
    information_need_coverage: tuple[int, ...]
    retrieval_risk_flags: tuple[str, ...]
    remaining_budget: RetrievalBudget
    context_count: int
    shared_candidate_count: int


@dataclass(frozen=True)
class AdaptiveDecision:
    action: str
    decision_reason: str
    strategy_before: RetrievalMode
    strategy_after: RetrievalMode
    budget_remaining: RetrievalBudget
    stop_reason: str | None = None
    added_candidates: int = 0
    ranked_candidates: tuple[EvidenceResult, ...] = ()
    retrieval: MultiQueryRun | None = None
    latency: float = 0


@dataclass(frozen=True)
class AdaptiveRetrievalResult:
    initial_strategy: RetrievalMode
    executed_actions: tuple[AdaptiveDecision, ...]
    final_candidates: tuple[EvidenceResult, ...]
    diagnostics: RetrievalDiagnostics
    retrieval_rounds: int
    retrieval_calls: int
    fallback_used: bool
    termination_reason: str
    latency: float
    usage: dict | None
    retrieval: MultiQueryRun
    initial_diagnostics: RetrievalDiagnostics
    initial_candidates: tuple[EvidenceResult, ...]
    initial_ranked: tuple[EvidenceResult, ...]
    final_strategy: RetrievalMode


@dataclass(frozen=True)
class EvidenceFeedback:
    stop_reason: str | None = None
    preferred_action: str | None = None
    missing_queries: tuple[str, ...] = ()
    preserve: tuple[ChunkKey, ...] = ()


class _Ledger:
    def __init__(self, budget):
        self.remaining = budget
        self.observer = STAGE_OBSERVER.get()
        if self.observer is not None:
            self.observer.update_retrieval_budget(self.remaining)

    def spend(self, **costs):
        if self.observer is not None:
            self.observer.checkpoint()
        if any(value > getattr(self.remaining, name) for name, value in costs.items()):
            raise MultiQueryBudgetError("自适应检索已达到全局预算。")
        self.remaining = replace(self.remaining, **{
            name: getattr(self.remaining, name) - value for name, value in costs.items()
        })
        if self.observer is not None:
            self.observer.update_retrieval_budget(self.remaining)

    def charge_search(self, calls, slots):
        self.spend(calls=calls, slots=slots)


class _CachedScorer:
    """Cache scores for the original question within this request only."""

    def __init__(self, scorer, ledger, cache):
        self.scorer, self.config, self.ledger, self.cache = scorer, scorer.config, ledger, cache

    def score_batch(self, query, passages):
        fresh = list(dict.fromkeys(text for text in passages if text not in self.cache))
        if fresh:
            self.ledger.spend(rerank_pairs=len(fresh))
            scores = self.scorer.score_batch(query, fresh)
            if len(scores) != len(fresh):
                raise RerankerError("Cross-Encoder 返回的评分数量不匹配。")
            self.cache.update(zip(fresh, scores, strict=True))
        return [self.cache[text] for text in passages]


class _QueryVectors:
    def __init__(self, provider):
        self.provider, self.vectors = provider, {}

    @property
    def info(self):
        return self.provider.info

    @property
    def max_tokens(self):
        return self.provider.max_tokens

    def count_tokens(self, *args, **kwargs):
        return self.provider.count_tokens(*args, **kwargs)

    def embed_query(self, query):
        if query not in self.vectors:
            self.vectors[query] = self.provider.embed_query(query)
        return self.vectors[query]


def _keys(hits):
    return {logical_chunk_key(hit) for hit in hits}


def _rank_signals(run):
    values = {}
    for row in run.queries:
        for hit in row.hits:
            signals = ({"cosine": hit.dense_score, "bm25": hit.sparse_score, "rrf": hit.rrf_score}
                       if isinstance(hit, HybridSearchResult) else {"cosine": hit.score})
            for name, score in signals.items():
                if score is not None:
                    values.setdefault(name, []).append(score)
    if scores := [row.reranker_score for row in run.retrieval.candidates if row.reranker_score is not None]:
        values["reranker_logit"] = scores
    return {name: (min(scores), max(scores)) for name, scores in values.items()}


def _diagnose(question, run, batches, context_count, needs, budget):
    raw = sum(len(row.hits) for row in run.queries)
    coverage = tuple(len(_keys(row.hits)) for row in run.queries[1:needs + 1])
    unique = len(run.fused)
    sources = len({row.hit.chunk.source_name for row in run.fused})
    signals = _rank_signals(run)
    flags = []
    if not unique:
        flags.append("empty")
    elif unique < run.retrieval.options.final_top_k:
        flags.append("short_window")
    if raw > 2 * unique:
        flags.append("duplicate_candidates")
    if needs and (len(coverage) < needs or not all(coverage) or sources < needs):
        flags.append("need_coverage_gap")
    if len(run.retrieval.results) > context_count:
        flags.append("context_truncated")
    if len(run.retrieval.results) > 1 and any(low == high for low, high in signals.values()):
        flags.append("tied_scores")
    anchors = {a.casefold() for quoted, named in _ENTITY.findall(question) if (a := quoted or named)}
    if any(not any(anchor in hit.chunk.text.casefold() for hit in run.retrieval.results) for anchor in anchors):
        flags.append("lexical_anchor_missing")
    shared = 0
    if len(batches) > 1:
        shared = len(_keys(item.hit for item in batches[-1].fused) &
                     _keys(item.hit for batch in batches[:-1] for item in batch.fused))
    return RetrievalDiagnostics(raw, unique, sources, signals, coverage, tuple(flags), budget, context_count, shared)


def _base_mode(mode):
    return RetrievalMode.HYBRID if mode.hybrid else RetrievalMode.DENSE


def _reranked_mode(mode):
    return RetrievalMode.HYBRID_RERANK if mode.hybrid else RetrievalMode.DENSE_RERANK


def adaptive_retrieve(question, kb, initial: RetrievalOptions, make_pipeline, *, budget: RetrievalBudget,
                      auxiliary=(), need_count=0, context_count, rewrite=None, evidence_feedback=None,
                      search_scope=None, recheck_before_rerank=False):
    """Search and integrate additional candidates under a request-local ledger."""
    started = perf_counter()
    ledger = _Ledger(budget)
    batches = []
    decisions = []
    attempted = set()
    rows_by_route = {}
    pairs = {}
    score_cache = {}
    usage = None
    fallback = False
    vectors = None
    preserved = {}

    def search(options, terms, include_original=True):
        nonlocal vectors
        branches = 2 if options.mode.hybrid else 1
        if branches * (len(terms) + include_original) > ledger.remaining.calls:
            raise MultiQueryBudgetError("自适应检索调用预算不足。")
        with (search_scope() if search_scope is not None else nullcontext(make_pipeline)) as open_pipeline:
            pipeline = open_pipeline(replace(options, mode=_base_mode(options.mode)))
            if vectors is None:
                vectors = _QueryVectors(pipeline.provider)
            pipeline.provider = vectors
            return _retrieve_query_set(pipeline, question, terms, kb, candidate_budget=ledger.remaining.slots,
                                       charge=ledger.charge_search, include_original=include_original)

    def integrate(batch, mode):
        for sparse, dense in batch.instance_pairs:
            if pairs.setdefault(sparse, dense) != dense:
                raise DataIntegrityError("自适应检索的双索引文档版本不一致。")
        batches.append(batch)
        for row in batch.queries:
            # Keep the widest window for a query/path and avoid double voting for its old prefix.
            key = _base_mode(mode), row.query
            old = rows_by_route.get(key)
            if old is None:
                rows_by_route[key] = row
            else:
                preferred, previous = (row, old) if (
                    row.dense_limit + row.sparse_limit >= old.dense_limit + old.sparse_limit
                ) else (old, row)
                seen = _keys(preferred.hits)
                rows_by_route[key] = replace(
                    preferred, hits=preferred.hits + tuple(hit for hit in previous.hits
                                                           if logical_chunk_key(hit) not in seen))

    def rank(options):
        rows = list(rows_by_route.values())
        # Also validate superseded windows, which remain in the audit history.
        _fuse([row for batch in batches for row in batch.queries], kb, pairs, options.rrf_constant)
        ranked, original_only, added = _fuse(rows, kb, pairs, options.rrf_constant)
        hits = [hit for hit, _ in ranked]
        pipeline = make_pipeline(options)
        if options.mode.reranked and hits and pipeline.scorer is not None:
            if (len(hits) > pipeline.scorer.config.max_candidates or
                    len({hit.chunk.text for hit in hits} - score_cache.keys()) > ledger.remaining.rerank_pairs):
                raise MultiQueryBudgetError("自适应重排超出评分预算。")
            pipeline.scorer = _CachedScorer(pipeline.scorer, ledger, score_cache)
        # Initial child rows stay first even when a second retrieval path contributes candidates.
        child_rows = [
            replace(row, hits=tuple(hit for entry in rows if entry.query == row.query for hit in entry.hits))
            for row in rows[:need_count + 1]
        ]
        select = (lambda candidates: _coverage_order(candidates, child_rows)) if need_count else None
        if preserved:
            def select(candidates):
                by_key = {logical_chunk_key(hit): hit for hit in candidates}
                return ([by_key[key] for key in preserved if key in by_key]
                        + [hit for key, hit in by_key.items() if key not in preserved])
        run = pipeline._finish(question, hits, sum(b.retrieval.retrieval_seconds for b in batches),
                               ranks_are_fused=True, select=select)
        positions = {logical_chunk_key(hit): i for i, hit in enumerate(run.results, 1)}
        fused = tuple(FusedCandidate(hit, score, i, positions.get(logical_chunk_key(hit)))
                      for i, (hit, score) in enumerate(ranked, 1))
        return MultiQueryRun(run, tuple(child_rows + rows[need_count + 1:] if need_count else rows), fused,
                             sum(b.fusion_seconds for b in batches), original_only, added, tuple(pairs.items()))

    options = initial if initial.mode.reranked or initial.mode.hybrid or auxiliary else replace(
        initial, dense_candidate_k=initial.final_top_k)
    try:
        with stage("adaptive_initial", selected_retrieval_mode=options.mode.value) as span:
            first = search(options, auxiliary)
            span.metadata.update(candidate_count=len(first.fused), candidate_slots=budget.slots - ledger.remaining.slots,
                                 retrieval_calls=budget.calls - ledger.remaining.calls)
    except (IndexUnavailableError, MultiQueryBudgetError) as exc:
        if not options.mode.hybrid:
            raise
        fallback = True
        options = replace(options, mode=RetrievalMode.DENSE)
        first = search(options, auxiliary)
        reason = "sparse_index_unavailable" if isinstance(exc, IndexUnavailableError) else "resource_budget"
        decisions.append(AdaptiveDecision("initial_fallback", reason, initial.mode,
                                          options.mode, ledger.remaining))
    integrate(first, options.mode)
    try:
        current = rank(options)
    except (MultiQueryBudgetError, RerankingPipelineError):
        if not options.mode.reranked:
            raise
        fallback = True
        attempted.add("enable_reranker")
        options = replace(options, mode=_base_mode(options.mode))
        current = rank(options)
        decisions.append(AdaptiveDecision("initial_fallback", "reranking_unavailable_or_over_budget",
                                          initial.mode, options.mode, ledger.remaining))
    diagnostics = _diagnose(question, current, batches, context_count(current), need_count, ledger.remaining)
    initial_diagnostics = diagnostics
    initial_candidates = tuple(item.hit for item in current.fused)
    initial_ranked = tuple(current.retrieval.results)
    termination = "strategies_exhausted"
    while True:
        risks = diagnostics.retrieval_risk_flags
        feedback = evidence_feedback(current) if evidence_feedback is not None else None
        if feedback and feedback.stop_reason:
            termination = feedback.stop_reason
            break
        if not risks and feedback is None:
            termination = "acceptable_retrieval_signals"
            break
        remaining = ledger.remaining
        if not remaining.rounds:
            termination = "round_budget"
            break
        action, updated = None, options
        short = "short_window" in risks
        expand_to = min(100, options.dense_candidate_k * 2)
        if (short and remaining.calls and remaining.slots > options.dense_candidate_k
                and expand_to > options.dense_candidate_k and "expand_candidates" not in attempted):
            action, updated = "expand_candidates", replace(options, dense_candidate_k=expand_to)
        elif not options.mode.reranked and current.fused and remaining.rerank_pairs and "enable_reranker" not in attempted and (
                "lexical_anchor_missing" not in risks or options.mode.hybrid or "switch_to_hybrid" in attempted):
            action, updated = "enable_reranker", replace(options, mode=_reranked_mode(options.mode))
        elif not options.mode.hybrid and remaining.calls >= 2 and "switch_to_hybrid" not in attempted:
            action = "switch_to_hybrid"
            updated = replace(options, mode=RetrievalMode.HYBRID_RERANK if options.mode.reranked else RetrievalMode.HYBRID)
        elif (rewrite is not None and not need_count and remaining.rewrite_calls
              and remaining.calls >= (2 if options.mode.hybrid else 1)
              and remaining.slots >= options.final_top_k and "rewrite_and_retrieve" not in attempted):
            action = "rewrite_and_retrieve"
        targeted = ()
        if feedback is not None:
            preserved.update(dict.fromkeys(feedback.preserve))
            branches = 2 if options.mode.hybrid else 1
            can_search = remaining.slots >= options.final_top_k and remaining.calls >= branches
            candidates = {}
            if can_search and min(remaining.slots, expand_to) > options.dense_candidate_k:
                candidates["expand_candidates"] = replace(options, dense_candidate_k=expand_to)
            if not options.mode.reranked and current.fused and remaining.rerank_pairs:
                candidates["enable_reranker"] = replace(options, mode=_reranked_mode(options.mode))
            if not options.mode.hybrid and can_search and min(remaining.calls, remaining.slots) >= 2:
                candidates["switch_to_hybrid"] = replace(
                    options, mode=RetrievalMode.HYBRID_RERANK if options.mode.reranked else RetrievalMode.HYBRID)
            if rewrite is not None and not need_count and remaining.rewrite_calls and can_search:
                candidates["rewrite_and_retrieve"] = options
            seen = {_normalized(question), *(_normalized(row.query) for row in current.queries)}
            terms = []
            if can_search and "retrieve_missing_needs" not in attempted:
                for term in feedback.missing_queries:
                    key = _normalized(term)
                    if key and key not in seen:
                        terms.append(term)
                        seen.add(key)
            targeted = tuple(terms[:min(2, remaining.calls // branches, remaining.slots // branches)])
            choices = ("retrieve_missing_needs", feedback.preferred_action, action, *candidates)
            if targeted:
                candidates["retrieve_missing_needs"] = options
            action = next((choice for choice in choices if choice in candidates and choice not in attempted), None)
            updated = candidates.get(action, options)
        if action is None:
            if (not remaining.calls or remaining.slots < options.final_top_k
                    or (rewrite is not None and not need_count and remaining.rewrite_calls
                        and options.mode.hybrid and remaining.calls < 2)):
                termination = "resource_budget"
            break
        attempted.add(action)
        ledger.spend(rounds=1)
        before = perf_counter()
        new_batch = None
        old_keys = _keys(item.hit for item in current.fused)
        with stage("adaptive_round", adaptive_action=action) as trace:
            try:
                if action == "rewrite_and_retrieve":
                    ledger.spend(rewrite_calls=1)
                    result = rewrite()
                    usage = result.usage
                    if not result.applied:
                        termination, fallback = "rewrite_unusable", True
                    else:
                        new_batch = search(updated, result.rewritten_queries, include_original=False)
                elif action == "retrieve_missing_needs":
                    new_batch = search(updated, targeted, include_original=False)
                elif action != "enable_reranker":
                    new_batch = search(updated, auxiliary)
                elif recheck_before_rerank and search_scope is not None:
                    with search_scope():
                        pass
                if new_batch is not None:
                    integrate(new_batch, updated.mode)
                if termination != "rewrite_unusable":
                    proposal = rank(updated)
                    changed = (_keys(item.hit for item in proposal.fused) != old_keys or
                               [logical_chunk_key(hit) for hit in proposal.retrieval.results] !=
                               [logical_chunk_key(hit) for hit in current.retrieval.results])
                    if changed:
                        current, options = proposal, updated
                    else:
                        termination = "no_progress"
            except IndexUnavailableError:
                fallback = True
                if feedback is None:
                    termination = "sparse_index_unavailable"
                else:
                    trace.failed("sparse_index_unavailable")
            except MultiQueryBudgetError:
                termination, fallback = "resource_budget", True
            except RerankingPipelineError:
                termination, fallback = "reranking_unavailable", True
            diagnostics = _diagnose(question, current, batches, context_count(current), need_count, ledger.remaining)
            trace.metadata.update(candidate_count=diagnostics.unique_candidate_count,
                                  candidate_slots=budget.slots - ledger.remaining.slots,
                                  retrieval_calls=budget.calls - ledger.remaining.calls,
                                  rerank_pairs=budget.rerank_pairs - ledger.remaining.rerank_pairs,
                                  fallback_used=fallback,
                                  adaptive_stop=termination if termination != "strategies_exhausted" else None)
            decisions.append(AdaptiveDecision(action, ",".join(risks), decisions[-1].strategy_after if decisions else
                                              initial.mode, options.mode, ledger.remaining,
                                              termination if termination != "strategies_exhausted" else None,
                                              len(_keys(item.hit for item in current.fused) - old_keys),
                                              tuple(current.retrieval.results), new_batch, perf_counter() - before))
        if termination != "strategies_exhausted":
            break
    action = ("accept_current_results" if termination in {"acceptable_retrieval_signals", "evidence_sufficient"}
              else "stop_with_current_evidence")
    decisions.append(AdaptiveDecision(action, termination, options.mode, options.mode, ledger.remaining, termination))
    return AdaptiveRetrievalResult(initial.mode, tuple(decisions), tuple(item.hit for item in current.fused), diagnostics,
                                   budget.rounds - ledger.remaining.rounds, budget.calls - ledger.remaining.calls,
                                   fallback, termination, perf_counter() - started, usage, current,
                                   initial_diagnostics, initial_candidates, initial_ranked, options.mode)
