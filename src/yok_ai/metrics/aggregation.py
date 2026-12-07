"""Pure deterministic calculation helpers for latencies, rates, tokens, and throughput."""

from __future__ import annotations

import math
import statistics
from typing import Dict, List, Optional, Sequence

from yok_ai.metrics.types import (
    LatencyStatistics,
    ModelInvocationRecord,
    ModelRoleMetrics,
    TokenAccountingMetrics,
)


def ns_to_seconds(duration_ns: Optional[int]) -> Optional[float]:
    """Convert non-negative Ollama nanoseconds safely into seconds, preserving None."""
    if duration_ns is None:
        return None
    if isinstance(duration_ns, bool) or not isinstance(duration_ns, int) or duration_ns < 0:
        return None
    return round(duration_ns / 1_000_000_000.0, 9)


def safe_rate(numerator: int, denominator: int) -> Optional[float]:
    """Compute bounded ratio cleanly, returning None when denominator is zero or non-positive."""
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 6)


def compute_generation_throughput(
    eval_tokens: Optional[int],
    eval_duration_seconds: Optional[float],
) -> Optional[float]:
    """Compute tokens/sec strictly from positive eval_duration and reported eval_tokens."""
    if eval_tokens is None or eval_tokens < 0:
        return None
    if eval_duration_seconds is None or eval_duration_seconds <= 0.0:
        return None
    return round(float(eval_tokens) / float(eval_duration_seconds), 4)


def compute_percentile_inclusive(sorted_samples: Sequence[float], percentile: float) -> Optional[float]:
    """Compute inclusive linear-interpolated percentile (R-7: index = p * (n - 1))."""
    n = len(sorted_samples)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_samples[0])
    pos = percentile * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_samples[lo])
    frac = pos - lo
    return float(sorted_samples[lo]) + frac * (float(sorted_samples[hi]) - float(sorted_samples[lo]))


def compute_latency_stats(samples: Sequence[float]) -> LatencyStatistics:
    """Compute min/max/mean/median/p95/total latency metrics cleanly over arbitrary sample sizes."""
    valid = sorted(float(x) for x in samples if x is not None and not isinstance(x, bool) and x >= 0.0)
    n = len(valid)
    if n == 0:
        return LatencyStatistics(sample_count=0, total_seconds=0.0)
    total = round(sum(valid), 6)
    return LatencyStatistics(
        sample_count=n,
        min_seconds=round(valid[0], 6),
        max_seconds=round(valid[-1], 6),
        mean_seconds=round(total / n, 6),
        median_seconds=round(float(statistics.median(valid)), 6),
        p95_seconds=round(float(compute_percentile_inclusive(valid, 0.95)), 6),
        total_seconds=total,
    )


def _completeness_label(complete: int, partial: int, without: int) -> str:
    total = complete + partial + without
    if total == 0 or (complete == 0 and partial == 0):
        return "unavailable"
    if complete == total:
        return "complete"
    return "partial"


def aggregate_model_role_metrics(
    role: str,
    configured_model: str,
    records: Sequence[ModelInvocationRecord],
) -> ModelRoleMetrics:
    """Aggregate ModelRoleMetrics strictly from measured ModelInvocationRecord entries."""
    if not records:
        return ModelRoleMetrics(role=role, configured_model=configured_model)

    reported_models: List[str] = []
    attempted = len(records)
    succeeded = 0
    failed = 0
    empty = 0
    truncated = 0
    malformed = 0
    regens = 0

    prompt_sum: Optional[int] = None
    comp_sum: Optional[int] = None
    complete_cnt = 0
    partial_cnt = 0
    without_cnt = 0

    latencies: List[float] = []
    prov_total_sum: Optional[float] = None
    prov_load_sum: Optional[float] = None
    prov_prompt_eval_sum: Optional[float] = None
    prov_eval_sum: Optional[float] = None

    throughput_tokens = 0
    throughput_eval_secs = 0.0
    throughput_inv_count = 0

    for rec in records:
        if rec.reported_model and rec.reported_model not in reported_models:
            reported_models.append(rec.reported_model)
        if rec.succeeded:
            succeeded += 1
        else:
            failed += 1
        if rec.empty_response:
            empty += 1
        if rec.truncated_response:
            truncated += 1
        if rec.malformed_tool_call:
            malformed += 1
        if rec.is_recovery_regeneration:
            regens += 1

        p = rec.prompt_tokens_reported
        c = rec.completion_tokens_reported
        if p is not None and c is not None:
            complete_cnt += 1
            prompt_sum = (prompt_sum or 0) + p
            comp_sum = (comp_sum or 0) + c
        elif p is not None or c is not None:
            partial_cnt += 1
            if p is not None:
                prompt_sum = (prompt_sum or 0) + p
            if c is not None:
                comp_sum = (comp_sum or 0) + c
        else:
            without_cnt += 1

        if rec.request_latency_seconds is not None and rec.request_latency_seconds >= 0.0:
            latencies.append(rec.request_latency_seconds)

        if rec.provider_total_duration_seconds is not None:
            prov_total_sum = round((prov_total_sum or 0.0) + rec.provider_total_duration_seconds, 6)
        if rec.provider_load_duration_seconds is not None:
            prov_load_sum = round((prov_load_sum or 0.0) + rec.provider_load_duration_seconds, 6)
        if rec.provider_prompt_eval_duration_seconds is not None:
            prov_prompt_eval_sum = round(
                (prov_prompt_eval_sum or 0.0) + rec.provider_prompt_eval_duration_seconds, 6
            )
        if rec.provider_eval_duration_seconds is not None:
            prov_eval_sum = round((prov_eval_sum or 0.0) + rec.provider_eval_duration_seconds, 6)

        if (
            c is not None
            and rec.provider_eval_duration_seconds is not None
            and rec.provider_eval_duration_seconds > 0.0
        ):
            throughput_tokens += c
            throughput_eval_secs += rec.provider_eval_duration_seconds
            throughput_inv_count += 1

    total_tokens_val: Optional[int] = None
    if prompt_sum is not None or comp_sum is not None:
        total_tokens_val = (prompt_sum or 0) + (comp_sum or 0)

    gen_tps = (
        compute_generation_throughput(throughput_tokens, throughput_eval_secs)
        if throughput_inv_count > 0
        else None
    )

    return ModelRoleMetrics(
        role=role,
        configured_model=configured_model,
        reported_models=reported_models,
        attempted_invocations=attempted,
        successful_invocations=succeeded,
        failed_invocations=failed,
        empty_responses=empty,
        truncated_responses=truncated,
        malformed_tool_call_responses=malformed,
        recovery_regenerations=regens,
        prompt_tokens=prompt_sum,
        completion_tokens=comp_sum,
        total_tokens=total_tokens_val,
        invocations_with_complete_tokens=complete_cnt,
        invocations_with_partial_tokens=partial_cnt,
        invocations_without_tokens=without_cnt,
        token_metadata_status=_completeness_label(complete_cnt, partial_cnt, without_cnt),
        latency_stats=compute_latency_stats(latencies),
        provider_total_duration_seconds=prov_total_sum,
        provider_load_duration_seconds=prov_load_sum,
        provider_prompt_eval_duration_seconds=prov_prompt_eval_sum,
        provider_eval_duration_seconds=prov_eval_sum,
        generation_tokens_per_second=gen_tps,
        throughput_measured_invocations=throughput_inv_count,
    )


def _summarize_bucket_tokens(records: Sequence[ModelInvocationRecord]) -> Dict[str, Optional[int] | str | int]:
    p_sum: Optional[int] = None
    c_sum: Optional[int] = None
    comp = 0
    part = 0
    none_cnt = 0
    for rec in records:
        p = rec.prompt_tokens_reported
        c = rec.completion_tokens_reported
        if p is not None and c is not None:
            comp += 1
            p_sum = (p_sum or 0) + p
            c_sum = (c_sum or 0) + c
        elif p is not None or c is not None:
            part += 1
            if p is not None:
                p_sum = (p_sum or 0) + p
            if c is not None:
                c_sum = (c_sum or 0) + c
        else:
            none_cnt += 1
    tot: Optional[int] = (p_sum or 0) + (c_sum or 0) if (p_sum is not None or c_sum is not None) else None
    return {
        "invocations": len(records),
        "reported_prompt_tokens": p_sum,
        "reported_completion_tokens": c_sum,
        "reported_total_tokens": tot,
        "complete_metadata": comp,
        "partial_metadata": part,
        "without_metadata": none_cnt,
        "completeness": _completeness_label(comp, part, none_cnt),
    }


def aggregate_token_metrics(
    records: Sequence[ModelInvocationRecord],
    *,
    configured_limits: Optional[Dict[str, Optional[int]]] = None,
) -> TokenAccountingMetrics:
    """Build exact TokenAccountingMetrics across roles, models, and sessions."""
    overall = _summarize_bucket_tokens(records)
    by_role_raw: Dict[str, List[ModelInvocationRecord]] = {}
    by_model_raw: Dict[str, List[ModelInvocationRecord]] = {}
    by_session_raw: Dict[str, List[ModelInvocationRecord]] = {}

    for rec in records:
        by_role_raw.setdefault(rec.role, []).append(rec)
        model_key = rec.reported_model or rec.configured_model
        by_model_raw.setdefault(model_key, []).append(rec)
        by_session_raw.setdefault(rec.session_id, []).append(rec)

    return TokenAccountingMetrics(
        reported_prompt_tokens=overall["reported_prompt_tokens"],  # type: ignore[arg-type]
        reported_completion_tokens=overall["reported_completion_tokens"],  # type: ignore[arg-type]
        reported_total_tokens=overall["reported_total_tokens"],  # type: ignore[arg-type]
        invocations_total=int(overall["invocations"]),
        invocations_complete_metadata=int(overall["complete_metadata"]),
        invocations_partial_metadata=int(overall["partial_metadata"]),
        invocations_without_metadata=int(overall["without_metadata"]),
        completeness_label=str(overall["completeness"]),
        by_role={k: _summarize_bucket_tokens(v) for k, v in sorted(by_role_raw.items())},
        by_model={k: _summarize_bucket_tokens(v) for k, v in sorted(by_model_raw.items())},
        by_session={k: _summarize_bucket_tokens(v) for k, v in by_session_raw.items()},
        configured_limits=dict(configured_limits or {}),
    )
