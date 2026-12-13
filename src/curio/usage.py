"""Token 用量统计、模型成本计算与终端报告格式化工具。"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
import os
from typing import Any

import genai_prices
from pydantic_ai.messages import ModelResponse
from pydantic_ai.usage import RequestUsage, RunUsage

LOCAL_ROUTER_MODEL_NAME = "curio-harness-router"
_ONE_MILLION = Decimal("1000000")
_ZERO = Decimal("0")


@dataclass(frozen=True)
class TokenUsage:
    """单次调用、单本书或批量任务的 Token 用量与成本汇总（单位：USD）。"""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    requests: int = 0
    cost_usd: Decimal | None = _ZERO

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def has_tokens(self) -> bool:
        return self.input_tokens > 0 or self.output_tokens > 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        if not isinstance(other, TokenUsage):
            return NotImplemented
        if self.cost_usd is None or other.cost_usd is None:
            combined_cost: Decimal | None = None
        else:
            combined_cost = self.cost_usd + other.cost_usd
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            requests=self.requests + other.requests,
            cost_usd=combined_cost,
        )

    @classmethod
    def sum(cls, items: Iterable[TokenUsage]) -> TokenUsage:
        total = cls()
        for item in items:
            total = total + item
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "requests": self.requests,
            "cost_usd": float(round(self.cost_usd, 8)) if self.cost_usd is not None else None,
        }


@dataclass(frozen=True)
class BookUsageItem:
    """单本书的 Token 用量与成本条目，用于程序结束时的汇总输出。"""

    label: str
    enrichment_usage: TokenUsage = TokenUsage()
    tagging_usage: TokenUsage = TokenUsage()

    @property
    def usage(self) -> TokenUsage:
        return self.enrichment_usage + self.tagging_usage


def _parse_non_negative_decimal(raw: str | None) -> Decimal | None:
    if not raw or not raw.strip():
        return None
    try:
        value = Decimal(raw.strip())
    except InvalidOperation:
        return None
    return value if value >= _ZERO else None


def _calc_env_override_cost(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> Decimal | None:
    """当环境变量显式配置了单价（USD / 1M tokens）时按该单价计算成本。"""
    in_price = _parse_non_negative_decimal(os.environ.get("CURIO_INPUT_PRICE_PER_MTOK"))
    out_price = _parse_non_negative_decimal(os.environ.get("CURIO_OUTPUT_PRICE_PER_MTOK"))
    if in_price is None or out_price is None:
        return None

    cache_read_price = _parse_non_negative_decimal(
        os.environ.get("CURIO_CACHE_READ_PRICE_PER_MTOK")
    )
    if cache_read_price is not None and cache_read_tokens > 0:
        non_cached = max(0, input_tokens - cache_read_tokens)
        input_cost = (
            Decimal(non_cached) * in_price + Decimal(cache_read_tokens) * cache_read_price
        ) / _ONE_MILLION
    else:
        input_cost = Decimal(input_tokens) * in_price / _ONE_MILLION

    output_cost = Decimal(output_tokens) * out_price / _ONE_MILLION
    return input_cost + output_cost


def _candidate_model_refs(model_name: str | None) -> list[str]:
    cleaned = (model_name or "").strip()
    if not cleaned:
        return []
    candidates: list[str] = []

    def _add(ref: str) -> None:
        ref = ref.strip()
        if ref and ref not in candidates:
            candidates.append(ref)

    bare = cleaned.split(":", 1)[1] if ":" in cleaned else cleaned
    _add(bare)
    if "/" in bare:
        _add(bare.rsplit("/", 1)[-1])
    _add(cleaned)
    return candidates


def _estimate_cost_with_genai_prices(
    usage: RequestUsage | RunUsage,
    *,
    model_name: str | None,
    fallback_model_name: str | None = None,
    timestamp: datetime | None = None,
    price_context: Any = None,
) -> Decimal | None:
    if usage.input_tokens == 0 and usage.output_tokens == 0:
        return _ZERO
    candidates = _candidate_model_refs(model_name)
    for extra in _candidate_model_refs(fallback_model_name):
        if extra not in candidates:
            candidates.append(extra)
    for ref in candidates:
        try:
            price = genai_prices.calc_price(
                usage,
                model_ref=ref,
                genai_request_timestamp=timestamp,
                price_context=price_context,
            )
            return price.total_price
        except (LookupError, ValueError):
            continue
    return None


def _resolve_run_cost(
    run_result: Any,
    run_usage: RunUsage,
    *,
    model_name: str | None = None,
) -> Decimal | None:
    if run_usage.input_tokens == 0 and run_usage.output_tokens == 0:
        return _ZERO

    env_cost = _calc_env_override_cost(
        input_tokens=run_usage.input_tokens,
        output_tokens=run_usage.output_tokens,
        cache_read_tokens=run_usage.cache_read_tokens,
    )
    if env_cost is not None:
        return env_cost

    # 优先逐条 ModelResponse 汇总（兼容网关回报成本、多轮重试与第三方兼容代理模型名）
    new_messages_fn = getattr(run_result, "new_messages", None)
    responses: list[ModelResponse] = []
    if callable(new_messages_fn):
        responses = [m for m in new_messages_fn() if isinstance(m, ModelResponse)]

    if responses:
        total_cost = _ZERO
        for resp in responses:
            resp_usage = resp.usage
            if resp_usage.cost is not None:
                total_cost += resp_usage.cost
                continue
            if resp_usage.input_tokens == 0 and resp_usage.output_tokens == 0:
                continue
            fallback = _estimate_cost_with_genai_prices(
                resp_usage,
                model_name=resp.model_name,
                fallback_model_name=model_name,
                timestamp=resp.timestamp,
                price_context=resp.provider_details,
            )
            if fallback is None:
                return None
            total_cost += fallback
        return total_cost

    if run_usage.cost is not None:
        return run_usage.cost

    return _estimate_cost_with_genai_prices(run_usage, model_name=model_name)


def extract_token_usage(
    run_result: Any,
    *,
    model_name: str | None = None,
) -> TokenUsage:
    """从 Pydantic AI ``AgentRunResult`` 提取 Token 用量并计算美元成本。

    内置零配置路由器（``curio-harness-router``）不调用外部大模型，固定记为 0 tokens / $0.0000。
    """
    if (model_name or "").strip() == LOCAL_ROUTER_MODEL_NAME:
        return TokenUsage()

    raw_usage = getattr(run_result, "usage", None)
    if not isinstance(raw_usage, RunUsage) and callable(raw_usage):
        raw_usage = raw_usage()
    if not isinstance(raw_usage, RunUsage):
        return TokenUsage()

    cost_usd = _resolve_run_cost(run_result, raw_usage, model_name=model_name)
    return TokenUsage(
        input_tokens=int(raw_usage.input_tokens),
        output_tokens=int(raw_usage.output_tokens),
        cache_read_tokens=int(raw_usage.cache_read_tokens),
        cache_write_tokens=int(raw_usage.cache_write_tokens),
        reasoning_tokens=int(raw_usage.output_reasoning_tokens),
        requests=int(raw_usage.requests),
        cost_usd=cost_usd,
    )


def format_cost_usd(cost_usd: Decimal | None) -> str:
    """将美元成本格式化为易读字符串（极小非零成本保留 6 位小数，未知单价显示「未知」）。"""
    if cost_usd is None:
        return "未知"
    if cost_usd == _ZERO:
        return "$0.0000"
    if abs(cost_usd) < Decimal("0.01"):
        return f"${cost_usd:.6f}"
    return f"${cost_usd:.4f}"


def format_token_usage(
    usage: TokenUsage,
    *,
    enrichment_usage: TokenUsage | None = None,
    tagging_usage: TokenUsage | None = None,
    is_total: bool = False,
) -> str:
    """格式化单条或总计 Token 用量与成本字符串。"""
    in_part = f"输入 {usage.input_tokens:,}"
    if usage.cache_read_tokens > 0:
        in_part += f"(缓存 {usage.cache_read_tokens:,})"

    out_part = f"输出 {usage.output_tokens:,}"
    if usage.reasoning_tokens > 0:
        out_part += f"(推理 {usage.reasoning_tokens:,})"

    cost_label = "总成本" if is_total else "成本"
    cost_text = format_cost_usd(usage.cost_usd)
    if is_total and usage.cost_usd is None:
        cost_text += "（未匹配到模型单价，可通过 CURIO_INPUT_PRICE_PER_MTOK / CURIO_OUTPUT_PRICE_PER_MTOK 配置）"

    breakdown = ""
    if (
        enrichment_usage is not None
        and tagging_usage is not None
        and enrichment_usage.total_tokens > 0
        and tagging_usage.total_tokens > 0
    ):
        breakdown = f" (检索 {enrichment_usage.total_tokens:,} + 打标 {tagging_usage.total_tokens:,})"

    return (
        f"{in_part} / {out_part} / 合计 {usage.total_tokens:,} tokens | "
        f"{cost_label}: {cost_text}{breakdown}"
    )


def format_usage_report(items: Sequence[BookUsageItem]) -> list[str]:
    """生成程序运行结束时的「每本书 + 总计」Token 用量与成本报告行列表。"""
    lines = ["Token 用量与成本统计："]
    for item in items:
        lines.append(
            f"  - {item.label}: "
            + format_token_usage(
                item.usage,
                enrichment_usage=item.enrichment_usage,
                tagging_usage=item.tagging_usage,
                is_total=False,
            )
        )
    total = TokenUsage.sum(item.usage for item in items)
    total_enrichment = TokenUsage.sum(item.enrichment_usage for item in items)
    total_tagging = TokenUsage.sum(item.tagging_usage for item in items)
    lines.append(
        f"  总计（{len(items)} 本书）: "
        + format_token_usage(
            total,
            enrichment_usage=total_enrichment,
            tagging_usage=total_tagging,
            is_total=True,
        )
    )
    return lines
