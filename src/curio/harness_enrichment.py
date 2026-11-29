"""基于 Pydantic AI + pydantic-ai-harness 的线上图书简介提取与校验 Agent Harness。

利用 ``pydantic-ai`` 的类型化 Agent 循环与 ``pydantic-ai-harness`` 的模块化能力组合：
- ``CombinedCapability`` / ``Capability``：封装豆瓣 ISBN、百度百科开放接口、Apple Books、
  Google Books、Open Library（Edition → Work）、Internet Archive 与 Wikipedia（含 MediaWiki 搜索）
  等多源书目检索工具，并支持为外部大模型挂载原生 ``WebSearch`` / ``WebFetch``；
- ``OutputGuardrail``：强制校验所有返回简介均来自真实的线上图书数据库工具调用（禁止凭空编造），
  并在模糊检索时二次校验书名重合度与最小有效长度，保护 K-12 内容分级护栏；
- ``ToolBudgets``：限制单本书的最大工具调用预算并拒绝完全重复的参数调用；
- ``DetectLoops``：自动检测并打断重复工具调用或重复文本循环；
- ``ReportToolErrors``：将工具异常转为结构化失败反馈，允许 Agent 平滑降级到下一个数据源；
- ``RetryOnModelErrors``：自动对瞬态模型限流/网络错误执行重试；
- 自动加载项目根目录 ``.env``（兼容 ``OPENAI_API_BASE`` → ``OPENAI_BASE_URL`` 映射），
  并输出完整的 ``HarnessLookupTrace`` 审计轨迹（含每次 HTTP 探测状态码、错误详情与耗时）。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CombinedCapability,
    RetryOnModelErrors,
    WebFetch,
    WebSearch,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai_harness import (
    DetectLoops,
    GuardrailResult,
    OutputGuardrail,
    ReportToolErrors,
    ToolBudgets,
)

from curio.enrichment import (
    DEFAULT_CACHE_DB_PATH,
    DEFAULT_NEGATIVE_CACHE_TTL_SECONDS,
    DEFAULT_USER_AGENT,
    MIN_DESCRIPTION_LENGTH,
    AppleBooksProvider,
    BaiduBaikeProvider,
    BookLookupQuery,
    BookMetadataFetcher,
    DoubanIsbnProvider,
    EnrichedMetadata,
    GoogleBooksProvider,
    HttpGetJson,
    HttpProbeRecord,
    InternetArchiveProvider,
    MetadataProvider,
    OpenLibraryProvider,
    WikipediaProvider,
    sanitize_description,
    titles_match,
)
from curio.models import Book
from curio.taxonomy import derive_length_bucket

DEFAULT_HARNESS_INSTRUCTIONS = """\
你是 Curio（奇阅）IB K-12 图书馆的线上书目简介提取助手。
你必须严格遵循以下规则：
1. 强制通过线上图书数据库工具获取真实书籍简介，严禁凭记忆编造或臆测简介。
2. 检索顺序遵循「ISBN 精确查询优先 → 书名+作者模糊兜底」：
   - 中文书（ISBN 以 9787 开头或书名/作者含中文）：ISBN 阶段优先调用已注册中文书目源与豆瓣 ISBN 工具，再尝试 Google Books / Apple Books / Open Library / Internet Archive；模糊兜底优先调用百度百科图书词条、Google Books、Apple Books 与 Wikipedia。
   - 英文/外文书：ISBN 阶段依次调用 Google Books、Apple Books、Internet Archive、Open Library 与豆瓣 ISBN；模糊兜底依次调用 Apple Books、Google Books、Open Library 与 Wikipedia（含消歧搜索）。
3. 模糊检索返回结果时必须核对书名匹配，宁可返回 found=false，也绝不张冠李戴。
4. 返回结构化结果时，提供净化后的纯文本简介、命中的数据源名称、匹配书名以及可获取的页数与出版年份。
"""

_ONLINE_DB_TOOL_NAMES = frozenset(
    {
        "query_chinese_book_sources",
        "query_douban_by_isbn",
        "query_baidu_baike",
        "query_apple_books",
        "query_internet_archive_by_isbn",
        "query_google_books_by_isbn",
        "query_open_library_by_isbn",
        "search_google_books",
        "search_open_library",
        "query_wikipedia_summary",
        "query_extra_book_sources",
        "web_search",
        "web_fetch",
    }
)

_MODEL_ENV_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("OPENAI_API_KEY", "openai:gpt-6.1-terra"),
    ("ANTHROPIC_API_KEY", "anthropic:claude-sonnet-4-6"),
    ("GEMINI_API_KEY", "google-gla:gemini-2.5-flash"),
    ("GOOGLE_API_KEY", "google-gla:gemini-2.5-flash"),
)

VALID_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)

_OFFICIAL_OPENAI_HOSTS: frozenset[str] = frozenset({"api.openai.com"})


def load_curio_env(dotenv_path: str | Path | None = None) -> bool:
    """加载 ``.env`` 环境变量文件，并自动兼容 ``OPENAI_API_BASE`` 与 ``GOOGLEBOOK_API_KEY``。

    不覆盖进程中已显式设置的环境变量。返回是否加载了 ``.env`` 文件。
    """
    loaded = bool(load_dotenv(dotenv_path=dotenv_path, override=False))
    api_base = os.environ.get("OPENAI_API_BASE", "").strip()
    if api_base and not os.environ.get("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = api_base
    google_key = os.environ.get("GOOGLEBOOK_API_KEY", "").strip()
    if google_key and not os.environ.get("GOOGLE_BOOKS_API_KEY"):
        os.environ["GOOGLE_BOOKS_API_KEY"] = google_key
    return loaded


class HarnessBookMetadata(BaseModel):
    """Pydantic AI Agent 返回的强类型线上图书元数据结果。"""

    found: bool = Field(default=False, description="是否成功从线上图书数据库提取到有效简介")
    description: str = Field(default="", description="净化后的纯文本书籍简介")
    source: str = Field(
        default="none",
        description="命中的线上数据源名称（如 douban_isbn / baidu_baike / apple_books / google_books / internet_archive / open_library / wikipedia）",
    )
    matched_title: str | None = Field(default=None, description="线上数据库匹配到的书名")
    page_count: int | None = Field(default=None, description="页数（若线上有记录）")
    published_year: int | None = Field(default=None, description="出版年份（若线上有记录）")
    categories: list[str] = Field(default_factory=list, description="线上分类/主题词")
    source_url: str | None = Field(default=None, description="参考来源链接（可选）")

    def to_enriched_metadata(self) -> EnrichedMetadata | None:
        if not self.found:
            return None
        cleaned = sanitize_description(self.description)
        if len(cleaned) < MIN_DESCRIPTION_LENGTH:
            return None
        source = (self.source or "").strip() or "online_harness"
        if source.lower() == "none":
            return None
        return EnrichedMetadata(
            description=cleaned,
            source=source,
            page_count=self.page_count if (self.page_count and self.page_count > 0) else None,
            published_year=self.published_year,
            matched_title=self.matched_title,
            categories=tuple(c.strip() for c in self.categories if c.strip()),
        )


@dataclass(frozen=True)
class HarnessLookupTrace:
    """单次 Harness 检索的完整审计追踪结果（含输出、调用的线上工具、HTTP 探针与耗时）。"""

    query: BookLookupQuery
    output: HarnessBookMetadata
    metadata: EnrichedMetadata | None
    tools_called: tuple[str, ...]
    model_name: str
    reasoning_effort: str | None = None
    from_cache: bool = False
    probes: tuple[HttpProbeRecord, ...] = ()
    elapsed_ms: float = 0.0

    def failure_summary(self) -> str:
        """提炼简短可读的失败诊断摘要，供 CLI 与审计日志展示。"""
        if self.metadata is not None:
            return ""
        if not self.probes:
            return "no_online_probes"
        seen: dict[str, str] = {}
        for p in self.probes:
            if p.provider not in seen or seen[p.provider] == "ok":
                seen[p.provider] = p.status
        parts = [f"{prov}={st}" for prov, st in seen.items()]
        return ", ".join(parts[:4])

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "query": {
                "raw_title": self.query.raw_title,
                "raw_author": self.query.raw_author,
                "raw_isbn": self.query.raw_isbn,
                "clean_isbn": self.query.isbn,
                "main_title": self.query.main_title,
                "clean_author": self.query.author,
                "alt_authors": list(self.query.alt_authors),
                "is_chinese": self.query.is_chinese,
            },
            "model_name": self.model_name,
            "reasoning_effort": self.reasoning_effort,
            "from_cache": self.from_cache,
            "found": self.metadata is not None,
            "source": self.metadata.source if self.metadata else None,
            "matched_title": self.metadata.matched_title if self.metadata else None,
            "description_length": len(self.metadata.description) if self.metadata else 0,
            "tools_called": list(self.tools_called),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "failure_summary": self.failure_summary() or None,
            "probes": [p.to_dict() for p in self.probes],
        }


@dataclass
class BookHarnessDeps:
    """注入到 Pydantic AI Agent 运行上下文的依赖对象。"""

    query: BookLookupQuery
    http_get: HttpGetJson
    douban_provider: DoubanIsbnProvider
    baidu_baike_provider: BaiduBaikeProvider
    apple_books_provider: AppleBooksProvider
    internet_archive_provider: InternetArchiveProvider
    google_provider: GoogleBooksProvider
    open_library_provider: OpenLibraryProvider
    wikipedia_provider: WikipediaProvider | None
    chinese_providers: tuple[MetadataProvider, ...] = ()
    extra_providers: tuple[MetadataProvider, ...] = ()
    online_tools_called: list[str] = field(default_factory=list)
    isbn_hit_found: bool = False


def _metadata_to_tool_payload(meta: EnrichedMetadata | None) -> dict[str, Any]:
    if meta is None:
        return {"found": False}
    return {
        "found": True,
        "description": meta.description,
        "source": meta.source,
        "matched_title": meta.matched_title,
        "page_count": meta.page_count,
        "published_year": meta.published_year,
        "categories": list(meta.categories),
    }


def _record_tool_call(ctx: RunContext[BookHarnessDeps], tool_name: str, *, is_isbn_hit: bool = False) -> None:
    ctx.deps.online_tools_called.append(tool_name)
    if is_isbn_hit:
        ctx.deps.isbn_hit_found = True


def _has_online_tool_evidence(ctx: RunContext[BookHarnessDeps]) -> bool:
    if ctx.deps.online_tools_called:
        return True
    for message in ctx.messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_name in _ONLINE_DB_TOOL_NAMES:
                    return True
    return False


def _validate_book_metadata_output(
    ctx: RunContext[BookHarnessDeps],
    output: object,
) -> GuardrailResult:
    """pydantic-ai-harness OutputGuardrail：强制校验线上来源、简介质量与书名防误配。"""
    if not isinstance(output, HarnessBookMetadata):
        return GuardrailResult.allow()

    if not output.found:
        if not _has_online_tool_evidence(ctx) and (ctx.deps.query.isbn or ctx.deps.query.main_title):
            return GuardrailResult.retry(
                "尚未调用任何线上图书数据库检索工具；请先按 ISBN 或书名/作者调用线上检索工具确认后再返回结果。"
            )
        return GuardrailResult.allow()

    if not _has_online_tool_evidence(ctx):
        return GuardrailResult.retry(
            "检测到未调用任何线上图书数据库工具即返回了简介。禁止凭记忆编造，请先调用线上检索工具获取真实简介。"
        )

    cleaned_desc = sanitize_description(output.description)
    if len(cleaned_desc) < MIN_DESCRIPTION_LENGTH:
        return GuardrailResult.retry(
            f"提取到的书籍简介过短（仅 {len(cleaned_desc)} 字符，要求至少 {MIN_DESCRIPTION_LENGTH} 字符）；"
            "请尝试其他线上数据源，若均无有效简介请返回 found=false。"
        )

    source = (output.source or "").strip()
    if not source or source.lower() == "none":
        return GuardrailResult.retry("请填写命中的线上数据源名称（source），不可为空或 none。")

    if (
        not ctx.deps.isbn_hit_found
        and ctx.deps.query.main_title
        and output.matched_title
        and not titles_match(ctx.deps.query.main_title, output.matched_title)
    ):
        return GuardrailResult.retry(
            f"返回书名《{output.matched_title}》与目标主书名《{ctx.deps.query.main_title}》不匹配；"
            "为保障 K-12 安全分级护栏准确性，请重新核对或返回 found=false。"
        )

    if cleaned_desc != output.description:
        return GuardrailResult.replace(output.model_copy(update={"description": cleaned_desc}))
    return GuardrailResult.allow()


# ==================== 线上图书数据库 Tools（供 Harness Agent 调用） ====================


def query_chinese_book_sources(ctx: RunContext[BookHarnessDeps], isbn: str) -> dict[str, Any]:
    """查询已注册的中文书目数据源（如国图/CALIS SRU 或国内商业 ISBN 接口）。"""
    _record_tool_call(ctx, "query_chinese_book_sources")
    sub_query = BookLookupQuery.from_raw(
        title=ctx.deps.query.raw_title,
        author=ctx.deps.query.raw_author,
        isbn=isbn or ctx.deps.query.isbn,
    )
    for provider in ctx.deps.chinese_providers:
        meta = provider.lookup(sub_query, stage="isbn", http_get=ctx.deps.http_get)
        if meta is not None:
            ctx.deps.isbn_hit_found = True
            return _metadata_to_tool_payload(meta)
    return {"found": False}


def query_douban_by_isbn(ctx: RunContext[BookHarnessDeps], isbn: str) -> dict[str, Any]:
    """按精确 ISBN 访问豆瓣公开图书页提取内容简介、页数与出版年份。"""
    _record_tool_call(ctx, "query_douban_by_isbn")
    sub_query = BookLookupQuery.from_raw(
        title=ctx.deps.query.raw_title,
        author=ctx.deps.query.raw_author,
        isbn=isbn or ctx.deps.query.isbn,
    )
    meta = ctx.deps.douban_provider.lookup(sub_query, stage="isbn", http_get=ctx.deps.http_get)
    if meta is not None:
        ctx.deps.isbn_hit_found = True
    return _metadata_to_tool_payload(meta)


def query_baidu_baike(
    ctx: RunContext[BookHarnessDeps],
    title: str,
    author: str = "",
) -> dict[str, Any]:
    """通过百度百科开放 API 查询中文图书词条摘要（内置图书属性与书名核验）。"""
    _record_tool_call(ctx, "query_baidu_baike")
    sub_query = BookLookupQuery.from_raw(
        title=title or ctx.deps.query.raw_title,
        author=author or ctx.deps.query.raw_author,
        isbn=ctx.deps.query.isbn,
    )
    meta = ctx.deps.baidu_baike_provider.lookup(
        sub_query, stage="title_author", http_get=ctx.deps.http_get
    )
    return _metadata_to_tool_payload(meta)


def query_apple_books(
    ctx: RunContext[BookHarnessDeps],
    isbn: str = "",
    title: str = "",
    author: str = "",
) -> dict[str, Any]:
    """通过 Apple Books / iTunes Search API 按 ISBN 或书名+作者检索出版商官方简介。"""
    _record_tool_call(ctx, "query_apple_books")
    if isbn:
        sub_query = BookLookupQuery.from_raw(
            title=title or ctx.deps.query.raw_title,
            author=author or ctx.deps.query.raw_author,
            isbn=isbn,
        )
        meta = ctx.deps.apple_books_provider.lookup(
            sub_query, stage="isbn", http_get=ctx.deps.http_get
        )
        if meta is not None:
            ctx.deps.isbn_hit_found = True
            return _metadata_to_tool_payload(meta)
        return {"found": False}

    sub_query = BookLookupQuery.from_raw(
        title=title or ctx.deps.query.raw_title,
        author=author or ctx.deps.query.raw_author,
        isbn=None,
    )
    meta = ctx.deps.apple_books_provider.lookup(
        sub_query, stage="title_author", http_get=ctx.deps.http_get
    )
    return _metadata_to_tool_payload(meta)


def query_internet_archive_by_isbn(ctx: RunContext[BookHarnessDeps], isbn: str) -> dict[str, Any]:
    """按精确 ISBN 查询 Internet Archive 书目库提取书籍简介与分类主题。"""
    _record_tool_call(ctx, "query_internet_archive_by_isbn")
    sub_query = BookLookupQuery.from_raw(
        title=ctx.deps.query.raw_title,
        author=ctx.deps.query.raw_author,
        isbn=isbn or ctx.deps.query.isbn,
    )
    meta = ctx.deps.internet_archive_provider.lookup(
        sub_query, stage="isbn", http_get=ctx.deps.http_get
    )
    if meta is not None:
        ctx.deps.isbn_hit_found = True
    return _metadata_to_tool_payload(meta)


def query_google_books_by_isbn(ctx: RunContext[BookHarnessDeps], isbn: str) -> dict[str, Any]:
    """按归一化后的 ISBN 精确查询 Google Books API v1 获取书籍简介、页数与出版年。"""
    _record_tool_call(ctx, "query_google_books_by_isbn")
    sub_query = BookLookupQuery.from_raw(
        title=ctx.deps.query.raw_title,
        author=ctx.deps.query.raw_author,
        isbn=isbn or ctx.deps.query.isbn,
    )
    meta = ctx.deps.google_provider.lookup(sub_query, stage="isbn", http_get=ctx.deps.http_get)
    if meta is not None:
        ctx.deps.isbn_hit_found = True
    return _metadata_to_tool_payload(meta)


def query_open_library_by_isbn(ctx: RunContext[BookHarnessDeps], isbn: str) -> dict[str, Any]:
    """按 ISBN 查询 Open Library（自动处理 Edition → Work 二次跳转）获取书籍简介。"""
    _record_tool_call(ctx, "query_open_library_by_isbn")
    sub_query = BookLookupQuery.from_raw(
        title=ctx.deps.query.raw_title,
        author=ctx.deps.query.raw_author,
        isbn=isbn or ctx.deps.query.isbn,
    )
    meta = ctx.deps.open_library_provider.lookup(sub_query, stage="isbn", http_get=ctx.deps.http_get)
    if meta is not None:
        ctx.deps.isbn_hit_found = True
    return _metadata_to_tool_payload(meta)


def search_google_books(
    ctx: RunContext[BookHarnessDeps],
    title: str,
    author: str = "",
) -> dict[str, Any]:
    """按清洗后的书名与作者在 Google Books API 模糊检索（内置书名重合校验）。"""
    _record_tool_call(ctx, "search_google_books")
    sub_query = BookLookupQuery.from_raw(
        title=title or ctx.deps.query.raw_title,
        author=author or ctx.deps.query.raw_author,
        isbn=None,
    )
    meta = ctx.deps.google_provider.lookup(sub_query, stage="title_author", http_get=ctx.deps.http_get)
    return _metadata_to_tool_payload(meta)


def search_open_library(
    ctx: RunContext[BookHarnessDeps],
    title: str,
    author: str = "",
) -> dict[str, Any]:
    """按书名与作者在 Open Library 检索并跳转至 Work 节点提取书籍简介。"""
    _record_tool_call(ctx, "search_open_library")
    sub_query = BookLookupQuery.from_raw(
        title=title or ctx.deps.query.raw_title,
        author=author or ctx.deps.query.raw_author,
        isbn=None,
    )
    meta = ctx.deps.open_library_provider.lookup(sub_query, stage="title_author", http_get=ctx.deps.http_get)
    return _metadata_to_tool_payload(meta)


def query_wikipedia_summary(
    ctx: RunContext[BookHarnessDeps],
    title: str,
    author: str = "",
) -> dict[str, Any]:
    """通过 Wikipedia REST + MediaWiki 搜索 API 兜底获取经典图书梗概。"""
    _record_tool_call(ctx, "query_wikipedia_summary")
    if ctx.deps.wikipedia_provider is None:
        return {"found": False}
    sub_query = BookLookupQuery.from_raw(
        title=title or ctx.deps.query.raw_title,
        author=author or ctx.deps.query.raw_author,
        isbn=None,
    )
    meta = ctx.deps.wikipedia_provider.lookup(sub_query, stage="title_author", http_get=ctx.deps.http_get)
    return _metadata_to_tool_payload(meta)


def query_extra_book_sources(
    ctx: RunContext[BookHarnessDeps],
    stage: str = "isbn",
) -> dict[str, Any]:
    """查询用户额外注入的自定义书目数据源。"""
    _record_tool_call(ctx, "query_extra_book_sources")
    for provider in ctx.deps.extra_providers:
        meta = provider.lookup(ctx.deps.query, stage=stage, http_get=ctx.deps.http_get)
        if meta is not None:
            if stage == "isbn":
                ctx.deps.isbn_hit_found = True
            return _metadata_to_tool_payload(meta)
    return {"found": False}


# ==================== 可复用 Harness Capability 组合 ====================


@dataclass(init=False)
class BookDatabaseCapability(CombinedCapability[BookHarnessDeps]):
    """面向 Curio 的完整 ``pydantic-ai-harness`` 线上书目检索能力包。"""

    def __init__(
        self,
        *,
        instructions: str = DEFAULT_HARNESS_INSTRUCTIONS,
        enable_web_research: bool = False,
        enable_web_fetch: bool = False,
        max_tool_calls: int = 14,
        enable_retry: bool = True,
    ) -> None:
        tools: list[Any] = [
            query_chinese_book_sources,
            query_douban_by_isbn,
            query_baidu_baike,
            query_apple_books,
            query_internet_archive_by_isbn,
            query_google_books_by_isbn,
            query_open_library_by_isbn,
            search_google_books,
            search_open_library,
            query_wikipedia_summary,
            query_extra_book_sources,
        ]
        capabilities: list[AbstractCapability[BookHarnessDeps]] = [
            Capability[BookHarnessDeps](
                id="curio_book_database",
                instructions=instructions,
                tools=tools,
            ),
            ToolBudgets[BookHarnessDeps](
                total=max(4, max_tool_calls),
                refuse_repeats=frozenset(
                    {
                        "query_chinese_book_sources",
                        "query_douban_by_isbn",
                        "query_baidu_baike",
                        "query_apple_books",
                        "query_internet_archive_by_isbn",
                        "query_google_books_by_isbn",
                        "query_open_library_by_isbn",
                        "search_google_books",
                        "search_open_library",
                        "query_wikipedia_summary",
                    }
                ),
            ),
            DetectLoops[BookHarnessDeps](
                window=8,
                repeated_call_threshold=3,
                repeated_result_threshold=3,
            ),
            ReportToolErrors[BookHarnessDeps](),
            OutputGuardrail[BookHarnessDeps](
                _validate_book_metadata_output,
                id="curio_book_metadata_guardrail",
            ),
        ]
        if enable_web_research:
            capabilities.append(WebSearch[BookHarnessDeps](native=True))
            if enable_web_fetch:
                capabilities.append(WebFetch[BookHarnessDeps](native=True))
        if enable_retry:
            capabilities.append(RetryOnModelErrors[BookHarnessDeps](max_attempts=3))
        super().__init__(capabilities)


# ==================== 内置零配置确定性 Harness Router（FunctionModel） ====================


def _parse_prompt_plan(messages: Sequence[ModelMessage]) -> dict[str, Any]:
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    marker = "CURIO_QUERY_JSON:"
                    idx = part.content.find(marker)
                    if idx != -1:
                        raw_json = part.content[idx + len(marker) :].strip()
                        try:
                            data = json.loads(raw_json)
                            if isinstance(data, dict):
                                return data
                        except json.JSONDecodeError:
                            pass
    return {}


def _build_router_steps(plan: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    isbn = plan.get("isbn") or ""
    main_title = plan.get("main_title") or ""
    raw_title = plan.get("raw_title") or main_title
    raw_author = plan.get("raw_author") or plan.get("author") or ""
    is_chinese = bool(plan.get("is_chinese", False))
    has_chinese_providers = bool(plan.get("has_chinese_providers", False))
    has_extra_providers = bool(plan.get("has_extra_providers", False))
    enable_wikipedia = bool(plan.get("enable_wikipedia", True))

    steps: list[tuple[str, dict[str, Any]]] = []
    if isbn:
        if is_chinese:
            if has_chinese_providers:
                steps.append(("query_chinese_book_sources", {"isbn": isbn}))
            steps.append(("query_douban_by_isbn", {"isbn": isbn}))
            steps.append(("query_google_books_by_isbn", {"isbn": isbn}))
            steps.append(("query_apple_books", {"isbn": isbn}))
            steps.append(("query_open_library_by_isbn", {"isbn": isbn}))
            steps.append(("query_internet_archive_by_isbn", {"isbn": isbn}))
        else:
            steps.append(("query_google_books_by_isbn", {"isbn": isbn}))
            steps.append(("query_apple_books", {"isbn": isbn}))
            steps.append(("query_internet_archive_by_isbn", {"isbn": isbn}))
            steps.append(("query_open_library_by_isbn", {"isbn": isbn}))
            steps.append(("query_douban_by_isbn", {"isbn": isbn}))
        if has_extra_providers:
            steps.append(("query_extra_book_sources", {"stage": "isbn"}))

    if main_title:
        if is_chinese:
            steps.append(("query_baidu_baike", {"title": raw_title, "author": raw_author}))
            steps.append(("search_google_books", {"title": raw_title, "author": raw_author}))
            steps.append(("query_apple_books", {"title": raw_title, "author": raw_author}))
        else:
            steps.append(("query_apple_books", {"title": raw_title, "author": raw_author}))
            steps.append(("search_google_books", {"title": raw_title, "author": raw_author}))
        steps.append(("search_open_library", {"title": raw_title, "author": raw_author}))
        if enable_wikipedia:
            steps.append(("query_wikipedia_summary", {"title": raw_title, "author": raw_author}))
        if has_extra_providers:
            steps.append(("query_extra_book_sources", {"stage": "title_author"}))
    return steps


def _extract_tool_history(
    messages: Sequence[ModelMessage],
) -> tuple[int, dict[str, Any] | None]:
    completed_calls = 0
    matched_payload: dict[str, Any] | None = None
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    completed_calls += 1
                    content = part.content
                    if isinstance(content, str):
                        try:
                            content = json.loads(content)
                        except json.JSONDecodeError:
                            content = None
                    if isinstance(content, dict) and content.get("found") is True:
                        matched_payload = content
    return completed_calls, matched_payload


def build_book_router_model() -> FunctionModel:
    """构建零配置确定性 Pydantic AI ``FunctionModel``，在无外部 LLM 模型时驱动完整 Harness 工具链。"""

    def _route(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        output_tool_name = info.output_tools[0].name if info.output_tools else "final_result"
        plan = _parse_prompt_plan(messages)
        steps = _build_router_steps(plan)
        completed_calls, matched = _extract_tool_history(messages)

        if matched is not None:
            payload = {
                "found": True,
                "description": str(matched.get("description") or ""),
                "source": str(matched.get("source") or "online_harness"),
                "matched_title": matched.get("matched_title"),
                "page_count": matched.get("page_count"),
                "published_year": matched.get("published_year"),
                "categories": list(matched.get("categories") or []),
            }
            return ModelResponse(parts=[ToolCallPart(tool_name=output_tool_name, args=payload)])

        if completed_calls < len(steps):
            tool_name, tool_args = steps[completed_calls]
            return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=tool_args)])

        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=output_tool_name,
                    args={"found": False, "description": "", "source": "none"},
                )
            ]
        )

    return FunctionModel(_route, model_name="curio-harness-router")


def _is_custom_openai_base_url() -> bool:
    """判断当前 OpenAI Base URL 是否指向非官方第三方兼容网关。"""
    raw = (
        os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE") or ""
    ).strip()
    if not raw:
        return False
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").lower()
    return bool(host) and host not in _OFFICIAL_OPENAI_HOSTS


def _split_model_and_effort(spec: str) -> tuple[str, str | None]:
    """拆分模型字符串中可选的推理强度后缀（如 ``gpt-6.1-terra high`` 或 ``openai:gpt-6.1-terra:high``）。"""
    cleaned = spec.strip()
    if not cleaned:
        return "", None

    parts = cleaned.split()
    if len(parts) >= 2 and parts[-1].lower() in VALID_REASONING_EFFORTS:
        return " ".join(parts[:-1]).strip(), parts[-1].lower()

    if ":" in cleaned:
        prefix, tail = cleaned.rsplit(":", 1)
        if tail.strip().lower() in VALID_REASONING_EFFORTS and prefix.strip():
            return prefix.strip(), tail.strip().lower()

    return cleaned, None


def _normalize_reasoning_effort(effort: str | None) -> str | None:
    if effort is None:
        return None
    normalized = effort.strip().lower()
    if not normalized:
        return None
    if normalized not in VALID_REASONING_EFFORTS:
        valid = ", ".join(sorted(VALID_REASONING_EFFORTS))
        raise ValueError(f"不支持的 reasoning_effort: {effort!r}（可选: {valid}）")
    return normalized


def resolve_reasoning_effort(
    model: str | Model | None = None,
    reasoning_effort: str | None = None,
) -> str | None:
    """解析推理强度设置，优先级：显式参数 > 模型字符串内联后缀 > 环境变量。"""
    explicit = _normalize_reasoning_effort(reasoning_effort)
    if explicit is not None:
        return explicit

    if isinstance(model, str):
        _, inline_effort = _split_model_and_effort(model)
        if inline_effort is not None:
            return inline_effort

    env_model = (
        os.environ.get("CURIO_AGENT_MODEL") or os.environ.get("OPENAI_MODEL") or ""
    ).strip()
    if env_model:
        _, env_inline_effort = _split_model_and_effort(env_model)
        if env_inline_effort is not None:
            return env_inline_effort

    env_effort = (
        os.environ.get("CURIO_REASONING_EFFORT")
        or os.environ.get("OPENAI_REASONING_EFFORT")
        or ""
    ).strip()
    return _normalize_reasoning_effort(env_effort)


def build_model_settings(
    model_label: str,
    *,
    is_external_llm: bool,
    reasoning_effort: str | None = None,
) -> dict[str, Any] | None:
    """将统一推理强度配置转换为 Pydantic AI 对应的 ``ModelSettings`` 字典。"""
    if not is_external_llm:
        return None
    effort = _normalize_reasoning_effort(reasoning_effort)
    if effort is None:
        return None
    lower_label = model_label.lower()
    if lower_label.startswith(("openai:", "openai-chat:", "openai-responses:")):
        return {"openai_reasoning_effort": effort}
    if effort == "none":
        return {"thinking": False}
    return {"thinking": effort}


def resolve_harness_model(model: str | Model | None = None) -> tuple[str | Model, str, bool]:
    """解析要使用的 Pydantic AI 模型，返回 ``(model_obj, model_label, is_external_llm)``。

    - 自动兼容 ``.env`` 中的 ``OPENAI_API_BASE`` → ``OPENAI_BASE_URL``；
    - 显式传入 ``Model`` 实例或模型名（如 ``openai:gpt-6.1-terra`` / ``gpt-6.1-terra high``）时直接使用该模型；
    - 传入 ``"router"`` 时强制使用零配置内置 ``FunctionModel`` 路由器；
    - 传入 ``None`` 或 ``"auto"`` 时：优先读取 ``CURIO_AGENT_MODEL`` / ``OPENAI_MODEL``；
      若未显式指定模型名，当存在官方网关 API Key（含 ``https://api.openai.com/v1``）时自动选用默认模型
      （OpenAI 默认 ``openai:gpt-6.1-terra``）；若配置了第三方兼容网关但未指定模型名，
      则安全回退到 ``curio-harness-router``（避免向兼容网关猜错模型名）。
    """
    if isinstance(model, Model):
        label = getattr(model, "model_name", None) or type(model).__name__
        return model, str(label), not isinstance(model, FunctionModel)

    api_base = os.environ.get("OPENAI_API_BASE", "").strip()
    if api_base and not os.environ.get("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = api_base

    explicit_env_raw = (
        os.environ.get("CURIO_AGENT_MODEL") or os.environ.get("OPENAI_MODEL") or ""
    ).strip()
    explicit_env_model, _ = _split_model_and_effort(explicit_env_raw)
    if explicit_env_model and ":" not in explicit_env_model and os.environ.get("OPENAI_API_KEY"):
        explicit_env_model = f"openai:{explicit_env_model}"

    raw_requested = (model or "").strip()
    requested_base, _ = _split_model_and_effort(raw_requested)
    if requested_base and requested_base.lower() not in ("auto", "router"):
        if ":" not in requested_base and os.environ.get("OPENAI_API_KEY"):
            requested_base = f"openai:{requested_base}"
        return requested_base, requested_base, True

    requested = (requested_base or explicit_env_model or "auto").strip()
    if requested.lower() == "router":
        router = build_book_router_model()
        return router, "curio-harness-router", False

    if requested.lower() == "auto":
        has_custom_openai_base = _is_custom_openai_base_url()
        for env_key, model_id in _MODEL_ENV_CANDIDATES:
            if env_key == "OPENAI_API_KEY" and has_custom_openai_base:
                continue
            if os.environ.get(env_key):
                return model_id, model_id, True
        router = build_book_router_model()
        return router, "curio-harness-router", False

    return requested, requested, True


def create_book_enrichment_agent(
    *,
    model: str | Model | None = None,
    reasoning_effort: str | None = None,
    enable_web_research: bool | None = None,
    max_tool_calls: int = 14,
) -> tuple[Agent[BookHarnessDeps, HarnessBookMetadata], str]:
    """创建组装好 ``BookDatabaseCapability``（含全部 pydantic-ai-harness 能力）的 Pydantic AI Agent。"""
    resolved_model, model_label, is_external_llm = resolve_harness_model(model)
    resolved_effort = (
        resolve_reasoning_effort(model, reasoning_effort) if is_external_llm else None
    )
    model_settings = build_model_settings(
        model_label,
        is_external_llm=is_external_llm,
        reasoning_effort=resolved_effort,
    )
    if enable_web_research is None:
        web_research = is_external_llm and not _is_custom_openai_base_url()
    else:
        web_research = enable_web_research
    supports_native_web_fetch = not model_label.lower().startswith(
        ("openai:", "openai-chat:", "openai-responses:")
    )

    agent: Agent[BookHarnessDeps, HarnessBookMetadata] = Agent(
        resolved_model,
        deps_type=BookHarnessDeps,
        output_type=HarnessBookMetadata,
        model_settings=model_settings,
        retries=3,
        capabilities=[
            BookDatabaseCapability(
                enable_web_research=web_research,
                enable_web_fetch=web_research and supports_native_web_fetch,
                max_tool_calls=max_tool_calls,
                enable_retry=is_external_llm,
            )
        ],
    )
    return agent, model_label


# ==================== 对外统一封装：BookMetadataHarness ====================


class BookMetadataHarness:
    """基于 ``pydantic-ai`` + ``pydantic-ai-harness`` 的线上书籍简介提取与审计追踪客户端。"""

    def __init__(
        self,
        *,
        model: str | Model | None = None,
        reasoning_effort: str | None = None,
        cache_db: str | Path | None = DEFAULT_CACHE_DB_PATH,
        google_api_key: str | None = None,
        min_interval_sec: float = 0.25,
        timeout: float = 8.0,
        negative_ttl_seconds: int = DEFAULT_NEGATIVE_CACHE_TTL_SECONDS,
        user_agent: str = DEFAULT_USER_AGENT,
        enable_wikipedia: bool = True,
        enable_web_research: bool | None = None,
        max_tool_calls: int = 14,
        chinese_providers: Sequence[MetadataProvider] = (),
        extra_providers: Sequence[MetadataProvider] = (),
        http_get: HttpGetJson | None = None,
        sleep_func: Callable[[float], None] = time.sleep,
    ) -> None:
        self._transport = BookMetadataFetcher(
            cache_db=cache_db,
            google_api_key=google_api_key,
            min_interval_sec=min_interval_sec,
            timeout=timeout,
            negative_ttl_seconds=negative_ttl_seconds,
            user_agent=user_agent,
            enable_wikipedia=enable_wikipedia,
            chinese_providers=chinese_providers,
            extra_providers=extra_providers,
            http_get=http_get,
            sleep_func=sleep_func,
        )
        self._douban = DoubanIsbnProvider()
        self._baidu_baike = BaiduBaikeProvider()
        self._apple_books = AppleBooksProvider()
        self._internet_archive = InternetArchiveProvider()
        self._google = GoogleBooksProvider(api_key=google_api_key)
        self._open_library = OpenLibraryProvider()
        self._wikipedia = WikipediaProvider() if enable_wikipedia else None
        self._chinese_providers = tuple(chinese_providers)
        self._extra_providers = tuple(extra_providers)
        _, _, is_external_llm = resolve_harness_model(model)
        self.reasoning_effort = (
            resolve_reasoning_effort(model, reasoning_effort) if is_external_llm else None
        )
        self.agent, self.model_name = create_book_enrichment_agent(
            model=model,
            reasoning_effort=self.reasoning_effort,
            enable_web_research=enable_web_research,
            max_tool_calls=max_tool_calls,
        )

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> BookMetadataHarness:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _build_prompt(self, query: BookLookupQuery) -> str:
        plan = {
            "raw_title": query.raw_title,
            "raw_author": query.raw_author,
            "raw_isbn": query.raw_isbn,
            "isbn": query.isbn,
            "full_title": query.full_title,
            "main_title": query.main_title,
            "author": query.author,
            "alt_authors": list(query.alt_authors),
            "is_chinese": query.is_chinese,
            "has_chinese_providers": bool(self._chinese_providers),
            "has_extra_providers": bool(self._extra_providers),
            "enable_wikipedia": self._wikipedia is not None,
        }
        return (
            "请通过线上图书数据库工具提取以下参考书目的真实书籍简介，并按结构化格式返回。\n"
            f"参考书名：{query.full_title or '（无）'}\n"
            f"参考作者：{query.author or '（无）'}"
            + (f"（外文原名：{', '.join(query.alt_authors)}）" if query.alt_authors else "")
            + f"\n参考 ISBN：{query.isbn or '（无）'}\n"
            f"CURIO_QUERY_JSON:{json.dumps(plan, ensure_ascii=False)}"
        )

    def lookup_with_trace(
        self,
        title: str = "",
        author: str = "",
        isbn: str | None = None,
        *,
        force_refresh: bool = False,
    ) -> HarnessLookupTrace:
        """执行一次完整的 Pydantic AI Harness 检索并返回可观测审计追踪信息。"""
        start = time.monotonic()
        query = BookLookupQuery.from_raw(title=title, author=author, isbn=isbn)
        cache_key = self._transport._build_cache_key(query)
        if cache_key is None:
            empty = HarnessBookMetadata(found=False, description="", source="none")
            return HarnessLookupTrace(
                query=query,
                output=empty,
                metadata=None,
                tools_called=(),
                model_name=self.model_name,
                reasoning_effort=self.reasoning_effort,
                elapsed_ms=(time.monotonic() - start) * 1000.0,
            )

        if not force_refresh:
            hit, cached = self._transport._read_cache(cache_key)
            if hit:
                out = (
                    HarnessBookMetadata(
                        found=True,
                        description=cached.description,
                        source=cached.source,
                        matched_title=cached.matched_title,
                        page_count=cached.page_count,
                        published_year=cached.published_year,
                        categories=list(cached.categories),
                    )
                    if cached is not None
                    else HarnessBookMetadata(found=False, description="", source="none")
                )
                return HarnessLookupTrace(
                    query=query,
                    output=out,
                    metadata=cached,
                    tools_called=(),
                    model_name=self.model_name,
                    reasoning_effort=self.reasoning_effort,
                    from_cache=True,
                    elapsed_ms=(time.monotonic() - start) * 1000.0,
                )

        self._transport.clear_probes()
        deps = BookHarnessDeps(
            query=query,
            http_get=self._transport._http_get_json,
            douban_provider=self._douban,
            baidu_baike_provider=self._baidu_baike,
            apple_books_provider=self._apple_books,
            internet_archive_provider=self._internet_archive,
            google_provider=self._google,
            open_library_provider=self._open_library,
            wikipedia_provider=self._wikipedia,
            chinese_providers=self._chinese_providers,
            extra_providers=self._extra_providers,
        )
        run_result = self.agent.run_sync(self._build_prompt(query), deps=deps)
        probes = self._transport.take_probes()
        output = run_result.output
        metadata = output.to_enriched_metadata()
        self._transport._write_cache(cache_key, metadata)
        return HarnessLookupTrace(
            query=query,
            output=output,
            metadata=metadata,
            tools_called=tuple(deps.online_tools_called),
            model_name=self.model_name,
            reasoning_effort=self.reasoning_effort,
            from_cache=False,
            probes=probes,
            elapsed_ms=(time.monotonic() - start) * 1000.0,
        )

    def fetch(
        self,
        title: str = "",
        author: str = "",
        isbn: str | None = None,
        *,
        force_refresh: bool = False,
    ) -> EnrichedMetadata | None:
        """兼容 ``BookMetadataFetcher.fetch`` 接口，通过 Harness Agent 提取书籍简介与基础元数据。"""
        return self.lookup_with_trace(
            title=title,
            author=author,
            isbn=isbn,
            force_refresh=force_refresh,
        ).metadata

    def enrich_book(
        self,
        book: Book,
        *,
        overwrite_description: bool = True,
        force_refresh: bool = False,
        require_online: bool = False,
    ) -> EnrichedMetadata | None:
        """强制通过 Pydantic AI Harness 访问线上图书数据库并补全 ``Book`` 的简介、页数与年份。"""
        meta = self.fetch(
            title=book.title,
            author=book.author,
            isbn=book.isbn,
            force_refresh=force_refresh,
        )
        if meta is None:
            if require_online:
                raise LookupError(
                    f"未能通过线上图书数据库 Harness 查询到《{book.title}》（ISBN: {book.isbn or '无'}）的书籍简介。"
                )
            return None

        if overwrite_description or not book.description.strip():
            book.description = meta.description
        if book.format_info.page_count is None and meta.page_count:
            book.format_info.page_count = meta.page_count
            book.format_info.length_bucket = derive_length_bucket(meta.page_count)
        if book.year is None and meta.published_year:
            book.year = meta.published_year
        return meta
