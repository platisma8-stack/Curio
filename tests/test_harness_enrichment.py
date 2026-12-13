"""Pydantic AI + pydantic-ai-harness 线上书籍简介提取与护栏测试套件（全离线 Mock）。"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from curio.cli import main as cli_main
from curio.enrichment import BookLookupQuery, BookMetadataFetcher, EnrichedMetadata
from curio.excel import create_xlsx, read_xlsx, tag_excel_books
from curio.harness_enrichment import (
    DEFAULT_HARNESS_INSTRUCTIONS,
    BookDatabaseCapability,
    BookMetadataHarness,
    HarnessBookMetadata,
    HarnessLookupTrace,
    build_model_settings,
    create_book_enrichment_agent,
    load_curio_env,
    resolve_harness_model,
    resolve_reasoning_effort,
)
from curio.enrichment import HttpProbeRecord


class _DummyCNProvider:
    name = "cn_sru_harness_mock"

    def __init__(self, mapping: dict[str, EnrichedMetadata]) -> None:
        self.mapping = mapping
        self.calls: list[str | None] = []

    def lookup(self, query: BookLookupQuery, *, stage: str, http_get: Any) -> EnrichedMetadata | None:
        self.calls.append(query.isbn)
        if stage == "isbn" and query.isbn in self.mapping:
            return self.mapping[query.isbn]
        return None


class TestBookMetadataHarness(unittest.TestCase):
    def test_capability_composition_and_model_resolution(self) -> None:
        cap = BookDatabaseCapability(enable_web_research=True, max_tool_calls=8)
        self.assertGreaterEqual(len(cap.capabilities), 6)

        with patch.dict(os.environ, {}, clear=True):
            _, label_auto, is_llm_auto = resolve_harness_model("auto")
            self.assertEqual(label_auto, "curio-harness-router")
            self.assertFalse(is_llm_auto)

            _, label_router, is_llm_router = resolve_harness_model("router")
            self.assertEqual(label_router, "curio-harness-router")
            self.assertFalse(is_llm_router)

            _, label_explicit, is_llm_explicit = resolve_harness_model("openai:gpt-4o-mini")
            self.assertEqual(label_explicit, "openai:gpt-4o-mini")
            self.assertTrue(is_llm_explicit)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=True):
            _, label_env, is_llm_env = resolve_harness_model("auto")
            self.assertEqual(label_env, "google-gla:gemini-2.5-flash")
            self.assertTrue(is_llm_env)

        # 自定义 OPENAI_API_BASE 与 GOOGLEBOOK_API_KEY 应自动兼容映射，且审计 URL 必须脱敏
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                "OPENAI_API_BASE=https://proxy.example.test/v1\n"
                "OPENAI_API_KEY=sk-test\n"
                "GOOGLEBOOK_API_KEY=AIzaSecretTestKey123\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(load_curio_env(env_file))
                self.assertEqual(os.environ.get("OPENAI_BASE_URL"), "https://proxy.example.test/v1")
                self.assertEqual(os.environ.get("GOOGLE_BOOKS_API_KEY"), "AIzaSecretTestKey123")
                with BookMetadataHarness(model="router", http_get=lambda _u: None) as h:
                    tr = h.lookup_with_trace(title="Brave New World", isbn="9780060850524")
                self.assertTrue(any("googleapis.com" in p.url for p in tr.probes))
                self.assertTrue(all("AIzaSecretTestKey123" not in p.url for p in tr.probes))
                _, label_proxy, is_llm_proxy = resolve_harness_model("auto")
                self.assertEqual(label_proxy, "curio-harness-router")
                self.assertFalse(is_llm_proxy)
                _, label_named, is_llm_named = resolve_harness_model("openai:deepseek-chat")
                self.assertEqual(label_named, "openai:deepseek-chat")
                self.assertTrue(is_llm_named)

        # 官方 api.openai.com 应自动识别为官方端点并默认选用 openai:gpt-6.1-terra，支持 high 推理强度
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_BASE": "https://api.openai.com/v1",
                "OPENAI_BASE_URL": "",
                "OPENAI_API_KEY": "sk-official-test",
                "CURIO_AGENT_MODEL": "openai:gpt-6.1-terra",
                "CURIO_REASONING_EFFORT": "high",
            },
            clear=False,
        ):
            _, label_oai, is_llm_oai = resolve_harness_model("auto")
            self.assertEqual(label_oai, "openai:gpt-6.1-terra")
            self.assertTrue(is_llm_oai)
            self.assertEqual(resolve_reasoning_effort("auto"), "high")
            self.assertEqual(
                build_model_settings(label_oai, is_external_llm=True, reasoning_effort="high"),
                {"openai_reasoning_effort": "high"},
            )
            agent, agent_label = create_book_enrichment_agent(model="auto")
            self.assertEqual(agent_label, "openai:gpt-6.1-terra")
            self.assertEqual(agent.model_settings, {"openai_reasoning_effort": "high"})

            # 支持内联推理强度写法（如 "gpt-6.1-terra high" 或 "openai:gpt-6.1-terra:high"）
            _, label_inline, is_llm_inline = resolve_harness_model("gpt-6.1-terra high")
            self.assertEqual(label_inline, "openai:gpt-6.1-terra")
            self.assertTrue(is_llm_inline)
            self.assertEqual(resolve_reasoning_effort("gpt-6.1-terra high"), "high")
            self.assertEqual(resolve_reasoning_effort("openai:gpt-6.1-terra:medium"), "medium")

            # 非法推理强度应抛出 ValueError
            with self.assertRaises(ValueError):
                resolve_reasoning_effort("openai:gpt-6.1-terra", reasoning_effort="ultra")

    def test_harness_router_waterfall_and_chinese_provider_routing(self) -> None:
        cn_meta = EnrichedMetadata(
            description="中国国家图书馆 CNMARC 提取的湘西地域文化与地理风物简介。",
            source="cn_sru_harness_mock",
            page_count=220,
            published_year=2016,
            matched_title="地道风物：湘西",
        )
        cn_provider = _DummyCNProvider({"9787508657271": cn_meta})

        def fake_http(url: str) -> dict[str, Any] | None:
            if "openlibrary.org/isbn/9780152047375.json" in url:
                return {
                    "title": "The Borrowers",
                    "number_of_pages": 192,
                    "publish_date": "2003",
                    "works": [{"key": "/works/OL262421W"}],
                }
            if "openlibrary.org/works/OL262421W.json" in url:
                return {
                    "description": {
                        "value": "Miniature people live secretly beneath the floorboards of an English house."
                    }
                }
            return None

        with BookMetadataHarness(
            model="router",
            chinese_providers=[cn_provider],
            http_get=fake_http,
        ) as harness:
            # 1) 中文书优先命中自定义中文书目源
            trace_zh = harness.lookup_with_trace(
                title="地道风物：湘西",
                author="范亚昆",
                isbn="978-7-50865727-1",
            )
            self.assertEqual(trace_zh.model_name, "curio-harness-router")
            self.assertEqual(trace_zh.tools_called, ("query_chinese_book_sources",))
            self.assertIsNotNone(trace_zh.metadata)
            assert trace_zh.metadata is not None
            self.assertEqual(trace_zh.metadata.source, "cn_sru_harness_mock")
            self.assertIn("湘西地域文化", trace_zh.metadata.description)

            # 2) 英文书跳过中文源：Google Books / Apple Books / Archive 未命中 -> Open Library 命中
            trace_en = harness.lookup_with_trace(
                title="The Borrowers",
                author="Norton, Mary.",
                isbn="978-0-15-204737-5 (pbk.)",
            )
            self.assertEqual(
                trace_en.tools_called,
                (
                    "query_google_books_by_isbn",
                    "query_apple_books",
                    "query_internet_archive_by_isbn",
                    "query_open_library_by_isbn",
                ),
            )
            self.assertIsNotNone(trace_en.metadata)
            assert trace_en.metadata is not None
            self.assertEqual(trace_en.metadata.source, "open_library")
            self.assertIn("Miniature people", trace_en.metadata.description)
            self.assertEqual(cn_provider.calls, ["9787508657271"])

    def test_output_guardrail_blocks_hallucination_without_online_tool_call(self) -> None:
        """验证 OutputGuardrail 强制拦截未调用线上工具直接编造的简介，并触发模型重试。"""
        saw_retry_message = False

        def hallucinating_then_honest(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal saw_retry_message
            out_tool = info.output_tools[0].name
            has_db_tool_return = False
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, (RetryPromptPart, ToolReturnPart)) and "禁止凭记忆编造" in str(
                            part.content
                        ):
                            saw_retry_message = True
                        if isinstance(part, ToolReturnPart) and part.tool_name == "query_google_books_by_isbn":
                            has_db_tool_return = True

            # 第 1 轮：试图不调用任何线上工具，直接凭空输出简介（应被 OutputGuardrail 拦截并要求重试）
            if not saw_retry_message and not has_db_tool_return:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=out_tool,
                            args={
                                "found": True,
                                "description": "这是一段模型凭记忆编造的书籍简介，未查询任何线上数据库。",
                                "source": "google_books",
                            },
                        )
                    ]
                )

            # 第 2 轮：收到护栏重试指令后，老实调用线上 Google Books 工具
            if not has_db_tool_return:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="query_google_books_by_isbn",
                            args={"isbn": "9780060850524"},
                        )
                    ]
                )

            # 第 3 轮：带 HTML 脏标签返回工具结果，验证 OutputGuardrail.replace 自动净化
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=out_tool,
                        args={
                            "found": True,
                            "description": "<p>Real <b>online</b> dystopian novel synopsis from Google Books.</p>",
                            "source": "google_books",
                            "matched_title": "Brave New World",
                        },
                    )
                ]
            )

        def fake_http(url: str) -> dict[str, Any] | None:
            if "9780060850524" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "Brave New World",
                                "description": "Real online dystopian novel synopsis from Google Books.",
                            }
                        }
                    ]
                }
            return None

        model = FunctionModel(hallucinating_then_honest, model_name="mock-guardrail-llm")
        with BookMetadataHarness(model=model, http_get=fake_http) as harness:
            trace = harness.lookup_with_trace(title="Brave New World", isbn="978-0-06-085052-4")

        self.assertTrue(saw_retry_message, "OutputGuardrail 应拦截未调用线上工具的编造输出")
        self.assertEqual(trace.tools_called, ("query_google_books_by_isbn",))
        self.assertIsNotNone(trace.metadata)
        assert trace.metadata is not None
        self.assertEqual(
            trace.metadata.description,
            "Real online dystopian novel synopsis from Google Books.",
        )

    def test_output_guardrail_rejects_mismatched_title_on_fuzzy_search(self) -> None:
        """验证非 ISBN 模糊搜索若返回不匹配书名，OutputGuardrail 会拦截并要求重试。"""
        saw_mismatch_retry = False

        def fuzzy_mismatch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal saw_mismatch_retry
            out_tool = info.output_tools[0].name
            has_search_return = False
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, (RetryPromptPart, ToolReturnPart)) and "不匹配" in str(
                            part.content
                        ):
                            saw_mismatch_retry = True
                        if isinstance(part, ToolReturnPart) and part.tool_name == "search_google_books":
                            has_search_return = True

            if not has_search_return:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="search_google_books",
                            args={"title": "Brave New World", "author": "Aldous Huxley"},
                        )
                    ]
                )
            if not saw_mismatch_retry:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=out_tool,
                            args={
                                "found": True,
                                "description": "An unrelated biography about another topic entirely.",
                                "source": "google_books",
                                "matched_title": "Totally Unrelated Book",
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=out_tool,
                        args={"found": False, "description": "", "source": "none"},
                    )
                ]
            )

        model = FunctionModel(fuzzy_mismatch_model, model_name="mock-mismatch-llm")
        with BookMetadataHarness(model=model, http_get=lambda _u: None) as harness:
            trace = harness.lookup_with_trace(title="Brave New World", author="Aldous Huxley")

        self.assertTrue(saw_mismatch_retry)
        self.assertIsNone(trace.metadata)

    def test_tool_budgets_refuses_exact_duplicate_tool_call(self) -> None:
        """验证 pydantic-ai-harness ToolBudgets 拒绝完全相同参数的重复调用。"""
        http_calls = 0
        saw_refusal = False

        def duplicate_caller(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal saw_refusal
            out_tool = info.output_tools[0].name
            returns = 0
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, ToolReturnPart):
                            returns += 1
                            if "already ran with these exact arguments" in str(part.content):
                                saw_refusal = True

            if returns < 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="query_google_books_by_isbn",
                            args={"isbn": "9780060850524"},
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=out_tool,
                        args={"found": False, "description": "", "source": "none"},
                    )
                ]
            )

        def fake_http(_url: str) -> dict[str, Any] | None:
            nonlocal http_calls
            http_calls += 1
            return None

        model = FunctionModel(duplicate_caller, model_name="mock-budget-llm")
        with BookMetadataHarness(model=model, http_get=fake_http) as harness:
            harness.lookup_with_trace(title="Brave New World", isbn="9780060850524")

        self.assertTrue(saw_refusal, "ToolBudgets 应拒绝完全重复的参数调用")
        self.assertEqual(http_calls, 1, "重复工具调用被拒后不应再次执行底层 HTTP 请求")

    def test_report_tool_errors_recovers_and_falls_back_to_next_provider(self) -> None:
        """验证 ReportToolErrors 捕获工具异常并允许 Harness 平滑降级到下一个数据源。"""

        def flaky_http(url: str) -> dict[str, Any] | None:
            if "googleapis.com" in url:
                raise RuntimeError("simulated unexpected provider crash")
            if "openlibrary.org/isbn/9780060850524.json" in url:
                return {
                    "title": "Brave New World",
                    "description": "Fallback synopsis from Open Library after Google Books tool error.",
                }
            return None

        with BookMetadataHarness(model="router", http_get=flaky_http) as harness:
            trace = harness.lookup_with_trace(title="Brave New World", isbn="978-0-06-085052-4")

        self.assertIn("query_google_books_by_isbn", trace.tools_called)
        self.assertEqual(trace.tools_called[-1], "query_open_library_by_isbn")
        self.assertIsNotNone(trace.metadata)
        assert trace.metadata is not None
        self.assertEqual(trace.metadata.source, "open_library")
        self.assertIn("Fallback synopsis", trace.metadata.description)

    def test_default_excel_and_cli_lookup_use_harness_and_write_audit_logs(self) -> None:
        def fake_http_get_json(_self: BookMetadataFetcher, url: str) -> dict[str, Any] | None:
            if "googleapis.com" in url and "9787300200811" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "海湾日记",
                                "description": "七年级学生合作研究海洋生态与塑料污染，并用 Python 分析数据。",
                                "pageCount": 164,
                                "publishedDate": "2024",
                            }
                        }
                    ]
                }
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            in_xlsx = Path(tmpdir) / "ref.xlsx"
            out_xlsx = Path(tmpdir) / "ref_tagged.xlsx"
            excel_audit = Path(tmpdir) / "excel_audit.json"
            lookup_audit = Path(tmpdir) / "lookup_audit.json"
            create_xlsx(
                in_xlsx,
                headers=["Title", "Author", "ISBN"],
                rows=[["海湾日记", "林海", "978-7-30020081-1"]],
            )

            with patch.object(BookMetadataFetcher, "_http_get_json", fake_http_get_json):
                # 1) tag_excel_books 默认内部构建 BookMetadataHarness 并输出结构化审计日志
                res = tag_excel_books(
                    in_xlsx,
                    out_xlsx,
                    agent_model="router",
                    write_description_column=True,
                    audit_log_path=excel_audit,
                )
                self.assertEqual(res.enriched_rows, 1)
                self.assertEqual(res.audit_log_path, excel_audit)
                self.assertEqual(res.entries[0].description_source, "google_books")
                self.assertTrue(
                    {"生态(Ecology)", "计算机(Computer Science)"}
                    & set(res.entries[0].tags)
                )
                sheet = read_xlsx(out_xlsx)
                self.assertIn("塑料污染", sheet.rows[0].cells[4])
                self.assertEqual(sheet.headers[6], "适合阅读年级")
                self.assertEqual(sheet.rows[0].cells[6], "G7")

                audit_data = json.loads(excel_audit.read_text(encoding="utf-8"))
                self.assertEqual(audit_data["summary"]["enriched_rows"], 1)
                self.assertEqual(audit_data["summary"]["hit_rate"], 1.0)
                self.assertEqual(audit_data["records"][0]["source"], "google_books")
                self.assertEqual(audit_data["records"][0]["reading_grades"], ["G7"])
                self.assertIn("query_google_books_by_isbn", audit_data["records"][0]["tools_called"])

                # 2) curio lookup --model router --audit-log 打印并落盘 Harness 追踪信息
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = cli_main(
                        [
                            "lookup",
                            "--isbn",
                            "978-7-30020081-1",
                            "--model",
                            "router",
                            "--audit-log",
                            str(lookup_audit),
                        ]
                    )
                self.assertEqual(code, 0)
                output = buf.getvalue()
                self.assertIn("Harness 引擎: curio-harness-router", output)
                self.assertIn("query_google_books_by_isbn", output)
                self.assertIn("塑料污染", output)
                lookup_data = json.loads(lookup_audit.read_text(encoding="utf-8"))
                self.assertTrue(lookup_data["found"])
                self.assertEqual(lookup_data["source"], "google_books")
                self.assertEqual(lookup_data["tool_hits"], ["query_google_books_by_isbn"])

    def test_audit_trace_records_native_calls_tool_hits_and_accurate_failure_summary(self) -> None:
        """验证模糊检索异版容忍指令、原生 web_search 记录、tool_hits 追踪与完整失败诊断摘要。"""
        self.assertIn("其他版次", DEFAULT_HARNESS_INSTRUCTIONS)

        def rejecting_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            has_return = any(
                isinstance(part, ToolReturnPart)
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
            )
            if not has_return:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="search_google_books",
                            args={"title": "冰心经典作品选", "author": "冰心"},
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    NativeToolCallPart(tool_name="web_search", args={"query": "9787552252095"}),
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args={"found": False, "description": "", "source": "none"},
                    ),
                ]
            )

        def fake_http(url: str) -> dict[str, Any] | None:
            if "googleapis.com" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "冰心经典作品选",
                                "description": "本书选取了冰心的经典作品，涵盖小说、散文、杂文等文学样式。",
                            }
                        }
                    ]
                }
            return None

        model = FunctionModel(rejecting_model, model_name="mock-reject-llm")
        with BookMetadataHarness(model=model, http_get=fake_http) as harness:
            trace = harness.lookup_with_trace(
                title="冰心经典作品选.", author="冰心.", isbn="978-7-55225209-5"
            )

        self.assertIsNone(trace.metadata)
        self.assertIn("search_google_books", trace.tools_called)
        self.assertIn("web_search", trace.tools_called)
        self.assertEqual(trace.tool_hits, ("search_google_books",))
        self.assertEqual(trace.failure_summary(), "rejected_by_model(hits=search_google_books)")
        audit = trace.to_audit_dict()
        self.assertEqual(audit["tool_hits"], ["search_google_books"])
        self.assertIn("web_search", audit["tools_called"])

        # 无命中时 failure_summary 不截断且将 HTTP 200 无简介清晰标为 no_desc
        empty_trace = HarnessLookupTrace(
            query=BookLookupQuery.from_raw(title="无简介测试书", isbn="9787552252095"),
            output=HarnessBookMetadata(found=False),
            metadata=None,
            tools_called=(),
            model_name="router",
            probes=(
                HttpProbeRecord(provider="douban_isbn", url="u1", status="http_404", status_code=404),
                HttpProbeRecord(provider="google_books", url="u2", status="ok", status_code=200),
                HttpProbeRecord(provider="apple_books", url="u3", status="ok", status_code=200),
                HttpProbeRecord(provider="open_library", url="u4", status="http_404", status_code=404),
                HttpProbeRecord(provider="internet_archive", url="u5", status="connect_error"),
            ),
        )
        summary = empty_trace.failure_summary()
        self.assertIn("google_books=no_desc", summary)
        self.assertIn("internet_archive=connect_error", summary)
        self.assertNotIn("=ok", summary)


if __name__ == "__main__":
    unittest.main()
