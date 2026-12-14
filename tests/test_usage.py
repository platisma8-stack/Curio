"""Token 用量统计、模型成本计算与 CLI 汇总输出测试套件。"""

from __future__ import annotations

from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from curio.cli import main as cli_main
from curio.enrichment import BookMetadataFetcher
from curio.excel import create_xlsx, tag_excel_books
from curio.harness_enrichment import BookMetadataHarness
from curio.models import Book
from curio.storage import LibraryRepository
from curio.tagging import BookTagger
from curio.usage import (
    BookUsageItem,
    TokenUsage,
    extract_token_usage,
    format_cost_usd,
    format_usage_report,
)


class TestTokenUsageAndPricing(unittest.TestCase):
    def test_token_usage_addition_and_unknown_cost_propagation(self) -> None:
        empty = TokenUsage()
        self.assertEqual(empty.total_tokens, 0)
        self.assertEqual(empty.cost_usd, Decimal("0"))
        self.assertFalse(empty.has_tokens)

        u1 = TokenUsage(
            input_tokens=1000,
            output_tokens=200,
            cache_read_tokens=400,
            reasoning_tokens=100,
            requests=1,
            cost_usd=Decimal("0.002"),
        )
        u2 = TokenUsage(
            input_tokens=500,
            output_tokens=300,
            requests=1,
            cost_usd=Decimal("0.003"),
        )
        combined = empty + u1 + u2
        self.assertEqual(combined.input_tokens, 1500)
        self.assertEqual(combined.output_tokens, 500)
        self.assertEqual(combined.total_tokens, 2000)
        self.assertEqual(combined.cache_read_tokens, 400)
        self.assertEqual(combined.reasoning_tokens, 100)
        self.assertEqual(combined.requests, 2)
        self.assertEqual(combined.cost_usd, Decimal("0.005"))

        unknown = TokenUsage(input_tokens=100, output_tokens=50, requests=1, cost_usd=None)
        self.assertIsNone((u1 + unknown).cost_usd)
        self.assertEqual(TokenUsage.sum([u1, u2]).cost_usd, Decimal("0.005"))
        self.assertEqual(unknown.to_dict()["cost_usd"], None)
        self.assertEqual(u1.to_dict()["total_tokens"], 1200)

    def test_extract_usage_for_known_proxy_unknown_and_env_override_models(self) -> None:
        # 1) 本地确定性路由器：0 tokens / $0.0000
        def router_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart("ok")])

        router_res = Agent(FunctionModel(router_fn, model_name="curio-harness-router")).run_sync("hi")
        router_usage = extract_token_usage(router_res, model_name="curio-harness-router")
        self.assertEqual(router_usage, TokenUsage())

        # 2) 官方已知模型（gpt-6.1-terra）：自动通过 genai-prices 计价（含缓存与推理）
        def gpt_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart("ok")],
                usage=RequestUsage(
                    input_tokens=1000,
                    output_tokens=500,
                    output_reasoning_tokens=200,
                ),
                model_name="gpt-6.1-terra",
                provider_name="openai",
            )

        gpt_res = Agent(FunctionModel(gpt_fn, model_name="gpt-6.1-terra")).run_sync("hi")
        gpt_usage = extract_token_usage(gpt_res, model_name="openai:gpt-6.1-terra")
        self.assertEqual(gpt_usage.input_tokens, 1000)
        self.assertEqual(gpt_usage.output_tokens, 500)
        self.assertEqual(gpt_usage.reasoning_tokens, 200)
        self.assertEqual(gpt_usage.cost_usd, Decimal("0.0035"))

        # 3) 第三方 OpenAI 兼容代理调用 Anthropic / slash 前缀模型：自动回退裸模型名计价
        def proxy_claude_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart("ok")],
                usage=RequestUsage(input_tokens=1000, output_tokens=500),
                model_name="anthropic/claude-sonnet-4-6",
                provider_name="openai",
                provider_url="https://proxy.example.test/v1",
            )

        proxy_res = Agent(
            FunctionModel(proxy_claude_fn, model_name="anthropic/claude-sonnet-4-6")
        ).run_sync("hi")
        proxy_usage = extract_token_usage(proxy_res, model_name="openai:anthropic/claude-sonnet-4-6")
        self.assertIsNotNone(proxy_usage.cost_usd)
        self.assertGreater(proxy_usage.cost_usd or Decimal("0"), Decimal("0"))

        # 4) 未知模型名：无单价时 cost_usd 为 None；配置环境变量单价后可精确计算
        def unknown_fn(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart("ok")],
                usage=RequestUsage(
                    input_tokens=1000,
                    cache_read_tokens=400,
                    output_tokens=500,
                ),
                model_name="my-private-llm",
                provider_name="openai",
            )

        unk_res = Agent(FunctionModel(unknown_fn, model_name="my-private-llm")).run_sync("hi")
        with patch.dict(os.environ, {}, clear=True):
            unk_usage = extract_token_usage(unk_res, model_name="openai:my-private-llm")
            self.assertEqual(unk_usage.total_tokens, 1500)
            self.assertIsNone(unk_usage.cost_usd)
            self.assertEqual(format_cost_usd(unk_usage.cost_usd), "未知")

        with patch.dict(
            os.environ,
            {
                "CURIO_INPUT_PRICE_PER_MTOK": "2.0",
                "CURIO_OUTPUT_PRICE_PER_MTOK": "8.0",
                "CURIO_CACHE_READ_PRICE_PER_MTOK": "0.5",
            },
            clear=True,
        ):
            env_usage = extract_token_usage(unk_res, model_name="openai:my-private-llm")
            # 600 * 2.0 / 1M + 400 * 0.5 / 1M + 500 * 8.0 / 1M = 0.0012 + 0.0002 + 0.0040 = 0.0054
            self.assertEqual(env_usage.cost_usd, Decimal("0.0054"))

    def test_format_usage_report_includes_per_book_and_total(self) -> None:
        items = [
            BookUsageItem(
                label="第 2 行 《三体》",
                enrichment_usage=TokenUsage(input_tokens=1000, output_tokens=200, requests=2, cost_usd=Decimal("0.002")),
                tagging_usage=TokenUsage(input_tokens=500, output_tokens=300, requests=1, cost_usd=Decimal("0.002")),
            ),
            BookUsageItem(
                label="第 3 行 《活着》",
                enrichment_usage=TokenUsage(input_tokens=600, output_tokens=100, requests=1, cost_usd=Decimal("0.0011")),
                tagging_usage=TokenUsage(input_tokens=400, output_tokens=200, requests=1, cost_usd=Decimal("0.0014")),
            ),
        ]
        lines = format_usage_report(items)
        joined = "\n".join(lines)
        self.assertIn("Token 用量与成本统计：", joined)
        self.assertIn("第 2 行 《三体》: 输入 1,500 / 输出 500 / 合计 2,000 tokens | 成本: $0.004000 (检索 1,200 + 打标 800)", joined)
        self.assertIn("第 3 行 《活着》: 输入 1,000 / 输出 300 / 合计 1,300 tokens | 成本: $0.002500 (检索 700 + 打标 600)", joined)
        self.assertIn("总计（2 本书）: 输入 2,500 / 输出 800 / 合计 3,300 tokens | 总成本: $0.006500 (检索 1,900 + 打标 1,400)", joined)


class TestEndToEndUsageReporting(unittest.TestCase):
    def test_excel_pipeline_and_audit_log_track_per_book_and_total_usage(self) -> None:
        def mock_enrich_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            has_return = any(
                isinstance(part, ToolReturnPart)
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
            )
            if not has_return:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="query_google_books_by_isbn", args={"isbn": "9780060850524"})],
                    usage=RequestUsage(input_tokens=400, output_tokens=100),
                    model_name="gpt-6.1-terra",
                    provider_name="openai",
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args={
                            "found": True,
                            "description": "A classic dystopian novel exploring technology and society.",
                            "source": "google_books",
                            "matched_title": "Brave New World",
                        },
                    )
                ],
                usage=RequestUsage(input_tokens=600, output_tokens=100),
                model_name="gpt-6.1-terra",
                provider_name="openai",
            )

        def mock_tag_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt = ""
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                            prompt = part.content
            if "Brave New World" in prompt:
                args = {
                    "description_zh": "这部反乌托邦小说探讨技术和社会。",
                    "description_en": "A dystopian novel about technology and society.",
                    "reading_grades": ["G10", "G11", "G12"],
                    "controlled_tags": [
                        {"tag": "反乌托邦", "confidence": 0.96, "evidence": "dystopian novel"}
                    ],
                    "micro_topics": [],
                }
                usage = RequestUsage(input_tokens=1000, output_tokens=200)
            else:
                args = {
                    "insufficient_context": True,
                    "reading_grades": [],
                    "controlled_tags": [],
                    "micro_topics": [],
                }
                usage = RequestUsage(input_tokens=500, output_tokens=100)
            return ModelResponse(
                parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)],
                usage=usage,
                model_name="gpt-6.1-terra",
                provider_name="openai",
            )

        def fake_http(url: str) -> dict[str, Any] | None:
            if "googleapis.com" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "Brave New World",
                                "description": "A classic dystopian novel exploring technology and society.",
                            }
                        }
                    ]
                }
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            in_xlsx = Path(tmpdir) / "books.xlsx"
            out_xlsx = Path(tmpdir) / "books_out.xlsx"
            audit_json = Path(tmpdir) / "audit.json"
            create_xlsx(
                in_xlsx,
                headers=["Title", "Author", "ISBN"],
                rows=[
                    ["Brave New World", "Aldous Huxley", "978-0-06-085052-4"],
                    ["Another Book", "Some Author", "978-0-15-204737-5"],
                ],
            )
            harness = BookMetadataHarness(
                model=FunctionModel(mock_enrich_llm, model_name="gpt-6.1-terra"),
                http_get=fake_http,
            )
            tagger = BookTagger(model=FunctionModel(mock_tag_llm, model_name="gpt-6.1-terra"))
            try:
                res = tag_excel_books(
                    in_xlsx,
                    out_xlsx,
                    tagger=tagger,
                    metadata_fetcher=harness,
                    audit_log_path=audit_json,
                )
            finally:
                harness.close()

            # 第 1 本书：检索 (1000 in, 200 out, $0.002) + 打标 (1000 in, 200 out, $0.002) = 2000 in, 400 out, $0.004
            e0 = res.entries[0]
            self.assertEqual(e0.enrichment_usage.input_tokens, 1000)
            self.assertEqual(e0.enrichment_usage.output_tokens, 200)
            self.assertEqual(e0.tagging_usage.input_tokens, 1000)
            self.assertEqual(e0.tagging_usage.output_tokens, 200)
            self.assertEqual(e0.usage.total_tokens, 2400)
            self.assertEqual(e0.usage.cost_usd, Decimal("0.004"))

            # 第 2 本书（即使 insufficient_context=True 仍统计打标 token）：
            # 检索 (1000 in, 200 out, $0.002) + 打标 (500 in, 100 out, $0.001) = 1500 in, 300 out, $0.003
            e1 = res.entries[1]
            self.assertIn("反乌托邦", e0.description_zh)
            self.assertEqual(e1.description_zh, "")
            self.assertEqual(e1.description_en, e1.description)
            self.assertEqual(e1.usage.input_tokens, 1500)
            self.assertEqual(e1.usage.output_tokens, 300)
            self.assertEqual(e1.usage.cost_usd, Decimal("0.003"))

            # 总计：3500 in, 700 out, 4200 total, $0.007
            self.assertEqual(res.total_usage.input_tokens, 3500)
            self.assertEqual(res.total_usage.output_tokens, 700)
            self.assertEqual(res.total_usage.total_tokens, 4200)
            self.assertEqual(res.total_usage.cost_usd, Decimal("0.007"))

            # 审计日志中包含总计与每本书的 usage 明细
            audit = json.loads(audit_json.read_text(encoding="utf-8"))
            self.assertEqual(audit["summary"]["usage"]["total_tokens"], 4200)
            self.assertAlmostEqual(audit["summary"]["usage"]["cost_usd"], 0.007, places=6)
            self.assertEqual(audit["records"][0]["usage"]["total_tokens"], 2400)
            self.assertEqual(audit["records"][0]["enrichment_usage"]["total_tokens"], 1200)
            self.assertEqual(audit["records"][0]["tagging_usage"]["total_tokens"], 1200)

    def test_cli_commands_print_per_book_and_total_usage_at_exit(self) -> None:
        def fake_http_get_json(_self: BookMetadataFetcher, url: str) -> dict[str, Any] | None:
            if "9787300200811" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "海湾日记",
                                "description": "七年级学生合作研究海洋生态与塑料污染，并用 Python 分析数据。",
                            }
                        }
                    ]
                }
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "library.json"
            in_xlsx = Path(tmpdir) / "in.xlsx"
            out_xlsx = Path(tmpdir) / "out.xlsx"
            create_xlsx(
                in_xlsx,
                headers=["Title", "Author", "ISBN"],
                rows=[["海湾日记", "林海", "978-7-30020081-1"]],
            )

            with patch.object(BookMetadataFetcher, "_http_get_json", fake_http_get_json):
                # 1) tag-excel
                buf_excel = io.StringIO()
                with redirect_stdout(buf_excel):
                    code = cli_main(
                        [
                            "tag-excel",
                            str(in_xlsx),
                            "-o",
                            str(out_xlsx),
                            "--model",
                            "router",
                        ]
                    )
                self.assertEqual(code, 0)
                out_excel = buf_excel.getvalue()
                self.assertIn("Token 用量与成本统计：", out_excel)
                self.assertIn("第 2 行 《海湾日记》", out_excel)
                self.assertIn("总计（1 本书）: 输入 0 / 输出 0 / 合计 0 tokens | 总成本: $0.0000", out_excel)

                # 2) lookup
                buf_lookup = io.StringIO()
                with redirect_stdout(buf_lookup):
                    code = cli_main(
                        ["lookup", "--isbn", "978-7-30020081-1", "--model", "router"]
                    )
                self.assertEqual(code, 0)
                out_lookup = buf_lookup.getvalue()
                self.assertIn("Token 用量与成本统计：", out_lookup)
                self.assertIn("《海湾日记》", out_lookup)
                self.assertIn("总计（1 本书）", out_lookup)

                # 3) add-book
                buf_add = io.StringIO()
                with redirect_stdout(buf_add):
                    code = cli_main(
                        [
                            "--db",
                            str(db_path),
                            "add-book",
                            "--id",
                            "b99",
                            "--title",
                            "海湾日记",
                            "--author",
                            "林海",
                            "--isbn",
                            "978-7-30020081-1",
                            "--model",
                            "router",
                            "--auto-tag",
                        ]
                    )
                self.assertEqual(code, 0)
                out_add = buf_add.getvalue()
                self.assertIn("Token 用量与成本统计：", out_add)
                self.assertIn("[b99] 《海湾日记》", out_add)
                self.assertIn("总计（1 本书）", out_add)

                # 4) auto-tag
                repo = LibraryRepository.load_or_create_sample(db_path)
                repo.upsert_book(
                    Book(id="b100", title="海湾日记", author="林海", isbn="978-7-30020081-1")
                )
                repo.save()
                buf_auto = io.StringIO()
                with redirect_stdout(buf_auto):
                    code = cli_main(
                        [
                            "--db",
                            str(db_path),
                            "auto-tag",
                            "--book",
                            "b100",
                            "--model",
                            "router",
                        ]
                    )
                self.assertEqual(code, 0)
                out_auto = buf_auto.getvalue()
                self.assertIn("Token 用量与成本统计：", out_auto)
                self.assertIn("[b100] 《海湾日记》", out_auto)
                self.assertIn("总计（1 本书）", out_auto)


if __name__ == "__main__":
    unittest.main()
