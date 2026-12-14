"""Curio Excel（.xlsx）图书读取、索书号解析与标签列导出测试套件。"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from curio.cli import main as cli_main
from curio.enrichment import BookMetadataFetcher
from curio.tagging import BookTagger
from curio.usage import TokenUsage
from curio.excel import (
    column_index_to_letter,
    column_letter_to_index,
    create_xlsx,
    detect_book_language,
    find_reference_excel,
    parse_call_number_cues,
    parse_sublocation_cues,
    read_xlsx,
    tag_excel_books,
)

SAMPLE_EXCEL_PATH = Path(__file__).resolve().parent.parent / "data" / "Book Data Sample.xlsx"
_MAIN_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class TestExcelUtilitiesAndCues(unittest.TestCase):
    def test_column_letter_index_roundtrip(self) -> None:
        self.assertEqual(column_index_to_letter(1), "A")
        self.assertEqual(column_index_to_letter(9), "I")
        self.assertEqual(column_index_to_letter(26), "Z")
        self.assertEqual(column_index_to_letter(27), "AA")
        self.assertEqual(column_index_to_letter(52), "AZ")
        for idx in (1, 8, 9, 26, 27, 53, 702, 703):
            self.assertEqual(column_letter_to_index(column_index_to_letter(idx)), idx)

    def test_detect_book_language(self) -> None:
        self.assertEqual(detect_book_language("你会杀死那个胖子吗"), "中文简体")
        self.assertEqual(
            detect_book_language("Artificial intelligence : building smarter machines"),
            "英文原版",
        )
        self.assertEqual(detect_book_language("2026", sublocation="中学书库"), "中文简体")

    def test_parse_sublocation_cues(self) -> None:
        self.assertEqual(parse_sublocation_cues("中学书库"), ["G6-G8", "G9-G10"])
        self.assertEqual(parse_sublocation_cues("Secondary Library"), ["G6-G8", "G9-G10"])
        self.assertEqual(parse_sublocation_cues("Primary Library"), ["G1-G2", "G3-G5"])
        self.assertEqual(parse_sublocation_cues("Early Years"), ["KG"])

    def test_parse_call_number_cues_clc_and_ddc(self) -> None:
        # 中图法：伦理学普及读物（简洁原子词，不含“与”、不含 IB 词）
        c_eth = parse_call_number_cues("B82-49/4")
        self.assertEqual(c_eth.fiction_type, "非虚构")
        self.assertEqual(c_eth.tags, ("哲学", "伦理"))
        self.assertIn("CLC B82", c_eth.classification_hint or "")

        # 中图法：数学
        c_math = parse_call_number_cues("O1-49/64")
        self.assertEqual(c_math.tags, ("数学",))

        # 中图法：地方风物 K29 -> 地域文化（绝非天文地理）
        c_geo = parse_call_number_cues("K296.3/1:2")
        self.assertEqual(c_geo.tags, ("地域文化",))

        # 杜威十进制：经济学 -> 单一规范词 经济（不重复塞 商业与管理）
        c_econ = parse_call_number_cues("OBI 330 HAR")
        self.assertEqual(c_econ.tags, ("经济",))

        # 杜威十进制：人工智能
        c_ai = parse_call_number_cues("006.3 MCP")
        self.assertEqual(c_ai.tags, ("计算机", "人工智能"))

        # 校本前缀 + DDC：DP 政治
        c_pol = parse_call_number_cues("DP 320.94 WRI")
        self.assertEqual(c_pol.interest_levels, ("G11-G12",))
        self.assertEqual(c_pol.tags, ("政治",))

        # 杜威十进制：漫画艺术
        c_comic = parse_call_number_cues("741.5 USC")
        self.assertEqual(c_comic.book_format, "图像小说/漫画")
        self.assertEqual(c_comic.tags, ("艺术",))

        # 英文小说前缀
        c_fic = parse_call_number_cues("F NOR")
        self.assertEqual(c_fic.fiction_type, "虚构")
        self.assertEqual(c_fic.book_format, "纯文字小说")


class TestExcelTaggingPipeline(unittest.TestCase):
    def test_tag_sample_excel_preserves_original_data_and_appends_tag_column(self) -> None:
        self.assertTrue(
            SAMPLE_EXCEL_PATH.exists(),
            f"示例文件缺失: {SAMPLE_EXCEL_PATH}",
        )
        original = read_xlsx(SAMPLE_EXCEL_PATH)
        self.assertEqual(original.sheet_name, "Sheet1")
        self.assertEqual(len(original.rows), 10)
        self.assertEqual(original.max_col, 8)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "Book Data Sample_tagged.xlsx"
            requested_urls: list[str] = []

            def fake_http(url: str) -> dict[str, object] | None:
                requested_urls.append(url)
                if "9780060850524" in url:
                    return {
                        "items": [
                            {
                                "volumeInfo": {
                                    "title": "Brave New World",
                                    "description": "A classic dystopian novel imagining a futuristic society.",
                                    "pageCount": 288,
                                }
                            }
                        ]
                    }
                if "9780152047375" in url:
                    return {
                        "items": [
                            {
                                "volumeInfo": {
                                    "title": "The Borrowers",
                                    "description": "A beloved children's fantasy adventure about miniature people.",
                                    "pageCount": 192,
                                }
                            }
                        ]
                    }
                return None

            with BookMetadataFetcher(cache_db=None, http_get=fake_http) as fetcher:
                result = tag_excel_books(
                    SAMPLE_EXCEL_PATH,
                    out_path,
                    metadata_fetcher=fetcher,
                )

            self.assertEqual(result.output_path, out_path)
            self.assertTrue(out_path.exists())
            self.assertEqual(result.sheet_name, "Sheet1")
            self.assertEqual(result.tag_column, "中文标签")
            self.assertEqual(result.tag_column_en, "英文标签")
            self.assertEqual(result.column_index, 11)
            self.assertEqual(result.column_letter, "K")
            self.assertEqual(result.column_letter_en, "L")
            self.assertEqual(result.grade_column, "适合阅读年级")
            self.assertEqual(result.grade_column_letter, "M")
            self.assertEqual(result.total_rows, 10)
            self.assertEqual(result.tagged_rows, 10)
            self.assertEqual(result.enriched_rows, 2)
            self.assertTrue(all(e.online_lookup_attempted for e in result.entries))
            self.assertGreaterEqual(len(requested_urls), 10)

            # 读回输出 Excel，校验原 A..H 列逐格一致，新增 I..M 五列。
            tagged_sheet = read_xlsx(out_path)
            self.assertEqual(
                tagged_sheet.header_list[8:],
                ["中文简介", "英文简介", "中文标签", "英文标签", "适合阅读年级"],
            )
            for col in range(1, 9):
                self.assertEqual(tagged_sheet.headers[col], original.headers[col])

            self.assertEqual(len(tagged_sheet.rows), len(original.rows))
            by_title: dict[str, str] = {}
            english: dict[str, str] = {}
            grades_by_title: dict[str, str] = {}
            for orig_row, new_row in zip(original.rows, tagged_sheet.rows, strict=True):
                self.assertEqual(orig_row.row_number, new_row.row_number)
                for col in range(1, 9):
                    self.assertEqual(
                        new_row.cells.get(col, ""),
                        orig_row.cells.get(col, ""),
                    )
                tag_text = new_row.cells[11].strip()
                self.assertNotIn("(", tag_text)
                self.assertNotRegex(new_row.cells[12], r"[\u4e00-\u9fff]")
                self.assertTrue(
                    len(tag_text) > 0,
                    f"第 {new_row.row_number} 行未生成标签",
                )
                title = new_row.cells.get(3, "")
                by_title[title] = tag_text
                english[title] = new_row.cells[12]
                grades_by_title[title] = new_row.cells[13].strip()
                self.assertEqual(new_row.cells[9], "")
                if title == "Brave New World":
                    self.assertIn("dystopian novel", new_row.cells[10])
                elif title != "The Borrowers":
                    self.assertEqual(new_row.cells[10], "")

            # 校验有提取简介的书目生成适合阅读年级（G6–G12 逗号分隔），无简介书目留空
            self.assertEqual(grades_by_title["Brave New World"], "G9,G10,G11,G12")
            self.assertEqual(grades_by_title["The Borrowers"], "G6,G7,G8")
            self.assertEqual(grades_by_title["Comic art"], "")

            # 校验关键示例图书的简洁双语标签命中（无“与”拼接、无重复词、无 PYP/TOK 污染、每书 <=5 标签）
            self.assertEqual(by_title["你会杀死那个胖子吗"], "哲学, 伦理")
            self.assertEqual(english["你会杀死那个胖子吗"], "Philosophy, Ethics")
            self.assertEqual(by_title["像数学家一样思考."], "数学")
            self.assertEqual(english["像数学家一样思考."], "Mathematics")
            self.assertEqual(by_title["冰心经典作品选."], "经典文学")
            self.assertEqual(by_title["卧底经济学.1"], "经济")
            self.assertEqual(by_title["地道风物：湘西"], "地域文化")
            self.assertIn("Artificial Intelligence", english["Artificial intelligence : building smarter machines"])
            self.assertIn("奇幻", by_title["The Borrowers"])
            self.assertIn("Dystopian", english["Brave New World"])
            self.assertEqual(by_title["British politics : a very short introduction"], "政治")
            self.assertEqual(english["Comic art"], "Art")
            for entry in result.entries:
                self.assertLessEqual(len(entry.tags), 5)
            for text in by_title.values():
                for forbidden in ("与", "商业与管理", "天文地理", "我们如何组织自己", "TOK:", "变化("):
                    self.assertNotIn(forbidden, text)

            # 校验 OOXML 完整性：命名空间、mc:Ignorable、表头样式继承与 dimension 更新
            with zipfile.ZipFile(out_path, "r") as zf:
                ws_text = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
                self.assertIn("mc:Ignorable=", ws_text)
                self.assertIn("xmlns:xr2=", ws_text)
                self.assertIn("xmlns:xr3=", ws_text)

                ws_root = ET.fromstring(ws_text.encode("utf-8"))
                dim = ws_root.find("m:dimension", _MAIN_NS)
                self.assertIsNotNone(dim)
                assert dim is not None
                self.assertEqual(dim.attrib.get("ref"), "A1:M11")

                i1_cell = ws_root.find(".//m:c[@r='I1']", _MAIN_NS)
                self.assertIsNotNone(i1_cell)
                assert i1_cell is not None
                self.assertEqual(i1_cell.attrib.get("s"), "2")

                j1_cell = ws_root.find(".//m:c[@r='J1']", _MAIN_NS)
                self.assertIsNotNone(j1_cell)
                assert j1_cell is not None
                self.assertEqual(j1_cell.attrib.get("s"), "2")

                # 日期列的样式与序列号保持不变
                b2_cell = ws_root.find(".//m:c[@r='B2']", _MAIN_NS)
                self.assertIsNotNone(b2_cell)
                assert b2_cell is not None
                self.assertEqual(b2_cell.attrib.get("s"), "1")

    def test_parallel_rows_keep_descriptions_usage_and_audit_in_order(self) -> None:
        first_started = Event()
        second_done = Event()

        def fake_http(_fetcher, url):
            isbn = "9780060850524" if "9780060850524" in url else "9780152047375"
            return {"items": [{"volumeInfo": {"description": f"Book description for {isbn}"}}]}

        def fake_tag(tagger, book, **kwargs):
            if book.title == "2":
                self.assertTrue(first_started.wait(timeout=5))
            tagger.last_descriptions = (f"简介{book.title}", book.description)
            tagger.last_usage = TokenUsage(input_tokens=int(book.title))
            if book.title == "1":
                first_started.set()
                self.assertTrue(second_done.wait(timeout=5), "未并发处理第二本书")
            else:
                second_done.set()
            return []

        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "parallel.xlsx"
            audit = Path(tmpdir) / "audit.json"
            cache = Path(tmpdir) / "cache.db"
            books = [["1", "9780060850524"], ["2", "9780152047375"]]
            create_xlsx(src, ["Title", "ISBN"], books)
            with patch.object(BookMetadataFetcher, "_http_get_json", fake_http), patch.object(
                BookTagger, "auto_tag_book", fake_tag
            ):
                result = tag_excel_books(src, agent_model="router", cache_db=cache, audit_log_path=audit)
            rows = read_xlsx(result.output_path).rows
            records = json.loads(audit.read_text(encoding="utf-8"))["records"]
            self.assertEqual(result.total_usage.input_tokens, 3)
            for (title, isbn), row, record in zip(books, rows, records, strict=True):
                self.assertEqual(row.cells[3], f"简介{title}")
                self.assertEqual(row.cells[4], f"Book description for {isbn}")
                self.assertEqual(record["isbn"], isbn)
                self.assertEqual(record["tagging_usage"]["input_tokens"], int(title))

            # 并发写入的文件缓存能在下一次串行运行中完整复用。
            with patch.object(BookMetadataFetcher, "_http_get_json") as http:
                cached = tag_excel_books(src, agent_model="router", cache_db=cache, workers=1)
                http.assert_not_called()
            self.assertEqual(cached.enriched_rows, 2)

    def test_parallel_strict_failure_does_not_write_partial_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "strict.xlsx"
            create_xlsx(src, ["Title"], [["First"], ["Second"]])
            original = src.read_bytes()
            with self.assertRaisesRegex(ValueError, "workers"):
                tag_excel_books(src, workers=0)
            with patch.object(BookMetadataFetcher, "_http_get_json", return_value=None):
                with self.assertRaises(LookupError):
                    tag_excel_books(src, src, agent_model="router", workers=2, require_online_description=True)
            self.assertEqual(src.read_bytes(), original)

    def test_custom_chinese_excel_inplace_update_and_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            xlsx_path = Path(tmpdir) / "books_zh.xlsx"
            create_xlsx(
                xlsx_path,
                headers=["书名", "作者", "内容简介", "蓝思值", "页数"],
                rows=[
                    [
                        "海洋塑料追踪手记",
                        "林海",
                        "七年级学生在海洋生态调查中用 Python 分析塑料污染数据。",
                        "HL640L",
                        160,
                    ],
                    ["", "", "", "", ""],
                    [
                        "战火中的少年日记",
                        "陈晨",
                        "讲述战争残酷与心理创伤下的少年成长故事。",
                        "820L",
                        240,
                    ],
                ],
                sheet_name="馆藏书单",
            )

            # 测试原地更新 + grouped 格式（强制线上查询，未命中时回退至表格参考信息）
            with patch.object(BookMetadataFetcher, "_http_get_json", return_value=None):
                res = tag_excel_books(
                    xlsx_path,
                    xlsx_path,
                    tag_column="Curio标签",
                    tag_format="grouped",
                    agent_model="router",
                )
            self.assertEqual(res.sheet_name, "馆藏书单")
            self.assertEqual(res.column_letter, "H")
            self.assertEqual(res.grade_column_letter, "J")
            self.assertEqual(res.tagged_rows, 2)  # 跳过空行
            self.assertTrue(all(e.online_lookup_attempted for e in res.entries))
            self.assertTrue(any(e.needs_review for e in res.entries))

            sheet = read_xlsx(xlsx_path)
            self.assertEqual(sheet.headers[8], "Curio标签")
            first = sheet.rows[0].to_dict(sheet.headers)
            self.assertEqual(first["中文简介"], first["内容简介"])
            self.assertEqual(first["英文简介"], "")
            self.assertIn("高兴趣低难度", first["Curio标签"])
            self.assertIn("Hi-Lo", first["英文标签"])
            self.assertIn("生态", first["Curio标签"])
            self.assertIn("Ecology", first["英文标签"])
            self.assertNotRegex(first["英文标签"], r"[\u4e00-\u9fff]")
            self.assertNotIn("共享地球", first["Curio标签"])
            self.assertEqual(first["适合阅读年级"], "G7")
            self.assertFalse(any(sheet.rows[1].cells.values()))
            self.assertIn("高年级慎读", sheet.rows[2].cells[8])
            self.assertIn("Advisory:Mature", sheet.rows[2].cells[9])
            self.assertEqual(sheet.rows[2].cells[10], "G9,G10,G11,G12")

            # 再次运行时原地覆盖同名列，不重复追加。
            with patch.object(BookMetadataFetcher, "_http_get_json", return_value=None):
                res_again = tag_excel_books(
                    xlsx_path,
                    xlsx_path,
                    tag_column="Curio标签",
                    tag_format="junior",
                    agent_model="router",
                )
            self.assertEqual(res_again.column_index, 8)
            self.assertEqual(res_again.grade_column_letter, "J")
            sheet_again = read_xlsx(xlsx_path)
            self.assertEqual(sheet_again.max_col, 10)
            self.assertIn("🌱 生态自然", sheet_again.rows[0].cells[8])
            self.assertIn("🌱 Ecology", sheet_again.rows[0].cells[9])
            self.assertNotRegex(sheet_again.rows[0].cells[9], r"[\u4e00-\u9fff]")
            self.assertEqual(sheet_again.rows[0].cells[10], "G7")

    def test_existing_bilingual_descriptions_and_custom_tag_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bilingual.xlsx"
            zh = "本书介绍了行星和恒星之间的区别。"
            en = "This book explains how planets differ from stars."
            create_xlsx(path, ["书名", "英文简介", "中文简介", "分类号"], [["星空", en, zh, "P1"]])
            with BookMetadataFetcher(providers=[]) as fetcher:
                with self.assertRaisesRegex(ValueError, "重复"):
                    tag_excel_books(path, path, tag_column_en="中文标签", metadata_fetcher=fetcher)
                tag_excel_books(
                    path, path, tag_column="主题", tag_column_en="Topics", metadata_fetcher=fetcher
                )
            sheet = read_xlsx(path)
            self.assertEqual(sheet.max_col, 7)
            row = sheet.rows[0].to_dict(sheet.headers)
            self.assertEqual(row["中文简介"], zh)
            self.assertEqual(row["英文简介"], en)
            self.assertEqual(row["主题"], "天文")
            self.assertEqual(row["Topics"], "Astronomy")

    def test_bilingual_generation_retries_wrong_language_and_skips_empty_source(self) -> None:
        calls = 0

        def model(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            args = {
                "description_zh": "本书介绍恒星的形成过程。",
                "description_en": "错放的中文" if calls == 1 else "The book explains how stars form.",
            }
            return ModelResponse(parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "retry.xlsx"
            create_xlsx(path, ["书名", "简介"], [["星空", "恒星是如何形成的？"], ["无资料", ""]])
            with BookMetadataFetcher(providers=[]) as fetcher:
                tag_excel_books(path, path, tagger=BookTagger(model=FunctionModel(model)), metadata_fetcher=fetcher)
            self.assertEqual(calls, 2)
            sheet = read_xlsx(path)
            first, second = (row.to_dict(sheet.headers) for row in sheet.rows)
            self.assertEqual(first["英文简介"], "The book explains how stars form.")
            self.assertEqual(second["中文简介"], "")
            self.assertEqual(second["英文简介"], "")

    def test_cli_tag_excel_command_and_error_handling(self) -> None:
        self.assertEqual(find_reference_excel(SAMPLE_EXCEL_PATH.parent), SAMPLE_EXCEL_PATH)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "library.json"
            out_path = Path(tmpdir) / "sample_out.xlsx"

            buf = io.StringIO()
            with patch.object(BookMetadataFetcher, "_http_get_json", return_value=None):
                with redirect_stdout(buf):
                    code = cli_main(
                        [
                            "--db",
                            str(db_path),
                            "tag-excel",
                            str(SAMPLE_EXCEL_PATH),
                            "-o",
                            str(out_path),
                            "--workers",
                            "2",
                            "--model",
                            "router",
                        ]
                    )
            self.assertEqual(code, 0)
            self.assertTrue(out_path.exists())
            self.assertFalse(db_path.exists())
            output_text = buf.getvalue()
            self.assertIn("已完成 Excel 图书批量打标", output_text)
            self.assertIn("线上简介获取：", output_text)
            self.assertIn("列 I（中文简介）", output_text)
            self.assertIn("列 J（英文简介）", output_text)
            self.assertIn("列 K（中文标签）", output_text)
            self.assertIn("列 L（英文标签）", output_text)
            self.assertIn("列 M（适合阅读年级）", output_text)

            # 不存在的输入文件应返回非零退出码
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                bad_code = cli_main(
                    [
                        "--db",
                        str(db_path),
                        "tag-excel",
                        str(Path(tmpdir) / "nonexistent.xlsx"),
                    ]
                )
            self.assertEqual(bad_code, 1)
            self.assertIn("Excel 文件不存在", err_buf.getvalue())

    def test_excel_llm_hint_batch_postpass_and_optional_ib_column(self) -> None:
        prompts_seen: list[str] = []

        def mock_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_text = ""
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                            prompt_text = part.content
            prompts_seen.append(prompt_text)

            if "卧底经济学" in prompt_text:
                args = {
                    "description_zh": "本书借咖啡定价解释市场与博弈论。",
                    "description_en": "The book explores markets and game theory through coffee pricing.",
                    "reading_grades": ["G8", "G6", "G7"],
                    "controlled_tags": [
                        {"tag": "经济", "confidence": 0.95, "evidence": "解读日常生活中的市场定价原理"}
                    ],
                    "micro_topics": [
                        # 低置信孤立开放词应在批量 post-pass 中被过滤
                        {"zh": "咖啡定价", "en": "Coffee Pricing", "confidence": 0.65, "evidence": "咖啡定价"},
                        # 高置信且无字段重叠的开放词应保留
                        {"zh": "博弈论", "en": "Game Theory", "confidence": 0.92, "evidence": "博弈论"},
                    ],
                }
            else:
                args = {
                    "description_zh": "本书介绍英国议会制度的演变。",
                    "description_en": "The book traces the evolution of the British parliamentary system.",
                    "reading_grades": ["G10", "G11", "G12"],
                    "controlled_tags": [
                        {"tag": "政治", "confidence": 0.94, "evidence": "英国议会与民主政治制度"}
                    ],
                    "micro_topics": [
                        {"zh": "议会制度", "en": "Parliamentary System", "confidence": 0.90, "evidence": "议会制度"}
                    ],
                }
            return ModelResponse(parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)])

        with tempfile.TemporaryDirectory() as tmpdir:
            in_xlsx = Path(tmpdir) / "batch.xlsx"
            out_xlsx = Path(tmpdir) / "batch_out.xlsx"
            create_xlsx(
                in_xlsx,
                headers=["Sublocation", "Title", "Author", "Call Number", "Description"],
                rows=[
                    [
                        "Secondary Library",
                        "卧底经济学",
                        "Tim Harford",
                        "OBI 330 HAR",
                        "通过咖啡定价与博弈论解读日常生活中的市场经济原理。",
                    ],
                    [
                        "Secondary Library",
                        "British politics",
                        "Anthony Wright",
                        "DP 320.94 WRI",
                        "介绍英国民主与议会制度的历史演变。",
                    ],
                ],
            )
            tagger = BookTagger(model=FunctionModel(mock_llm, model_name="mock-batch-llm"))
            with BookMetadataFetcher(cache_db=None, http_get=lambda _u: None) as fetcher:
                res = tag_excel_books(
                    in_xlsx,
                    out_xlsx,
                    tagger=tagger,
                    metadata_fetcher=fetcher,
                    include_ib_mapping=True,
                    separator="；",
                )

            # 1) 分类号作为提示传给 LLM，而非直接占坑
            self.assertTrue(any("馆藏分类号参考：DDC 330 经济" in p for p in prompts_seen))
            self.assertTrue(any("馆藏分类号参考：DDC 320.94 政治" in p for p in prompts_seen))

            # 2) 批量后处理过滤低置信孤立开放词，保留高置信主题词
            self.assertEqual(
                res.entries[0].tags,
                ("经济(Economics)", "博弈论(Game Theory)"),
            )
            self.assertEqual(
                res.entries[1].tags,
                ("政治(Politics)", "议会制度(Parliamentary System)"),
            )

            # 3) 适合阅读年级与可选 IB 课程映射分别写入独立列，且中学/DP 书目严禁输出 PYP 标签
            self.assertEqual(res.grade_column, "适合阅读年级")
            self.assertEqual(res.ib_column, "IB课程映射")
            sheet = read_xlsx(out_xlsx)
            self.assertEqual(len(prompts_seen), 2)
            self.assertTrue(all("description_en" in p and "description_zh" in p for p in prompts_seen))
            first, second = (row.to_dict(sheet.headers) for row in sheet.rows)
            self.assertEqual(first["Description"], res.entries[0].description)
            self.assertEqual(first["中文简介"], "本书借咖啡定价解释市场与博弈论。")
            self.assertEqual(first["英文简介"], "The book explores markets and game theory through coffee pricing.")
            self.assertEqual(first["中文标签"], "经济；博弈论")
            self.assertEqual(first["英文标签"], "Economics；Game Theory")
            self.assertEqual(second["中文标签"], "政治；议会制度")
            self.assertEqual(second["英文标签"], "Politics；Parliamentary System")
            self.assertEqual(first["适合阅读年级"], "G6,G7,G8")
            self.assertEqual(second["适合阅读年级"], "G10,G11,G12")
            self.assertIn("TOK:知识与政治", second["IB课程映射"])
            self.assertNotIn("我们如何组织自己", first["IB课程映射"])
            self.assertNotIn("我们如何组织自己", second["IB课程映射"])


if __name__ == "__main__":
    unittest.main()
