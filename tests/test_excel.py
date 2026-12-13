"""Curio Excel（.xlsx）图书读取、索书号解析与标签列导出测试套件。"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from curio.cli import main as cli_main
from curio.enrichment import BookMetadataFetcher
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
        # 中图法：伦理学普及读物
        c_eth = parse_call_number_cues("B82-49/4")
        self.assertEqual(c_eth.fiction_type, "非虚构")
        self.assertIn("哲学思辨", c_eth.tags)
        self.assertIn("TOK:知识与伦理", c_eth.tags)

        # 中图法：数学
        c_math = parse_call_number_cues("O1-49/64")
        self.assertIn("数学", c_math.tags)
        self.assertIn("TOK:数学", c_math.tags)

        # 杜威十进制：人工智能
        c_ai = parse_call_number_cues("006.3 MCP")
        self.assertIn("人工智能", c_ai.tags)
        self.assertIn("计算机科学", c_ai.tags)

        # 校本前缀 + DDC：DP 政治
        c_pol = parse_call_number_cues("DP 320.94 WRI")
        self.assertEqual(c_pol.interest_levels, ("G11-G12",))
        self.assertIn("TOK:知识与政治", c_pol.tags)

        # 杜威十进制：漫画艺术
        c_comic = parse_call_number_cues("741.5 USC")
        self.assertEqual(c_comic.book_format, "图像小说/漫画")
        self.assertIn("艺术审美", c_comic.tags)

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
            self.assertEqual(result.tag_column, "标签")
            self.assertEqual(result.column_index, 9)
            self.assertEqual(result.column_letter, "I")
            self.assertEqual(result.total_rows, 10)
            self.assertEqual(result.tagged_rows, 10)
            self.assertEqual(result.enriched_rows, 2)
            self.assertTrue(all(e.online_lookup_attempted for e in result.entries))
            self.assertGreaterEqual(len(requested_urls), 10)

            # 读回输出 Excel，校验原 A..H 列逐格一致，且第 I 列为非空标签列
            tagged_sheet = read_xlsx(out_path)
            self.assertEqual(tagged_sheet.max_col, 9)
            self.assertEqual(tagged_sheet.headers[9], "标签")
            for col in range(1, 9):
                self.assertEqual(tagged_sheet.headers[col], original.headers[col])

            self.assertEqual(len(tagged_sheet.rows), len(original.rows))
            by_title: dict[str, str] = {}
            for orig_row, new_row in zip(original.rows, tagged_sheet.rows, strict=True):
                self.assertEqual(orig_row.row_number, new_row.row_number)
                for col in range(1, 9):
                    self.assertEqual(
                        new_row.cells.get(col, ""),
                        orig_row.cells.get(col, ""),
                    )
                tag_text = new_row.cells.get(9, "").strip()
                self.assertTrue(
                    len(tag_text) > 0,
                    f"第 {new_row.row_number} 行未生成标签",
                )
                by_title[new_row.cells.get(3, "")] = tag_text

            # 校验关键示例图书的典型中英双语标签命中
            self.assertIn("哲学思辨(Philosophy)", by_title["你会杀死那个胖子吗"])
            self.assertIn("数学(Mathematics)", by_title["像数学家一样思考."])
            self.assertIn("现实与经典文学(Literary & Classic Fiction)", by_title["冰心经典作品选."])
            self.assertIn("商业与管理(Business & Management)", by_title["卧底经济学.1"])
            self.assertIn("历史人文(History & Humanities)", by_title["地道风物：湘西"])
            self.assertIn(
                "人工智能(Artificial Intelligence)",
                by_title["Artificial intelligence : building smarter machines"],
            )
            self.assertIn("虚构(Fiction)", by_title["The Borrowers"])
            self.assertIn("反乌托邦(Dystopian)", by_title["Brave New World"])
            self.assertIn(
                "TOK:知识与政治(Knowledge & Politics)",
                by_title["British politics : a very short introduction"],
            )
            self.assertIn("艺术审美(Art & Aesthetics)", by_title["Comic art"])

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
                self.assertEqual(dim.attrib.get("ref"), "A1:I11")

                i1_cell = ws_root.find(".//m:c[@r='I1']", _MAIN_NS)
                self.assertIsNotNone(i1_cell)
                assert i1_cell is not None
                self.assertEqual(i1_cell.attrib.get("s"), "2")

                # 日期列的样式与序列号保持不变
                b2_cell = ws_root.find(".//m:c[@r='B2']", _MAIN_NS)
                self.assertIsNotNone(b2_cell)
                assert b2_cell is not None
                self.assertEqual(b2_cell.attrib.get("s"), "1")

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
            self.assertEqual(res.column_letter, "F")
            self.assertEqual(res.tagged_rows, 2)  # 跳过空行
            self.assertTrue(all(e.online_lookup_attempted for e in res.entries))
            self.assertTrue(any(e.needs_review for e in res.entries))

            sheet = read_xlsx(xlsx_path)
            self.assertEqual(sheet.headers[6], "Curio标签")
            self.assertIn("Hi-Lo(高兴趣低难度)", sheet.rows[0].cells[6])
            self.assertIn("共享地球(Sharing the Planet)", sheet.rows[0].cells[6])
            self.assertEqual(sheet.rows[1].cells.get(6, ""), "")
            self.assertIn("高年级慎读(Mature)", sheet.rows[2].cells[6])

            # 再次运行同一标签列时，原地覆盖第 6 列而不是重复追加第 7 列
            with patch.object(BookMetadataFetcher, "_http_get_json", return_value=None):
                res_again = tag_excel_books(
                    xlsx_path,
                    xlsx_path,
                    tag_column="Curio标签",
                    tag_format="junior",
                    agent_model="router",
                )
            self.assertEqual(res_again.column_index, 6)
            sheet_again = read_xlsx(xlsx_path)
            self.assertEqual(sheet_again.max_col, 6)
            self.assertTrue(len(sheet_again.rows[0].cells[6]) > 0)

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
            self.assertIn("列 I（标签）", output_text)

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


if __name__ == "__main__":
    unittest.main()
