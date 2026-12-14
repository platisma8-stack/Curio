"""纯 Python Excel（.xlsx）图书批量读取、自动打标与标签列回写工具（零第三方依赖）。

直接基于标准库 `zipfile` 与 `xml.dom.minidom` / `xml.etree.ElementTree` 读写 OOXML（.xlsx），
在完整保留原始工作簿样式、格式、日期序列号、列宽与其他工作表的前提下，
按中英文分列写入书籍简介、标签，并写入适合阅读年级。
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AsyncExitStack, ExitStack
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Event, Lock
from typing import Any
from xml.dom import minidom
import xml.etree.ElementTree as ET
import zipfile

from curio.enrichment import (
    DEFAULT_CACHE_DB_PATH,
    BookMetadataFetcher,
    HostRequestPacer,
)
from curio.harness_enrichment import BookMetadataHarness, HarnessLookupTrace
from curio.models import (
    Book,
    FormatEffortProfile,
    ReadabilityProfile,
    SubjectTopicProfile,
)
from curio.tagging import BookTagger
from curio.taxonomy import (
    ALL_GENRES,
    MAX_BOOK_TAGS,
    TAG_EN,
    format_bilingual_tag,
    format_junior_badges,
    normalize_interest_level,
    split_tag_languages,
    strip_bilingual_suffix,
)
from curio.usage import TokenUsage

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_XML_NS = "http://www.w3.org/XML/1998/namespace"

_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
_DIM_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)(?::([A-Za-z]+)(\d+))?$")
_INVALID_XML_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DDC_RE = re.compile(r"(?<![A-Za-z0-9])(\d{3})(?:\.(\d+))?(?![0-9])")
_CLC_RE = re.compile(r"^([A-Z]{1,2})(\d+(?:\.\d+)?)")
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")

DEFAULT_DATA_DIR = Path("data")
DEFAULT_EXCEL_WORKERS = 4


def find_reference_excel(data_dir: str | Path = DEFAULT_DATA_DIR) -> Path:
    """从 ``data`` 目录中定位作为参考信息的原始书籍 Excel（.xlsx）表格。

    会自动忽略临时锁文件（``~$*.xlsx``）以及已生成的打标输出文件（``*_tagged.xlsx``）。
    """
    directory = Path(data_dir)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"参考数据目录不存在: {directory}")

    candidates = sorted(
        p
        for p in directory.glob("*.xlsx")
        if not p.name.startswith("~$") and not p.stem.lower().endswith("_tagged")
    )
    if not candidates:
        raise FileNotFoundError(
            f"在参考目录 {directory} 中未找到原始书籍 Excel（.xlsx）表格。"
        )
    for cand in candidates:
        if cand.name.lower() == "book data sample.xlsx":
            return cand
    return candidates[0]

# Excel 常见中英文表头别名映射（归一化后匹配）
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "title": (
        "title",
        "title/subtitle",
        "titlesubtitle",
        "booktitle",
        "bookname",
        "name",
        "书名",
        "题名",
        "正题名",
        "图书名称",
        "文献题名",
        "标题",
    ),
    "subtitle": ("subtitle", "副题名", "副标题"),
    "author": ("author", "authors", "creator", "writer", "作者", "著者", "责任者"),
    "description": (
        "description",
        "summary",
        "abstract",
        "synopsis",
        "notes",
        "note",
        "subject",
        "subjects",
        "简介",
        "内容简介",
        "内容提要",
        "摘要",
        "主题",
        "主题词",
        "备注",
    ),
    "description_zh": ("中文简介", "description_zh"),
    "description_en": ("英文简介", "description_en"),
    "isbn": ("isbn", "isbn13", "isbn10", "isbn号", "标准书号"),
    "call_number": (
        "callnumber",
        "callno",
        "classification",
        "ddc",
        "clc",
        "索书号",
        "分类号",
        "排架号",
        "中图分类号",
    ),
    "sublocation": (
        "sublocation",
        "location",
        "collection",
        "library",
        "shelf",
        "馆藏地",
        "书库",
        "分馆",
        "馆藏位置",
        "馆藏分区",
    ),
    "barcode": ("barcode", "id", "bookid", "条码", "条码号", "登录号", "编号"),
    "language": ("language", "lang", "语种", "语言"),
    "lexile": ("lexile", "lexilemeasure", "蓝思", "蓝思值"),
    "pages": ("pages", "pagecount", "页数", "页码"),
    "year": ("year", "pubyear", "publicationyear", "publishyear", "出版年", "出版年份", "年份"),
    "interest": (
        "interestlevel",
        "interestlevels",
        "grade",
        "grades",
        "学段",
        "年级",
        "适读年级",
        "适读学段",
    ),
    "advisory": ("contentadvisory", "advisory", "敏感度", "内容分级", "内容提示"),
    "existing_tags": ("existingtags", "原标签", "已有标签"),
}


@dataclass(frozen=True)
class ExcelRow:
    """工作表中的单行数据（保留原始 1-based 行号与列索引映射）。"""

    row_number: int
    cells: dict[int, str]

    def to_dict(self, headers: dict[int, str]) -> dict[str, str]:
        result: dict[str, str] = {}
        for col_idx, header in headers.items():
            if not header:
                continue
            result[header] = self.cells.get(col_idx, "")
        return result


@dataclass(frozen=True)
class ExcelSheetData:
    """从 `.xlsx` 解析出的单个工作表结构化视图。"""

    sheet_name: str
    sheet_path: str
    header_row: int
    headers: dict[int, str]
    rows: list[ExcelRow]
    max_col: int

    @property
    def header_list(self) -> list[str]:
        return [self.headers.get(c, "") for c in range(1, self.max_col + 1)]


@dataclass(frozen=True)
class CallNumberCues:
    """从索书号（DDC / 中图法 CLC / 校本前缀）提取的图书元数据与分类线索。"""

    interest_levels: tuple[str, ...] = ()
    fiction_type: str | None = None
    book_format: str | None = None
    classification_hint: str | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExcelBookTagEntry:
    """Excel 中单行图书的打标结果明细。"""

    row_number: int
    title: str
    author: str
    tags: tuple[str, ...]
    formatted_tags: str
    reading_grades: tuple[str, ...] = ()
    needs_review: bool = False
    description: str = ""
    description_source: str | None = None
    online_lookup_attempted: bool = True
    diagnostic_summary: str = ""
    audit_record: dict[str, Any] | None = None
    ib_tags: tuple[str, ...] = ()
    enrichment_usage: TokenUsage = field(default_factory=TokenUsage)
    tagging_usage: TokenUsage = field(default_factory=TokenUsage)
    description_zh: str = ""
    description_en: str = ""
    formatted_tags_zh: str = ""
    formatted_tags_en: str = ""

    @property
    def formatted_reading_grades(self) -> str:
        return ",".join(self.reading_grades)

    @property
    def usage(self) -> TokenUsage:
        return self.enrichment_usage + self.tagging_usage


@dataclass(frozen=True)
class ExcelTaggingResult:
    """批量 Excel 打标任务执行结果摘要。"""

    input_path: Path
    output_path: Path
    sheet_name: str
    tag_column: str
    column_letter: str
    column_index: int
    total_rows: int
    tagged_rows: int
    entries: tuple[ExcelBookTagEntry, ...] = field(default_factory=tuple)
    enriched_rows: int = 0
    description_column: str | None = None
    description_column_letter: str | None = None
    grade_column: str = "适合阅读年级"
    grade_column_letter: str | None = None
    ib_column: str | None = None
    ib_column_letter: str | None = None
    audit_log_path: Path | None = None
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    tag_column_en: str = "英文标签"
    column_letter_en: str = ""
    description_zh_column_letter: str = ""
    description_en_column_letter: str = ""


# ============================================================================
# OOXML 基础工具：列字母换算、工作表读取与保真写入
# ============================================================================


def column_index_to_letter(index: int) -> str:
    """将 1-based 列号转换为 Excel 列字母（1 -> 'A', 27 -> 'AA'）。"""
    if index < 1:
        raise ValueError(f"列号必须 >= 1，当前值: {index}")
    chars: list[str] = []
    n = index
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def column_letter_to_index(letter: str) -> int:
    """将 Excel 列字母转换为 1-based 列号（'A' -> 1, 'AA' -> 27）。"""
    cleaned = letter.strip().upper()
    if not cleaned or not cleaned.isalpha():
        raise ValueError(f"无效的 Excel 列字母: {letter!r}")
    value = 0
    for ch in cleaned:
        value = value * 26 + (ord(ch) - ord("A") + 1)
    return value


def _parse_cell_ref(ref: str) -> tuple[int, int] | None:
    match = _CELL_REF_RE.match(ref.strip())
    if not match:
        return None
    return column_letter_to_index(match.group(1)), int(match.group(2))


def _sanitize_xml_text(text: str) -> str:
    return _INVALID_XML_CHAR_RE.sub("", text)


def _normalize_header_key(header: str) -> str:
    cleaned = header.strip().lower()
    return re.sub(r"[\s_\-./:：()（）]+", "", cleaned)


def _resolve_workbook_sheets(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """解析 `xl/workbook.xml` 与关系文件，返回 `[(sheet_name, zip_entry_path), ...]`。"""
    if "xl/workbook.xml" not in zf.namelist():
        raise ValueError("无效的 .xlsx 文件：缺少 xl/workbook.xml")

    rel_map: dict[str, str] = {}
    if "xl/_rels/workbook.xml.rels" in zf.namelist():
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        for rel in rels_root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
            rel_id = rel.attrib.get("Id")
            target = rel.attrib.get("Target", "")
            if rel_id and target:
                normalized = target.lstrip("/")
                if not normalized.startswith("xl/"):
                    normalized = f"xl/{normalized}"
                rel_map[rel_id] = normalized

    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    sheets: list[tuple[str, str]] = []
    for idx, sheet_el in enumerate(
        wb_root.findall(f".//{{{_MAIN_NS}}}sheets/{{{_MAIN_NS}}}sheet"),
        start=1,
    ):
        name = sheet_el.attrib.get("name", f"Sheet{idx}")
        rel_id = sheet_el.attrib.get(f"{{{_REL_NS}}}id")
        target = rel_map.get(rel_id or "", f"xl/worksheets/sheet{idx}.xml")
        sheets.append((name, target))

    if not sheets:
        raise ValueError("无效的 .xlsx 文件：工作簿中不包含任何工作表")
    return sheets


def _select_sheet(
    sheets: list[tuple[str, str]],
    sheet: str | int | None,
) -> tuple[str, str]:
    if sheet is None:
        return sheets[0]
    if isinstance(sheet, int):
        if 1 <= sheet <= len(sheets):
            return sheets[sheet - 1]
        raise ValueError(
            f"工作表序号超出范围: {sheet}（共 {len(sheets)} 个工作表）"
        )
    sheet_str = str(sheet).strip()
    for name, path in sheets:
        if name == sheet_str:
            return name, path
    if sheet_str.isdigit():
        idx = int(sheet_str)
        if 1 <= idx <= len(sheets):
            return sheets[idx - 1]
    available = ", ".join(name for name, _ in sheets)
    raise ValueError(f"未找到工作表 {sheet!r}，可用工作表: {available}")


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for si in root.findall(f"{{{_MAIN_NS}}}si"):
        parts = [t.text or "" for t in si.findall(f".//{{{_MAIN_NS}}}t")]
        strings.append("".join(parts))
    return strings


def _extract_cell_text(cell_el: ET.Element, shared_strings: list[str]) -> str:
    cell_type = cell_el.attrib.get("t", "")
    if cell_type == "s":
        v_el = cell_el.find(f"{{{_MAIN_NS}}}v")
        if v_el is None or v_el.text is None:
            return ""
        idx = int(v_el.text)
        return shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
    if cell_type == "inlineStr":
        is_el = cell_el.find(f"{{{_MAIN_NS}}}is")
        if is_el is None:
            return ""
        return "".join(t.text or "" for t in is_el.findall(f".//{{{_MAIN_NS}}}t"))
    if cell_type == "b":
        v_el = cell_el.find(f"{{{_MAIN_NS}}}v")
        if v_el is None or v_el.text is None:
            return ""
        return "TRUE" if v_el.text.strip() == "1" else "FALSE"
    v_el = cell_el.find(f"{{{_MAIN_NS}}}v")
    return "" if (v_el is None or v_el.text is None) else v_el.text


def read_xlsx(
    path: str | Path,
    *,
    sheet: str | int | None = None,
    header_row: int = 1,
) -> ExcelSheetData:
    """读取 `.xlsx` 文件中的指定工作表，返回表头与逐行单元格数据。"""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Excel 文件不存在: {file_path}")
    if header_row < 1:
        raise ValueError(f"表头行号必须 >= 1，当前值: {header_row}")

    try:
        zf = zipfile.ZipFile(file_path, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"无法解析 Excel 文件（仅支持标准 .xlsx 格式）: {file_path}"
        ) from exc

    with zf:
        sheets = _resolve_workbook_sheets(zf)
        sheet_name, sheet_path = _select_sheet(sheets, sheet)
        if sheet_path not in zf.namelist():
            raise ValueError(f"工作表 XML 缺失: {sheet_path}")

        shared_strings = _read_shared_strings(zf)
        ws_root = ET.fromstring(zf.read(sheet_path))

        all_rows: dict[int, dict[int, str]] = {}
        max_col = 0
        fallback_row_num = 0

        for row_el in ws_root.findall(f".//{{{_MAIN_NS}}}sheetData/{{{_MAIN_NS}}}row"):
            r_attr = row_el.attrib.get("r")
            row_num = int(r_attr) if (r_attr and r_attr.isdigit()) else fallback_row_num + 1
            fallback_row_num = row_num

            row_cells: dict[int, str] = {}
            fallback_col = 0
            for cell_el in row_el.findall(f"{{{_MAIN_NS}}}c"):
                ref = cell_el.attrib.get("r", "")
                parsed = _parse_cell_ref(ref) if ref else None
                col_idx = parsed[0] if parsed else fallback_col + 1
                fallback_col = col_idx

                val = _extract_cell_text(cell_el, shared_strings)
                row_cells[col_idx] = val
                if col_idx > max_col:
                    max_col = col_idx

            all_rows[row_num] = row_cells

    raw_headers = all_rows.get(header_row, {})
    headers = {col: text.strip() for col, text in raw_headers.items()}
    data_rows = [
        ExcelRow(row_number=row_num, cells=cells)
        for row_num, cells in sorted(all_rows.items())
        if row_num > header_row
    ]

    return ExcelSheetData(
        sheet_name=sheet_name,
        sheet_path=sheet_path,
        header_row=header_row,
        headers=headers,
        rows=data_rows,
        max_col=max_col,
    )


def _find_direct_children(element: minidom.Element, tag_name: str) -> list[minidom.Element]:
    return [
        node
        for node in element.childNodes
        if node.nodeType == node.ELEMENT_NODE and node.localName == tag_name
    ]


def _set_text_element_content(doc: minidom.Document, t_el: minidom.Element, text: str) -> None:
    safe_text = _sanitize_xml_text(text)
    if safe_text and (
        safe_text[0].isspace() or safe_text[-1].isspace() or "\n" in safe_text
    ):
        t_el.setAttribute("xml:space", "preserve")
    t_el.appendChild(doc.createTextNode(safe_text))


class _SharedStringWriter:
    """增量向 `xl/sharedStrings.xml` 追加字符串，保持原始共享字符串索引不变。"""

    def __init__(self, xml_bytes: bytes) -> None:
        self.doc = minidom.parseString(xml_bytes)
        self.sst = self.doc.documentElement
        self._existing_sis = _find_direct_children(self.sst, "si")
        self._next_index = len(self._existing_sis)
        self._added_cache: dict[str, int] = {}

        count_attr = self.sst.getAttribute("count")
        self._total_count = int(count_attr) if count_attr.isdigit() else self._next_index

    def add(self, text: str) -> int:
        safe = _sanitize_xml_text(text)
        if safe in self._added_cache:
            self._total_count += 1
            return self._added_cache[safe]

        idx = self._next_index
        si = self.doc.createElement("si")
        t_el = self.doc.createElement("t")
        _set_text_element_content(self.doc, t_el, safe)
        si.appendChild(t_el)
        self.sst.appendChild(si)

        self._added_cache[safe] = idx
        self._next_index += 1
        self._total_count += 1
        return idx

    def to_bytes(self) -> bytes:
        self.sst.setAttribute("count", str(self._total_count))
        self.sst.setAttribute("uniqueCount", str(self._next_index))
        return self.doc.toxml(encoding="utf-8")


def _build_cell_element(
    doc: minidom.Document,
    cell_ref: str,
    text: str,
    *,
    style_id: str | None = None,
    sst_writer: _SharedStringWriter | None = None,
) -> minidom.Element:
    cell = doc.createElement("c")
    cell.setAttribute("r", cell_ref)
    if style_id:
        cell.setAttribute("s", style_id)

    if sst_writer is not None:
        sst_idx = sst_writer.add(text)
        cell.setAttribute("t", "s")
        v_el = doc.createElement("v")
        v_el.appendChild(doc.createTextNode(str(sst_idx)))
        cell.appendChild(v_el)
    else:
        cell.setAttribute("t", "inlineStr")
        is_el = doc.createElement("is")
        t_el = doc.createElement("t")
        _set_text_element_content(doc, t_el, text)
        is_el.appendChild(t_el)
        cell.appendChild(is_el)
    return cell


def _upsert_row_cell(
    row_el: minidom.Element,
    target_col: int,
    new_cell: minidom.Element,
) -> None:
    existing_cells = _find_direct_children(row_el, "c")
    inserted = False
    for existing in existing_cells:
        parsed = _parse_cell_ref(existing.getAttribute("r"))
        if parsed is None:
            continue
        col_idx, _ = parsed
        if col_idx == target_col:
            row_el.replaceChild(new_cell, existing)
            inserted = True
            break
        if col_idx > target_col:
            row_el.insertBefore(new_cell, existing)
            inserted = True
            break
    if not inserted:
        row_el.appendChild(new_cell)

    spans = row_el.getAttribute("spans")
    if spans and ":" in spans:
        parts = spans.split(":", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            start_col = int(parts[0])
            end_col = max(int(parts[1]), target_col)
            row_el.setAttribute("spans", f"{start_col}:{end_col}")


def _update_worksheet_dimension(
    ws_root: minidom.Element,
    target_col: int,
    max_row: int,
) -> None:
    dims = _find_direct_children(ws_root, "dimension")
    if not dims:
        return
    dim_el = dims[0]
    ref = dim_el.getAttribute("ref")
    match = _DIM_REF_RE.match(ref.strip())
    if not match:
        return
    start_col_letter = match.group(1)
    start_row = int(match.group(2))
    end_col_idx = column_letter_to_index(match.group(3) or start_col_letter)
    end_row = int(match.group(4) or start_row)

    new_end_col = column_index_to_letter(max(end_col_idx, target_col))
    new_end_row = max(end_row, max_row)
    dim_el.setAttribute("ref", f"{start_col_letter}{start_row}:{new_end_col}{new_end_row}")


def _ensure_column_width(
    doc: minidom.Document,
    ws_root: minidom.Element,
    sheet_data_el: minidom.Element,
    target_col: int,
    width: float = 48.0,
) -> None:
    cols_list = _find_direct_children(ws_root, "cols")
    if cols_list:
        cols_el = cols_list[0]
        for col_el in _find_direct_children(cols_el, "col"):
            c_min = col_el.getAttribute("min")
            c_max = col_el.getAttribute("max")
            if c_min.isdigit() and c_max.isdigit():
                if int(c_min) <= target_col <= int(c_max):
                    return
    else:
        cols_el = doc.createElement("cols")
        ws_root.insertBefore(cols_el, sheet_data_el)

    new_col = doc.createElement("col")
    new_col.setAttribute("min", str(target_col))
    new_col.setAttribute("max", str(target_col))
    new_col.setAttribute("width", str(width))
    new_col.setAttribute("customWidth", "1")
    cols_el.appendChild(new_col)


def write_xlsx_with_added_columns(
    input_path: str | Path,
    output_path: str | Path,
    columns: Sequence[tuple[str, dict[int, str], float]],
    *,
    sheet: str | int | None = None,
    header_row: int = 1,
    overwrite_existing_column: bool = True,
) -> tuple[str, list[tuple[int, str]]]:
    """在原 `.xlsx` 工作表末尾一次性新增（或更新同名）多列并写出到 `output_path`。

    参数 ``columns`` 每项为 ``(column_header, row_values, column_width)``。
    返回 ``(sheet_name, [(col_index, col_letter), ...])``。
    """
    if not columns:
        raise ValueError("columns 不能为空")

    src = Path(input_path)
    dst = Path(output_path)

    with zipfile.ZipFile(src, "r") as zf:
        sheets = _resolve_workbook_sheets(zf)
        sheet_name, sheet_path = _select_sheet(sheets, sheet)
        if sheet_path not in zf.namelist():
            raise ValueError(f"工作表 XML 缺失: {sheet_path}")

        entries: list[tuple[zipfile.ZipInfo, bytes]] = [
            (info, zf.read(info.filename)) for info in zf.infolist()
        ]
        shared_strings_raw = (
            zf.read("xl/sharedStrings.xml")
            if "xl/sharedStrings.xml" in zf.namelist()
            else None
        )
        shared_strings = _read_shared_strings(zf)

    ws_bytes = next(data for info, data in entries if info.filename == sheet_path)
    ws_doc = minidom.parseString(ws_bytes)
    ws_root = ws_doc.documentElement
    sheet_data_list = _find_direct_children(ws_root, "sheetData")
    if not sheet_data_list:
        raise ValueError(f"工作表 {sheet_name} 缺少 sheetData 节点")
    sheet_data_el = sheet_data_list[0]

    row_elements = _find_direct_children(sheet_data_el, "row")
    row_map: dict[int, minidom.Element] = {}
    max_col = 0
    max_row = header_row
    header_style_id: str | None = None

    # 扫描表头与现有数据行，定位最后一列、表头样式及可能已存在的同名列
    ws_et_root = ET.fromstring(ws_bytes)
    header_texts: dict[int, str] = {}
    for row_et in ws_et_root.findall(f".//{{{_MAIN_NS}}}sheetData/{{{_MAIN_NS}}}row"):
        r_attr = row_et.attrib.get("r")
        if not r_attr or not r_attr.isdigit():
            continue
        r_num = int(r_attr)
        max_row = max(max_row, r_num)
        for c_et in row_et.findall(f"{{{_MAIN_NS}}}c"):
            parsed = _parse_cell_ref(c_et.attrib.get("r", ""))
            if parsed is None:
                continue
            col_idx, _ = parsed
            max_col = max(max_col, col_idx)
            if r_num == header_row:
                header_texts[col_idx] = _extract_cell_text(c_et, shared_strings).strip()

    for row_el in row_elements:
        r_attr = row_el.getAttribute("r")
        if r_attr.isdigit():
            r_num = int(r_attr)
            row_map[r_num] = row_el
            if r_num == header_row:
                for c_el in _find_direct_children(row_el, "c"):
                    style_val = c_el.getAttribute("s")
                    if style_val:
                        header_style_id = style_val

    sst_writer = _SharedStringWriter(shared_strings_raw) if shared_strings_raw is not None else None

    header_row_el = row_map.get(header_row)
    if header_row_el is None:
        header_row_el = ws_doc.createElement("row")
        header_row_el.setAttribute("r", str(header_row))
        sheet_data_el.insertBefore(header_row_el, sheet_data_el.firstChild)
        row_map[header_row] = header_row_el

    written_columns: list[tuple[int, str]] = []
    highest_col = max_col

    for column_header, row_values, column_width in columns:
        target_header_norm = column_header.strip().lower()
        existing_target_col: int | None = None
        if overwrite_existing_column:
            for col_idx, text in sorted(header_texts.items()):
                if text.lower() == target_header_norm:
                    existing_target_col = col_idx
                    break

        if existing_target_col is not None:
            target_col = existing_target_col
        else:
            highest_col += 1
            target_col = highest_col
        header_texts[target_col] = column_header.strip()
        highest_col = max(highest_col, target_col)
        target_letter = column_index_to_letter(target_col)
        written_columns.append((target_col, target_letter))

        # 写入表头单元格
        header_cell = _build_cell_element(
            ws_doc,
            f"{target_letter}{header_row}",
            column_header,
            style_id=header_style_id,
            sst_writer=sst_writer,
        )
        _upsert_row_cell(header_row_el, target_col, header_cell)

        # 写入各数据行的值
        for row_num, val in sorted(row_values.items()):
            max_row = max(max_row, row_num)
            row_el = row_map.get(row_num)
            if row_el is None:
                row_el = ws_doc.createElement("row")
                row_el.setAttribute("r", str(row_num))
                sheet_data_el.appendChild(row_el)
                row_map[row_num] = row_el
            cell = _build_cell_element(
                ws_doc,
                f"{target_letter}{row_num}",
                val,
                sst_writer=sst_writer,
            )
            _upsert_row_cell(row_el, target_col, cell)

        _ensure_column_width(ws_doc, ws_root, sheet_data_el, target_col, width=column_width)

    _update_worksheet_dimension(ws_root, highest_col, max_row)

    updated_ws_bytes = ws_doc.toxml(encoding="utf-8")
    updated_sst_bytes = sst_writer.to_bytes() if sst_writer is not None else None

    dst.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in entries:
            out_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            out_info.compress_type = info.compress_type
            out_info.external_attr = info.external_attr
            if info.filename == sheet_path:
                zout.writestr(out_info, updated_ws_bytes)
            elif info.filename == "xl/sharedStrings.xml" and updated_sst_bytes is not None:
                zout.writestr(out_info, updated_sst_bytes)
            else:
                zout.writestr(out_info, data)

    # 原子替换，支持输入与输出路径相同（原地更新）
    fd, tmp_name = tempfile.mkstemp(prefix=".curio_xlsx_", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as tmp_fp:
            tmp_fp.write(buffer.getvalue())
        os.replace(tmp_name, dst)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return sheet_name, written_columns


def create_xlsx(
    path: str | Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    sheet_name: str = "Sheet1",
) -> Path:
    """用纯 Python 创建一个标准的 `.xlsx` 工作簿（支持测试及导出场景）。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    max_col = max(
        [len(headers), *(len(r) for r in rows)],
        default=1,
    )
    max_row = 1 + len(rows)
    dim_ref = f"A1:{column_index_to_letter(max_col)}{max_row}"

    def _escape(val: Any) -> str:
        text = _sanitize_xml_text("" if val is None else str(val))
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    def _make_row_xml(row_idx: int, values: Sequence[Any]) -> str:
        cells: list[str] = []
        for col_idx, raw in enumerate(values, start=1):
            ref = f"{column_index_to_letter(col_idx)}{row_idx}"
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                cells.append(f'<c r="{ref}"><v>{raw}</v></c>')
            else:
                text = _escape(raw)
                space = ' xml:space="preserve"' if (text and (text[0].isspace() or text[-1].isspace())) else ""
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t{space}>{text}</t></is></c>')
        return f'<row r="{row_idx}">{"".join(cells)}</row>'

    row_xmls = [_make_row_xml(1, headers)]
    for idx, row in enumerate(rows, start=2):
        row_xmls.append(_make_row_xml(idx, row))

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{_escape(sheet_name)}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="{dim_ref}"/>'
        f'<sheetData>{"".join(row_xmls)}</sheetData>'
        "</worksheet>"
    )

    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        zout.writestr("[Content_Types].xml", content_types.encode("utf-8"))
        zout.writestr("_rels/.rels", root_rels.encode("utf-8"))
        zout.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zout.writestr("xl/_rels/workbook.xml.rels", workbook_rels.encode("utf-8"))
        zout.writestr("xl/worksheets/sheet1.xml", sheet_xml.encode("utf-8"))
    return dst


# ============================================================================
# 图书馆编目线索解析：语种检测、馆藏地、索书号（DDC / 中图法 CLC / 校本前缀）
# ============================================================================


def detect_book_language(title: str, author: str = "", sublocation: str = "") -> str:
    """根据题名、作者与馆藏地自动推断图书语种。"""
    cjk_count = len(_CJK_RE.findall(title))
    latin_count = len(_LATIN_RE.findall(title))
    if cjk_count > 0 and latin_count > 0 and latin_count >= cjk_count * 2 and cjk_count >= 3:
        return "中英双语"
    if cjk_count > 0:
        return "中文简体"
    if latin_count > 0:
        return "英文原版"
    if _CJK_RE.search(author) or _CJK_RE.search(sublocation):
        return "中文简体"
    return "英文原版"


def parse_sublocation_cues(sublocation: str) -> list[str]:
    """根据馆藏地（如 `中学书库`、`Secondary Library`、`Primary Library`）推断适读学段。"""
    raw = sublocation.strip()
    if not raw:
        return []
    low = raw.lower()
    levels: list[str] = []

    def _add(*items: str) -> None:
        for item in items:
            if item not in levels:
                levels.append(item)

    if any(k in low for k in ("早教", "幼儿", "early years", "kindergarten", "ey ")) or low in ("kg", "ey"):
        _add("KG")
    if any(k in low for k in ("小学", "primary", "elementary", "pyp")):
        _add("G1-G2", "G3-G5")
    if any(k in low for k in ("初中", "middle", "myp")):
        _add("G6-G8")
    if any(k in low for k in ("中学", "secondary")):
        _add("G6-G8", "G9-G10")
    if any(k in low for k in ("高中", "high school", "senior", "dp")):
        _add("G9-G10", "G11-G12")
    return levels


def parse_call_number_cues(call_number: str) -> CallNumberCues:
    """解析索书号中的学段前缀、杜威十进制（DDC）及中图法（CLC）正交主题线索。"""
    raw = call_number.strip()
    if not raw:
        return CallNumberCues()

    upper = raw.upper()
    tokens = upper.split()
    prefix = tokens[0] if tokens else ""

    level_prefixes: dict[str, tuple[str, ...]] = {
        "DP": ("G11-G12",),
        "IBDP": ("G11-G12",),
        "MYP": ("G6-G8", "G9-G10"),
        "PYP": ("G1-G2", "G3-G5"),
        "KG": ("KG",),
        "EY": ("KG",),
        "YA": ("G9-G10", "G11-G12"),
        "J": ("G3-G5", "G6-G8"),
        "JUV": ("G3-G5", "G6-G8"),
    }
    interest_levels = list(level_prefixes.get(prefix, ()))
    tags: list[str] = []
    fiction_type: str | None = None
    book_format: str | None = None
    hint: str | None = None

    if prefix in ("F", "FIC", "FICTION"):
        fiction_type = "虚构"
        book_format = "纯文字小说"
        hint = "虚构小说"
    elif prefix in ("GN", "GRAPHIC"):
        book_format = "图像小说/漫画"
        hint = "图像小说/漫画"
    elif prefix in ("E", "PB", "PIC", "EASY"):
        book_format = "图画书"
        for lvl in ("KG", "G1-G2"):
            if lvl not in interest_levels:
                interest_levels.append(lvl)
    elif prefix in ("B", "BIO", "BIOGRAPHY") and len(tokens) > 1:
        fiction_type = "非虚构"
        tags.append("传记")
        hint = "传记"

    # 中图法（CLC）：如 B82-49/4, O1-49/64, I216.2/6, K296.3/1:2, TP18/3
    clc_match = _CLC_RE.match(prefix)
    if clc_match:
        letter, num = clc_match.group(1), clc_match.group(2)
        code = f"{letter}{num}"
        if letter == "B":
            fiction_type = fiction_type or "非虚构"
            if num.startswith("82"):
                tags.extend(("哲学", "伦理"))
            elif num.startswith("84"):
                tags.append("心理学")
            else:
                tags.append("哲学")
        elif letter in ("C", "D"):
            fiction_type = fiction_type or "非虚构"
            tags.append("政治" if letter == "D" else "社会")
        elif letter == "F":
            fiction_type = fiction_type or "非虚构"
            tags.append("经济")
        elif letter == "G" and num.startswith("8"):
            fiction_type = fiction_type or "非虚构"
            tags.append("运动")
        elif letter == "I":
            tags.append("经典文学")
            if num.startswith(("22", "23")):
                book_format = book_format or "诗歌/戏剧集"
        elif letter == "J":
            fiction_type = fiction_type or "非虚构"
            tags.append("艺术")
            if num.startswith("2"):
                book_format = book_format or "图像小说/漫画"
        elif letter == "K":
            fiction_type = fiction_type or "非虚构"
            if num.startswith("8"):
                tags.append("传记")
            elif num.startswith(("29", "9")):
                tags.append("地域文化")
            else:
                tags.append("历史")
        elif letter == "N":
            fiction_type = fiction_type or "非虚构"
            book_format = book_format or "科普百科图鉴"
            tags.append("科普")
        elif letter == "O":
            fiction_type = fiction_type or "非虚构"
            if num.startswith("1"):
                tags.append("数学")
            elif num.startswith(("3", "4")):
                tags.append("物理")
            elif num.startswith("6"):
                tags.append("化学")
        elif letter == "P":
            fiction_type = fiction_type or "非虚构"
            tags.append("天文" if num.startswith("1") else "地理")
        elif letter in ("Q", "S", "X"):
            fiction_type = fiction_type or "非虚构"
            tags.append("生物" if letter == "Q" else "生态")
        elif letter == "R":
            fiction_type = fiction_type or "非虚构"
            tags.append("健康")
        elif letter == "TP":
            fiction_type = fiction_type or "非虚构"
            tags.append("计算机")
            if num.startswith("18"):
                tags.append("人工智能")
        elif letter.startswith("T"):
            fiction_type = fiction_type or "非虚构"
            tags.append("工程")

        if tags:
            hint = f"CLC {code} {'/'.join(tags)}"
        return CallNumberCues(
            interest_levels=tuple(interest_levels),
            fiction_type=fiction_type,
            book_format=book_format,
            classification_hint=hint,
            tags=tuple(dict.fromkeys(tags)),
        )

    # 杜威十进制（DDC）：如 006.3 MCP, OBI 330 HAR, DP 320.94 WRI, 741.5 USC
    ddc_match = _DDC_RE.search(upper)
    if ddc_match:
        ddc_int = int(ddc_match.group(1))
        ddc_dec = ddc_match.group(2) or ""
        ddc_full = f"{ddc_match.group(1)}.{ddc_dec}" if ddc_dec else ddc_match.group(1)

        if 4 <= ddc_int <= 6:
            fiction_type = fiction_type or "非虚构"
            tags.append("计算机")
            if ddc_full.startswith("006.3"):
                tags.append("人工智能")
        elif 170 <= ddc_int <= 179:
            fiction_type = fiction_type or "非虚构"
            tags.extend(("哲学", "伦理"))
        elif 100 <= ddc_int <= 149 or 160 <= ddc_int <= 299:
            fiction_type = fiction_type or "非虚构"
            tags.append("哲学")
        elif 150 <= ddc_int <= 159:
            fiction_type = fiction_type or "非虚构"
            tags.append("心理学")
        elif 320 <= ddc_int <= 329:
            fiction_type = fiction_type or "非虚构"
            tags.append("政治")
        elif 300 <= ddc_int <= 319 or 340 <= ddc_int <= 369:
            fiction_type = fiction_type or "非虚构"
            tags.append("社会")
        elif 330 <= ddc_int <= 339 or 380 <= ddc_int <= 389:
            fiction_type = fiction_type or "非虚构"
            tags.append("经济")
        elif 650 <= ddc_int <= 659:
            fiction_type = fiction_type or "非虚构"
            tags.append("商业")
        elif ddc_int == 398:
            fiction_type = fiction_type or "虚构"
            tags.append("民间传说")
        elif 500 <= ddc_int <= 509:
            fiction_type = fiction_type or "非虚构"
            book_format = book_format or "科普百科图鉴"
            tags.append("科普")
        elif 510 <= ddc_int <= 519:
            fiction_type = fiction_type or "非虚构"
            tags.append("数学")
        elif 520 <= ddc_int <= 529:
            fiction_type = fiction_type or "非虚构"
            tags.append("天文")
        elif 530 <= ddc_int <= 539:
            fiction_type = fiction_type or "非虚构"
            tags.append("物理")
        elif 540 <= ddc_int <= 549:
            fiction_type = fiction_type or "非虚构"
            tags.append("化学")
        elif 550 <= ddc_int <= 559:
            fiction_type = fiction_type or "非虚构"
            tags.append("地理")
        elif 560 <= ddc_int <= 599:
            fiction_type = fiction_type or "非虚构"
            tags.append("生物")
        elif 600 <= ddc_int <= 609 or 620 <= ddc_int <= 629:
            fiction_type = fiction_type or "非虚构"
            tags.append("工程")
        elif 610 <= ddc_int <= 619:
            fiction_type = fiction_type or "非虚构"
            tags.append("健康")
        elif 700 <= ddc_int <= 792:
            fiction_type = fiction_type or "非虚构"
            tags.append("艺术")
            if ddc_full.startswith("741.5"):
                book_format = book_format or "图像小说/漫画"
        elif 793 <= ddc_int <= 799:
            fiction_type = fiction_type or "非虚构"
            tags.append("运动")
        elif 800 <= ddc_int <= 899:
            tags.append("经典文学")
            if ddc_int in (811, 821, 831, 841):
                book_format = book_format or "诗歌/戏剧集"
        elif 910 <= ddc_int <= 919:
            fiction_type = fiction_type or "非虚构"
            tags.append("地理")
        elif 920 <= ddc_int <= 929:
            fiction_type = fiction_type or "非虚构"
            tags.append("传记")
        elif 900 <= ddc_int <= 909 or 930 <= ddc_int <= 999:
            fiction_type = fiction_type or "非虚构"
            tags.append("历史")

        if tags:
            hint = f"DDC {ddc_full} {'/'.join(tags)}"
    elif prefix in ("DP", "IBDP") and len(tokens) >= 2:
        fiction_type = fiction_type or "虚构"
        tags.append("经典文学")
        hint = "DP 经典文学"

    return CallNumberCues(
        interest_levels=tuple(interest_levels),
        fiction_type=fiction_type,
        book_format=book_format,
        classification_hint=hint,
        tags=tuple(dict.fromkeys(tags)),
    )


# ============================================================================
# Excel 行 -> Book 模型 -> 自动打标 -> 格式化标签列
# ============================================================================


def _resolve_column_mapping(headers: dict[int, str]) -> dict[str, int]:
    """根据表头自动识别书名、作者、简介、索书号、馆藏地等关键列索引。"""
    alias_lookup: dict[str, str] = {}
    for field_name, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            alias_lookup[_normalize_header_key(alias)] = field_name

    mapping: dict[str, int] = {}
    for col_idx, raw_header in sorted(headers.items()):
        key = _normalize_header_key(raw_header)
        if not key:
            continue
        matched = alias_lookup.get(key)
        if matched and matched not in mapping:
            mapping[matched] = col_idx
    return mapping


def _parse_optional_int(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)
    try:
        val = float(cleaned)
        return int(val) if val.is_integer() else None
    except ValueError:
        match = _YEAR_RE.search(cleaned)
        return int(match.group(1)) if match else None


def _split_multi_values(raw: str) -> list[str]:
    if not raw.strip():
        return []
    return [
        item.strip()
        for item in re.split(r"[,，;；|/]+", raw)
        if item.strip()
    ]


def _format_tags_for_cell(
    book: Book,
    tags: Sequence[str],
    *,
    language: str,
    tag_format: str,
    separator: str,
) -> str:
    def render(tag: str) -> str:
        if language == "both":
            return format_bilingual_tag(tag)
        zh, en = split_tag_languages(tag)
        return zh if language == "zh" else en

    if tag_format == "junior":
        badges = format_junior_badges(book)
        if language == "en":
            # 徽章的图标在中文短语前，英文列也保留相同的图标。
            return separator.join(f"{badge.split()[0]} {render(badge)}" for badge in badges)
        return separator.join(map(render, badges))
    if tag_format == "grouped":
        sections = (
            ("适读", "Audience", book.readability.interest_levels),
            (
                "护栏", "Advisory",
                [book.readability.content_advisory]
                if book.readability.content_advisory != "全龄安全"
                else [],
            ),
            (
                "题材", "Subjects",
                [
                    *([book.subjects.fiction_type] if book.subjects.fiction_type else []),
                    *book.subjects.genres,
                    *book.subjects.micro_topics,
                ],
            ),
            (
                "IB", "IB",
                [
                    *book.ib.pyp_themes,
                    *book.ib.myp_global_contexts,
                    *book.ib.dp_subjects,
                    *book.ib.tok_connections,
                    *book.ib.learner_profile,
                    *book.ib.cultural_perspectives,
                ],
            ),
            ("体验", "Experience", [*book.experience.moods, *book.experience.pacing_styles]),
            ("场景", "Context", [*book.operations.scenarios, *book.operations.awards]),
        )
        groups = []
        for zh_label, en_label, items in sections:
            values = "/".join(filter(None, map(render, dict.fromkeys(items))))
            if values:
                label = en_label if language == "en" else zh_label
                groups.append(f"{label}:{values}")
        if groups:
            return " | ".join(groups)
    return separator.join(filter(None, map(render, tags)))


_TaggedRow = tuple[Book, dict[str, float], ExcelBookTagEntry]


def _tag_single_row(
    row: ExcelRow,
    col_map: dict[str, int],
    tagger: BookTagger,
    corpus: list[Book] | None,
    *,
    max_tags: int,
    min_score: float,
    metadata_fetcher: BookMetadataHarness | BookMetadataFetcher,
    require_online_description: bool = False,
    include_ib_mapping: bool = False,
) -> _TaggedRow | None:
    def _cell(field_name: str) -> str:
        col_idx = col_map.get(field_name)
        return row.cells.get(col_idx, "").strip() if col_idx is not None else ""

    title = _cell("title")
    subtitle = _cell("subtitle")
    if subtitle and subtitle.lower() not in title.lower():
        title = f"{title}: {subtitle}" if title else subtitle

    author = _cell("author")
    existing_zh = _cell("description_zh")
    existing_en = _cell("description_en")
    reference_description = _cell("description") or existing_zh or existing_en
    isbn = _cell("isbn") or None
    call_number = _cell("call_number")
    sublocation = _cell("sublocation")
    barcode = _cell("barcode")
    raw_language = _cell("language")
    lexile = _cell("lexile") or None
    pages = _parse_optional_int(_cell("pages"))
    year = _parse_optional_int(_cell("year"))
    raw_interest = _cell("interest")
    raw_advisory = _cell("advisory")
    raw_existing_tags = _cell("existing_tags")

    if not any((title, author, reference_description, call_number, isbn)):
        return None

    description = reference_description
    description_source: str | None = None
    diagnostic_summary = ""
    trace: HarnessLookupTrace | None = None
    if isinstance(metadata_fetcher, BookMetadataHarness):
        trace = metadata_fetcher.lookup_with_trace(title=title, author=author, isbn=isbn)
        enriched = trace.metadata
        diagnostic_summary = trace.failure_summary()
    else:
        enriched = metadata_fetcher.fetch(title=title, author=author, isbn=isbn)

    if enriched is not None:
        description = enriched.description
        description_source = enriched.source
        if pages is None and enriched.page_count:
            pages = enriched.page_count
        if year is None and enriched.published_year:
            year = enriched.published_year
    elif require_online_description:
        raise LookupError(
            f"第 {row.row_number} 行《{title or '(未命名图书)'}》（ISBN: {isbn or '无'}）"
            "未能从线上图书数据库获取到有效简介。"
        )

    language = (
        tagger.normalize_tag(raw_language)
        if raw_language
        else detect_book_language(title, author, sublocation)
    )

    explicit_levels = list(
        dict.fromkeys(
            lvl
            for item in _split_multi_values(raw_interest)
            if (lvl := normalize_interest_level(item))
        )
    )

    call_cues = parse_call_number_cues(call_number)
    subloc_levels = parse_sublocation_cues(sublocation)
    interest_levels = explicit_levels or list(call_cues.interest_levels) or subloc_levels
    advisory = tagger.normalize_tag(raw_advisory) if raw_advisory else "全龄安全"

    book = Book(
        id=barcode or f"excel_row_{row.row_number}",
        title=title or "(未命名图书)",
        author=author or "未知作者",
        description=description,
        year=year,
        language=language,
        isbn=isbn,
        readability=ReadabilityProfile(
            interest_levels=list(interest_levels),
            lexile=lexile,
            content_advisory=advisory,
        ),
        format_info=FormatEffortProfile(
            book_format=call_cues.book_format or "纯文字小说",
            page_count=pages,
        ),
        subjects=SubjectTopicProfile(
            fiction_type=call_cues.fiction_type,
        ),
    )

    if raw_existing_tags:
        tagger.add_tags(book, _split_multi_values(raw_existing_tags))

    # LLM 模式下分类号仅作提示传入 prompt，不预先占坑；离线模式或无有效结果时作为兜底
    if not tagger.uses_llm and call_cues.tags:
        tagger.add_tags(book, call_cues.tags)

    suggestions = tagger.auto_tag_book(
        book,
        corpus=corpus,
        max_tags=max_tags,
        min_score=min_score,
        classification_hint=call_cues.classification_hint if tagger.uses_llm else None,
        include_ib=include_ib_mapping,
        bilingual_descriptions=True,
    )
    description_zh, description_en = tagger.last_descriptions
    if not (description_zh or description_en):
        # 无模型或模型拒答时只保留真实原文，不将同一段文字冒充两种语言。
        description_zh, description_en = existing_zh, existing_en
        if description and description not in (existing_zh, existing_en):
            if _CJK_RE.search(description):
                description_zh = description
            elif _LATIN_RE.search(description):
                description_en = description
    enrichment_usage = trace.usage if trace is not None else TokenUsage()
    tagging_usage = tagger.last_usage
    combined_usage = enrichment_usage + tagging_usage
    if tagger.uses_llm and not book.keyword_tags() and call_cues.tags:
        tagger.add_tags(book, call_cues.tags)

    open_scores = {
        strip_bilingual_suffix(s.tag).lower(): s.score
        for s in suggestions
        if s.subdimension == "micro_topics"
    }
    needs_review = any(s.needs_review for s in suggestions)
    reading_grades = tuple(book.readability.reading_grades)
    ib_tags = tuple(format_bilingual_tag(t) for t in book.ib_mapping_tags()) if include_ib_mapping else ()

    audit_record: dict[str, Any] | None = None
    if trace is not None:
        audit_record = {
            "row_number": row.row_number,
            "title": book.title,
            "author": book.author,
            "isbn": isbn,
            "tags": [],
            "reading_grades": list(reading_grades),
            "needs_review": needs_review,
            **trace.to_audit_dict(),
            "usage": combined_usage.to_dict(),
            "enrichment_usage": enrichment_usage.to_dict(),
            "tagging_usage": tagging_usage.to_dict(),
        }

    placeholder = ExcelBookTagEntry(
        row_number=row.row_number,
        title=book.title,
        author=book.author,
        tags=(),
        formatted_tags="",
        reading_grades=reading_grades,
        needs_review=needs_review,
        description=description,
        description_zh=description_zh,
        description_en=description_en,
        description_source=description_source,
        online_lookup_attempted=True,
        diagnostic_summary=diagnostic_summary,
        audit_record=audit_record,
        ib_tags=ib_tags,
        enrichment_usage=enrichment_usage,
        tagging_usage=tagging_usage,
    )
    return book, open_scores, placeholder


def _finalize_batch_entries(
    raw_items: list[_TaggedRow],
    tagger: BookTagger,
    *,
    max_tags: int,
    tag_format: str,
    separator: str,
) -> list[ExcelBookTagEntry]:
    """语料级轻量后处理：剔除批量中低置信度的孤立开放词，折叠冗余并格式化双语关键词列。"""
    controlled_set = set(ALL_GENRES)
    open_freq: dict[str, int] = {}
    for book, _, _ in raw_items:
        for topic in book.subjects.micro_topics:
            key = strip_bilingual_suffix(topic).lower()
            open_freq[key] = open_freq.get(key, 0) + 1

    multi_row = len(raw_items) >= 2
    finalized: list[ExcelBookTagEntry] = []
    for book, open_scores, stub in raw_items:
        has_controlled = any(g in controlled_set for g in book.subjects.genres)
        if multi_row and has_controlled and book.subjects.micro_topics:
            kept_topics: list[str] = []
            for topic in book.subjects.micro_topics:
                base = strip_bilingual_suffix(topic)
                key = base.lower()
                score = open_scores.get(key, 1.0)
                if open_freq.get(key, 0) == 1 and base not in TAG_EN and score < 0.85:
                    continue
                kept_topics.append(topic)
            book.subjects.micro_topics = kept_topics

        tag_limit = min(max(max_tags, 1), MAX_BOOK_TAGS)
        raw_keywords = tagger.fold_tags(book.keyword_tags(), max_tags=tag_limit)
        if not raw_keywords and book.subjects.fiction_type:
            raw_keywords = [book.subjects.fiction_type]
        keywords = raw_keywords[:tag_limit]
        capped_tags = tuple(format_bilingual_tag(t) for t in keywords)

        def formatted(language: str) -> str:
            return _format_tags_for_cell(
                book, keywords, language=language, tag_format=tag_format, separator=separator
            )

        audit_record = (
            {**stub.audit_record, "tags": list(capped_tags)}
            if stub.audit_record is not None
            else None
        )
        finalized.append(
            replace(
                stub,
                tags=capped_tags,
                formatted_tags=formatted("both"),
                formatted_tags_zh=formatted("zh"),
                formatted_tags_en=formatted("en"),
                audit_record=audit_record,
            )
        )
    return finalized


def tag_excel_books(
    input_path: str | Path | None = None,
    output_path: str | Path | None = None,
    *,
    sheet: str | int | None = None,
    tag_column: str = "中文标签",
    tag_column_en: str = "英文标签",
    grade_column: str = "适合阅读年级",
    separator: str = ", ",
    tag_format: str = "flat",
    max_tags: int = 5,
    min_score: float = 0.25,
    corpus: list[Book] | None = None,
    tagger: BookTagger | None = None,
    header_row: int = 1,
    overwrite_existing_column: bool = True,
    fetch_description: bool = True,
    metadata_fetcher: BookMetadataHarness | BookMetadataFetcher | None = None,
    agent_model: Any = None,
    reasoning_effort: str | None = None,
    enable_web_research: bool | None = None,
    cache_db: str | Path | None = DEFAULT_CACHE_DB_PATH,
    google_api_key: str | None = None,
    write_description_column: str | bool = False,
    require_online_description: bool = False,
    include_ib_mapping: bool = False,
    ib_column: str = "IB课程映射",
    audit_log_path: str | Path | None = None,
    workers: int = DEFAULT_EXCEL_WORKERS,
) -> ExcelTaggingResult:
    """并发检索简介并打标，按原行序回写。外部注入的客户端或模型实例仅在调用线程使用。"""
    if workers < 1:
        raise ValueError("workers 必须为正整数。")
    if not fetch_description:
        raise ValueError("程序已设置为强制通过线上数据库访问书籍简介，不允许关闭 fetch_description。")

    src = find_reference_excel(DEFAULT_DATA_DIR) if input_path is None else Path(input_path)
    dst = (
        src.with_name(f"{src.stem}_tagged{src.suffix or '.xlsx'}")
        if output_path is None
        else Path(output_path)
    )

    if tag_format not in ("flat", "grouped", "junior"):
        raise ValueError(f"不支持的 tag_format: {tag_format!r}（可选: flat / grouped / junior）")

    desc_col_header = (
        write_description_column.strip() or None
        if isinstance(write_description_column, str)
        else ("内容简介" if write_description_column else None)
    )
    headers = ["中文简介", "英文简介", tag_column, tag_column_en, grade_column]
    if desc_col_header:
        headers.append(desc_col_header)
    if include_ib_mapping:
        headers.append(ib_column)
    normalized = {h.strip().lower() for h in headers}
    if "" in normalized or len(normalized) != len(headers):
        raise ValueError("输出列名不能为空或重复，请为简介、标签、年级和 IB 映射指定不同的列名。")

    sheet_data = read_xlsx(src, sheet=sheet, header_row=header_row)
    col_map = _resolve_column_mapping(sheet_data.headers)
    if "title" not in col_map and not col_map:
        raise ValueError(
            f"未能从工作表 {sheet_data.sheet_name!r} 第 {header_row} 行表头识别到书籍信息列，"
            f"当前表头: {sheet_data.header_list}"
        )

    # 自定义客户端可能绑定线程或事件循环；内存 SQLite 也必须复用同一连接。
    if (
        tagger is not None
        or metadata_fetcher is not None
        or str(cache_db) == ":memory:"
        or (agent_model is not None and not isinstance(agent_model, str))
    ):
        workers = 1
    workers = min(workers, max(1, len(sheet_data.rows)))
    pacer = HostRequestPacer()
    pending = iter(enumerate(sheet_data.rows))
    pending_lock = Lock()
    stop = Event()
    results: list[_TaggedRow | None] = [None] * len(sheet_data.rows)

    def process_rows() -> None:
        # 每个线程复用自己的 Agent、用量/审计状态和 SQLite 连接，只共享站点限速器。
        with ExitStack() as stack:
            runner = stack.enter_context(asyncio.Runner()) if workers > 1 else None
            active_tagger = tagger or BookTagger(
                model=agent_model or ("auto" if metadata_fetcher is None else None),
                reasoning_effort=reasoning_effort,
            )
            active_fetcher = metadata_fetcher
            if active_fetcher is None:
                active_fetcher = stack.enter_context(
                    BookMetadataHarness(
                        model=agent_model,
                        reasoning_effort=reasoning_effort,
                        enable_web_research=enable_web_research,
                        cache_db=cache_db,
                        google_api_key=google_api_key,
                        request_pacer=pacer,
                    )
                )
                if runner is not None:
                    # run_sync 使用线程当前事件循环；在线程退出前先关闭模型连接池。
                    agents = AsyncExitStack()
                    stack.callback(lambda: runner.run(agents.aclose()))
                    runner.run(agents.enter_async_context(active_fetcher.agent))
                    if active_tagger._agent is not None:
                        runner.run(agents.enter_async_context(active_tagger._agent))

            while not stop.is_set():
                with pending_lock:
                    task = next(pending, None)
                if task is None:
                    return
                index, row = task
                results[index] = _tag_single_row(
                    row=row,
                    col_map=col_map,
                    tagger=active_tagger,
                    corpus=corpus,
                    max_tags=max_tags,
                    min_score=min_score,
                    metadata_fetcher=active_fetcher,
                    require_online_description=require_online_description,
                    include_ib_mapping=include_ib_mapping,
                )

    if workers == 1:
        process_rows()
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process_rows) for _ in range(workers)]
            try:
                for future in as_completed(futures):
                    future.result()
            finally:
                stop.set()

    entries = _finalize_batch_entries(
        [item for item in results if item is not None],
        tagger or BookTagger(),
        max_tags=max_tags,
        tag_format=tag_format,
        separator=separator,
    )
    columns_to_write: list[tuple[str, dict[int, str], float]] = [
        *(
            [(desc_col_header, {e.row_number: e.description for e in entries if e.description}, 60.0)]
            if desc_col_header
            else []
        ),
        ("中文简介", {e.row_number: e.description_zh for e in entries}, 60.0),
        ("英文简介", {e.row_number: e.description_en for e in entries}, 60.0),
        (tag_column, {e.row_number: e.formatted_tags_zh for e in entries}, 48.0),
        (tag_column_en, {e.row_number: e.formatted_tags_en for e in entries}, 48.0),
        (grade_column, {e.row_number: e.formatted_reading_grades for e in entries}, 18.0),
        *(
            [(ib_column, {e.row_number: separator.join(e.ib_tags) for e in entries}, 40.0)]
            if include_ib_mapping
            else []
        ),
    ]

    written_sheet, written_cols = write_xlsx_with_added_columns(
        input_path=src,
        output_path=dst,
        columns=columns_to_write,
        sheet=sheet_data.sheet_name,
        header_row=header_row,
        overwrite_existing_column=overwrite_existing_column,
    )
    written_map = {
        header: col
        for (header, _, _), col in zip(columns_to_write, written_cols, strict=True)
    }
    col_idx, col_letter = written_map[tag_column]
    desc_col_letter = written_map[desc_col_header][1] if desc_col_header else None
    grade_col_letter = written_map[grade_column][1]
    ib_col_letter = written_map[ib_column][1] if include_ib_mapping else None

    enriched_rows = sum(1 for e in entries if e.description_source is not None)
    total_usage = TokenUsage.sum(e.usage for e in entries)

    written_audit_path: Path | None = None
    if audit_log_path is not None:
        written_audit_path = Path(audit_log_path)
        written_audit_path.parent.mkdir(parents=True, exist_ok=True)
        source_counts = dict(Counter(e.description_source or "missed" for e in entries))
        audit_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_path": str(src),
            "output_path": str(dst),
            "sheet_name": written_sheet,
            "summary": {
                "total_rows": len(sheet_data.rows),
                "tagged_rows": len(entries),
                "enriched_rows": enriched_rows,
                "missed_rows": len(entries) - enriched_rows,
                "hit_rate": round(enriched_rows / len(entries), 4) if entries else 0.0,
                "sources": source_counts,
                "usage": total_usage.to_dict(),
            },
            "records": [
                e.audit_record
                if e.audit_record is not None
                else {
                    "row_number": e.row_number,
                    "title": e.title,
                    "author": e.author,
                    "found": e.description_source is not None,
                    "source": e.description_source,
                    "description_length": len(e.description),
                    "tags": list(e.tags),
                    "reading_grades": list(e.reading_grades),
                    "usage": e.usage.to_dict(),
                    "enrichment_usage": e.enrichment_usage.to_dict(),
                    "tagging_usage": e.tagging_usage.to_dict(),
                    "failure_summary": e.diagnostic_summary or None,
                }
                for e in entries
            ],
        }
        written_audit_path.write_text(
            json.dumps(audit_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return ExcelTaggingResult(
        input_path=src,
        output_path=dst,
        sheet_name=written_sheet,
        tag_column=tag_column,
        tag_column_en=tag_column_en,
        column_letter=col_letter,
        column_letter_en=written_map[tag_column_en][1],
        description_zh_column_letter=written_map["中文简介"][1],
        description_en_column_letter=written_map["英文简介"][1],
        column_index=col_idx,
        total_rows=len(sheet_data.rows),
        tagged_rows=len(entries),
        entries=tuple(entries),
        enriched_rows=enriched_rows,
        description_column=desc_col_header,
        description_column_letter=desc_col_letter,
        grade_column=grade_column,
        grade_column_letter=grade_col_letter,
        ib_column=ib_column if include_ib_mapping else None,
        ib_column_letter=ib_col_letter,
        audit_log_path=written_audit_path,
        total_usage=total_usage,
    )
