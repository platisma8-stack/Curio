"""线上公共图书数据库元数据补全模块（多源瀑布流、脏数据清洗、审计追踪与可选缓存）。

实现「编目脏数据清洗 → 按语种路由的多源瀑布流（Waterfall） → ISBN 精确查 + 书名作者模糊兜底 → 结构化 HTTP 审计追踪」：
1. 清洗图书馆 LMS（Destiny / Koha / MARC）导出的 ISBN、题名与著者脏数据；
2. 内置多个中英文公共书目数据源：
   - **中文/双语优先**：豆瓣公开 ISBN 书目页（精确 ISBN 匹配）、百度百科开放词条 API（图书核验）
   - **英文/全球覆盖**：Apple Books / iTunes Search API、Google Books API v1、
     Open Library（支持 Edition -> Work 二次跳转）、Internet Archive ISBN 检索、
     Wikipedia REST + MediaWiki 搜索 API（自动处理消歧页）
3. 预留可插拔的 ``MetadataProvider`` 协议，便于后续接入国图/CALIS SRU 或国内商业 ISBN 接口；
4. 记录每次网络请求的结构化审计事件（``HttpProbeRecord``：数据源、URL、状态码、错误详情与耗时），
   并支持可选 SQLite 缓存、QPS 限流与 429/5xx 指数退避重试。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import html
import json
import os
from pathlib import Path
import re
import sqlite3
from threading import Lock
import time
from typing import Any, Protocol
import urllib.error
import urllib.parse
import urllib.request

from curio.models import Book
from curio.taxonomy import derive_length_bucket

DEFAULT_CACHE_DB_PATH: Path | None = None
DEFAULT_USER_AGENT = "CurioLibraryBot/0.2 (+https://github.com/platisma8-stack/Curio)"
DEFAULT_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
DEFAULT_NEGATIVE_CACHE_TTL_SECONDS = 7 * 24 * 3600
MIN_DESCRIPTION_LENGTH = 15

_ISBN13_TOKEN_RE = re.compile(r"(?<!\d)97[89][-\s]?(?:\d[-\s]?){9}\d(?!\d)")
_ISBN10_TOKEN_RE = re.compile(r"(?<!\d)(?:\d[-\s]?){9}[\dXx](?![\dXx])")
_SCI_NOTATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)[eE]\+?(\d+)\s*$")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NAT_PREFIX_RE = re.compile(r"^\s*[(\[（【][^)\]）】]{1,6}[)\]）】]\s*")
_PAREN_EN_NAME_RE = re.compile(r"[（(]\s*([A-Za-z][A-Za-z\s.\-']{1,60})\s*[)）]")
_BIRTH_DEATH_RE = re.compile(r",?\s*\b\d{4}\s*[-–]\s*(?:\d{4})?\.?$")
_CJK_ROLE_SUFFIX_RE = re.compile(r"\s*(?:等)?(?:编著|主编|编译|原著|撰文|著|编|译|绘)\s*$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_YEAR_RE = re.compile(r"(?<!\d)(1[5-9]\d{2}|20\d{2})(?!\d)")
_TRAILING_VOLUME_RE = re.compile(r"\.\d+$")
_SUBTITLE_SPLIT_RE = re.compile(r"[:：—]|(?:\s+-\s+)")
_PHYSICAL_DESC_RE = re.compile(
    r"^(?:[ivxlcdm]+,\s*)?\d+\s*(?:pages?|p\.|seiten|leaves)\b",
    re.IGNORECASE,
)

_WIKI_BOOK_CUES = (
    "novel",
    "book",
    "novella",
    "fiction",
    "non-fiction",
    "nonfiction",
    "memoir",
    "biography",
    "autobiography",
    "poem",
    "poetry",
    "essay",
    "anthology",
    "play",
    "comic",
    "graphic novel",
    "children's",
    "published",
    "written by",
    "小说",
    "书籍",
    "著作",
    "作品",
    "散文",
    "诗集",
    "童话",
    "绘本",
    "图书",
    "出版",
    "作者",
)

_BAIKE_BOOK_CUES = (
    "图书",
    "书籍",
    "出版社",
    "出版",
    "小说",
    "散文",
    "诗集",
    "作品集",
    "著作",
    "书名",
    "isbn",
    "页数",
)

HttpGetJson = Callable[[str], dict[str, Any] | None]


@dataclass(frozen=True)
class HttpProbeRecord:
    """单次线上 HTTP 探测的审计记录。"""

    provider: str
    url: str
    status: str  # ok | http_404 | http_429 | http_error | connect_error | timeout | invalid_json
    status_code: int | None = None
    duration_ms: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "url": self.url,
            "status": self.status,
            "status_code": self.status_code,
            "duration_ms": round(self.duration_ms, 1),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class EnrichedMetadata:
    """从线上图书数据库提取的结构化补全元数据。"""

    description: str
    source: str
    page_count: int | None = None
    published_year: int | None = None
    matched_title: str | None = None
    categories: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "source": self.source,
            "page_count": self.page_count,
            "published_year": self.published_year,
            "matched_title": self.matched_title,
            "categories": list(self.categories),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnrichedMetadata:
        raw_categories = data.get("categories") or ()
        return cls(
            description=str(data["description"]),
            source=str(data["source"]),
            page_count=int(data["page_count"]) if data.get("page_count") is not None else None,
            published_year=int(data["published_year"])
            if data.get("published_year") is not None
            else None,
            matched_title=str(data["matched_title"]) if data.get("matched_title") else None,
            categories=tuple(str(c) for c in raw_categories if str(c).strip()),
        )


@dataclass(frozen=True)
class BookLookupQuery:
    """清洗后的统一图书查询参数，供各数据源 Provider 消费。"""

    raw_title: str = ""
    raw_author: str = ""
    raw_isbn: str | None = None
    isbn: str | None = None
    full_title: str = ""
    main_title: str = ""
    author: str = ""
    alt_authors: tuple[str, ...] = ()
    is_chinese: bool = False

    @classmethod
    def from_raw(
        cls,
        title: str = "",
        author: str = "",
        isbn: str | None = None,
    ) -> BookLookupQuery:
        norm_isbn = clean_isbn(isbn)
        full_title, main_title = clean_title(title)
        norm_author, alt_authors = extract_author_candidates(author)

        is_chinese = bool(
            (norm_isbn and norm_isbn.startswith(("9787", "9797")))
            or _CJK_RE.search(full_title)
            or _CJK_RE.search(norm_author)
        )
        return cls(
            raw_title=title,
            raw_author=author,
            raw_isbn=isbn,
            isbn=norm_isbn,
            full_title=full_title,
            main_title=main_title,
            author=norm_author,
            alt_authors=alt_authors,
            is_chinese=is_chinese,
        )


class MetadataProvider(Protocol):
    """可插拔线上书目数据源协议（便于扩展国图/CALIS SRU 或国内商用 ISBN API）。"""

    name: str

    def lookup(
        self,
        query: BookLookupQuery,
        *,
        stage: str,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        """执行单阶段查询。``stage`` 为 ``'isbn'`` 或 ``'title_author'``。"""
        ...


# ============================================================================
# 1. 图书馆编目脏数据清洗工具
# ============================================================================


def is_valid_isbn(isbn: str) -> bool:
    """校验纯数字/X 形式的 10 位或 13 位 ISBN 校验位是否合法。"""
    cleaned = isbn.strip().upper()
    if len(cleaned) == 13 and cleaned.isdigit():
        total = sum(
            int(ch) * (1 if idx % 2 == 0 else 3)
            for idx, ch in enumerate(cleaned[:12])
        )
        check = (10 - (total % 10)) % 10
        return check == int(cleaned[12])
    if len(cleaned) == 10 and cleaned[:9].isdigit() and (cleaned[9].isdigit() or cleaned[9] == "X"):
        total = sum(int(ch) * (10 - idx) for idx, ch in enumerate(cleaned[:9]))
        check_val = 10 if cleaned[9] == "X" else int(cleaned[9])
        return (total + check_val) % 11 == 0
    return False


def clean_isbn(raw: str | None) -> str | None:
    """从含连字符、装帧备注、多书号或科学计数法的字符串中提取首个合法 10/13 位 ISBN。"""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None

    sci_match = _SCI_NOTATION_RE.match(text)
    if sci_match:
        try:
            dec = Decimal(text)
        except InvalidOperation:
            return None
        if dec == dec.to_integral_value():
            digits = str(int(dec))
            if len(digits) == 13 and digits.startswith(("978", "979")) and is_valid_isbn(digits):
                return digits
        return None

    isbn13_candidates = [
        re.sub(r"[-\s]", "", m.group(0)).upper() for m in _ISBN13_TOKEN_RE.finditer(text)
    ]
    for cand in isbn13_candidates:
        if is_valid_isbn(cand):
            return cand
    if isbn13_candidates:
        return isbn13_candidates[0]

    isbn10_candidates = [
        re.sub(r"[-\s]", "", m.group(0)).upper() for m in _ISBN10_TOKEN_RE.finditer(text)
    ]
    for cand in isbn10_candidates:
        if is_valid_isbn(cand):
            return cand
    if isbn10_candidates:
        return isbn10_candidates[0]

    return None


def clean_title(raw: str) -> tuple[str, str]:
    """清洗 MARC 题名，返回 ``(完整主副题名, 核心主书名)``。"""
    text = re.sub(r"\s+", " ", (raw or "").strip())
    if not text:
        return "", ""
    text = re.sub(r"\s*:\s*", ": ", text)
    text = re.sub(r"[./;:\s]+$", "", text)
    text = _TRAILING_VOLUME_RE.sub("", text).strip()
    text = re.sub(r"[./;:\s]+$", "", text)

    main_title = _SUBTITLE_SPLIT_RE.split(text, maxsplit=1)[0].strip()
    return text, (main_title or text)


def extract_author_candidates(raw: str) -> tuple[str, tuple[str, ...]]:
    """清洗编目著者字段，返回 ``(主规范作者名, 备选外文原名元组)``。"""
    text = (raw or "").strip()
    if not text:
        return "", ()

    primary_raw = re.split(r"[;；/]", text, maxsplit=1)[0].strip()

    alt_names: list[str] = []
    if _CJK_RE.search(primary_raw):
        for match in _PAREN_EN_NAME_RE.finditer(primary_raw):
            candidate = re.sub(r"\s+", " ", match.group(1)).strip(" .,;")
            if candidate and candidate not in alt_names:
                alt_names.append(candidate)

    cleaned = _NAT_PREFIX_RE.sub("", primary_raw)
    if _CJK_RE.search(cleaned):
        cleaned = _PAREN_EN_NAME_RE.sub("", cleaned)
        cleaned = _CJK_ROLE_SUFFIX_RE.sub("", cleaned)
    cleaned = _BIRTH_DEATH_RE.sub("", cleaned)
    cleaned = cleaned.strip(" .,;:")

    if "," in cleaned and not _CJK_RE.search(cleaned):
        parts = [p.strip() for p in cleaned.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            cleaned = f"{parts[1]} {parts[0]}"

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, tuple(alt_names)


def clean_author(raw: str) -> str:
    """清洗国籍前缀、括号外文名、生卒年及西文姓氏倒置，返回规范主作者名。"""
    primary, _ = extract_author_candidates(raw)
    return primary


def sanitize_description(raw: str) -> str:
    """剥离 HTML 标签、解码实体并规整空白字符。"""
    if not raw:
        return ""
    no_tags = _HTML_TAG_RE.sub(" ", str(raw))
    unescaped = html.unescape(no_tags)
    return re.sub(r"\s+", " ", unescaped).strip()


def titles_match(expected_main_title: str, candidate_title: str) -> bool:
    """校验模糊搜索返回的候选书名是否与目标主书名重合，防止张冠李戴。"""
    norm_a = re.sub(r"[\W_]+", "", (expected_main_title or "").lower())
    norm_b = re.sub(r"[\W_]+", "", (candidate_title or "").lower())
    if not norm_a or not norm_b:
        return False
    min_len = min(len(norm_a), len(norm_b))
    if min_len < 2:
        return norm_a == norm_b
    if not _CJK_RE.search(norm_a) and min_len < 4:
        return norm_a == norm_b
    return norm_a in norm_b or norm_b in norm_a


def _author_matches_text(query: BookLookupQuery, text_lower: str) -> bool:
    for author in (query.author, *query.alt_authors):
        cleaned = author.strip().lower()
        if not cleaned:
            continue
        if cleaned in text_lower:
            return True
        tokens = [tok for tok in re.split(r"[\s·.]+", cleaned) if len(tok) >= 3]
        if tokens and tokens[-1] in text_lower:
            return True
    return False


def _extract_year(raw: Any) -> int | None:
    if isinstance(raw, int) and 1500 <= raw <= 2100:
        return raw
    if not raw:
        return None
    match = _YEAR_RE.search(str(raw))
    return int(match.group(1)) if match else None


def _extract_int_pages(raw: Any) -> int | None:
    if isinstance(raw, int) and raw > 0:
        return raw
    if not raw:
        return None
    match = re.search(r"(?<!\d)(\d{1,5})(?!\d)", str(raw))
    if match:
        val = int(match.group(1))
        if 1 <= val <= 10000:
            return val
    return None


def _infer_provider_from_url(url: str) -> str:
    low = url.lower()
    if "googleapis.com" in low:
        return "google_books"
    if "openlibrary.org" in low:
        return "open_library"
    if "wikipedia.org" in low:
        return "wikipedia"
    if "baike.baidu.com" in low:
        return "baidu_baike"
    if "book.douban.com" in low:
        return "douban_isbn"
    if "itunes.apple.com" in low:
        return "apple_books"
    if "archive.org" in low:
        return "internet_archive"
    return "custom_http"


def _redact_url_secrets(url: str) -> str:
    """对审计日志中记录的 URL 脱敏，隐藏 key / api_key / token 等凭据参数。"""
    parsed = urllib.parse.urlsplit(url)
    if not parsed.query:
        return url
    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    redacted = [
        (k, "***" if k.lower() in ("key", "api_key", "apikey", "token") else v)
        for k, v in pairs
    ]
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(redacted), parsed.fragment)
    )


# ============================================================================
# 2. 内置公共图书数据库 Provider
# ============================================================================


class DoubanIsbnProvider:
    """豆瓣公开 ISBN 图书页数据源（精确 ISBN 匹配，中文与双语书目覆盖率极高）。"""

    name = "douban_isbn"

    _TITLE_RE = re.compile(r'<span[^>]*property="v:itemreviewed"[^>]*>(.*?)</span>', re.S | re.I)
    _ALL_HIDDEN_INTRO_RE = re.compile(
        r'class="all\s+hidden"[^>]*>.*?class="intro"[^>]*>(.*?)</div>', re.S | re.I
    )
    _INTRO_RE = re.compile(r'class="intro"[^>]*>(.*?)</div>', re.S | re.I)
    _PAGES_RE = re.compile(r"页数:\s*</span>\s*([^<\n]+)")
    _YEAR_LINE_RE = re.compile(r"出版年:\s*</span>\s*([^<\n]+)")

    def lookup(
        self,
        query: BookLookupQuery,
        *,
        stage: str,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        if stage != "isbn" or not query.isbn:
            return None

        url = f"https://book.douban.com/isbn/{urllib.parse.quote(query.isbn)}/"
        data = http_get(url)
        if not data or not isinstance(data.get("_html"), str):
            return None
        page_html = data["_html"]

        report_pos = page_html.find('id="link-report"')
        scope = page_html[report_pos : report_pos + 16000] if report_pos != -1 else page_html

        intro_match = self._ALL_HIDDEN_INTRO_RE.search(scope) or self._INTRO_RE.search(scope)
        if not intro_match:
            return None

        desc = sanitize_description(intro_match.group(1))
        desc = re.sub(r"\s*\(展开全部\)\s*$", "", desc).strip()
        if len(desc) < MIN_DESCRIPTION_LENGTH:
            return None

        title_match = self._TITLE_RE.search(page_html)
        matched_title = sanitize_description(title_match.group(1)) if title_match else None
        pages_match = self._PAGES_RE.search(page_html)
        year_match = self._YEAR_LINE_RE.search(page_html)

        return EnrichedMetadata(
            description=desc,
            source=self.name,
            page_count=_extract_int_pages(pages_match.group(1)) if pages_match else None,
            published_year=_extract_year(year_match.group(1)) if year_match else None,
            matched_title=matched_title or None,
        )


class BaiduBaikeProvider:
    """百度百科开放词条 API 数据源（中文图书兜底，严格校验图书属性与书名匹配）。"""

    name = "baidu_baike"

    def lookup(
        self,
        query: BookLookupQuery,
        *,
        stage: str,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        if stage != "title_author" or not query.is_chinese or not query.main_title:
            return None

        candidates = [query.full_title, query.main_title]
        seen: set[str] = set()
        for kw in candidates:
            cleaned = kw.strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            params = {
                "scope": "103",
                "format": "json",
                "appid": "379020",
                "bk_key": cleaned,
                "bk_length": "600",
            }
            url = f"https://baike.baidu.com/api/openapi/BaikeLemmaCardApi?{urllib.parse.urlencode(params)}"
            data = http_get(url)
            if not data or not data.get("title"):
                continue

            cand_title = sanitize_description(str(data.get("title") or ""))
            if not titles_match(query.main_title, cand_title):
                continue

            card_entries = data.get("card") if isinstance(data.get("card"), list) else []
            card_map: dict[str, str] = {}
            for item in card_entries:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                vals = item.get("value")
                if isinstance(vals, list):
                    val_str = sanitize_description(" ".join(str(v) for v in vals))
                else:
                    val_str = sanitize_description(str(vals or ""))
                if name and val_str:
                    card_map[name] = val_str

            lemma_desc = sanitize_description(str(data.get("desc") or ""))
            abstract = sanitize_description(str(data.get("abstract") or ""))
            if len(abstract) < MIN_DESCRIPTION_LENGTH:
                continue

            combined_meta = f"{lemma_desc} {' '.join(card_map.keys())} {' '.join(card_map.values())}".lower()
            is_book_lemma = any(cue in combined_meta for cue in _BAIKE_BOOK_CUES)
            if not is_book_lemma:
                continue

            # 若已知作者或 ISBN，尽量避免同名非目标作品（书名精确重合且为图书词条时放行）
            page_count = _extract_int_pages(card_map.get("页数") or card_map.get("页\xa0\xa0\xa0\xa0数"))
            pub_year = _extract_year(
                card_map.get("出版时间") or card_map.get("出版年份") or lemma_desc
            )
            return EnrichedMetadata(
                description=abstract,
                source=self.name,
                page_count=page_count,
                published_year=pub_year,
                matched_title=cand_title or None,
            )
        return None


class AppleBooksProvider:
    """Apple Books / iTunes Search API 数据源（免费免 Key，英文与出版商简介质量高）。"""

    name = "apple_books"

    def lookup(
        self,
        query: BookLookupQuery,
        *,
        stage: str,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        if stage == "isbn":
            if not query.isbn:
                return None
            url = f"https://itunes.apple.com/lookup?{urllib.parse.urlencode({'isbn': query.isbn})}"
            return self._pick_result(http_get(url), query=query, check_title=False)

        if stage == "title_author":
            if not query.main_title:
                return None
            terms: list[str] = []
            # 带副标题的书名（如 "British politics: a very short introduction"）优先完整检索
            if query.full_title and query.full_title != query.main_title:
                terms.append(query.full_title)
            if query.author:
                terms.append(f"{query.main_title} {query.author}")
            for alt in query.alt_authors:
                terms.append(f"{query.main_title} {alt}")
            if not terms:
                terms.append(query.main_title)

            seen: set[str] = set()
            for term in terms:
                cleaned = term.strip()
                if not cleaned or cleaned in seen:
                    continue
                seen.add(cleaned)
                params = {"term": cleaned, "media": "ebook", "limit": 5}
                url = f"https://itunes.apple.com/search?{urllib.parse.urlencode(params)}"
                hit = self._pick_result(http_get(url), query=query, check_title=True)
                if hit is not None:
                    return hit
        return None

    @staticmethod
    def _pick_result(
        data: dict[str, Any] | None,
        *,
        query: BookLookupQuery,
        check_title: bool,
    ) -> EnrichedMetadata | None:
        if not data or not isinstance(data.get("results"), list):
            return None

        fallback_hit: EnrichedMetadata | None = None
        for item in data["results"]:
            if not isinstance(item, dict):
                continue
            desc = sanitize_description(str(item.get("description") or ""))
            if len(desc) < MIN_DESCRIPTION_LENGTH:
                continue
            cand_title = str(item.get("trackName") or "")
            if check_title and not titles_match(query.main_title, cand_title):
                continue
            artist = str(item.get("artistName") or "").lower()
            raw_genres = item.get("genres") or []
            categories = tuple(
                str(g).strip() for g in raw_genres if isinstance(g, str) and g.strip()
            )
            meta = EnrichedMetadata(
                description=desc,
                source=AppleBooksProvider.name,
                published_year=_extract_year(item.get("releaseDate")),
                matched_title=cand_title or None,
                categories=categories,
            )
            if not check_title or not query.author or _author_matches_text(query, artist):
                return meta
            if fallback_hit is None:
                fallback_hit = meta
        return fallback_hit


class InternetArchiveProvider:
    """Internet Archive 公开书目检索数据源（精确 ISBN 匹配，补充小众英文出版物简介）。"""

    name = "internet_archive"

    def lookup(
        self,
        query: BookLookupQuery,
        *,
        stage: str,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        if stage != "isbn" or not query.isbn:
            return None

        params = [
            ("q", f"isbn:{query.isbn}"),
            ("fl[]", "identifier"),
            ("fl[]", "title"),
            ("fl[]", "description"),
            ("fl[]", "date"),
            ("fl[]", "subject"),
            ("rows", "3"),
            ("output", "json"),
        ]
        url = f"https://archive.org/advancedsearch.php?{urllib.parse.urlencode(params)}"
        data = http_get(url)
        if not data:
            return None
        docs = data.get("response", {}).get("docs") if isinstance(data.get("response"), dict) else None
        if not isinstance(docs, list):
            return None

        for doc in docs:
            if not isinstance(doc, dict):
                continue
            desc = self._extract_narrative_description(doc.get("description"))
            if len(desc) < 25:
                continue
            raw_subj = doc.get("subject")
            if isinstance(raw_subj, list):
                categories = tuple(str(s).strip() for s in raw_subj[:6] if str(s).strip())
            elif isinstance(raw_subj, str) and raw_subj.strip():
                categories = (raw_subj.strip(),)
            else:
                categories = ()
            return EnrichedMetadata(
                description=desc,
                source=self.name,
                published_year=_extract_year(doc.get("date")),
                matched_title=str(doc.get("title") or "") or None,
                categories=categories,
            )
        return None

    @staticmethod
    def _extract_narrative_description(raw: Any) -> str:
        parts = raw if isinstance(raw, list) else [raw]
        meaningful: list[str] = []
        for item in parts:
            cleaned = sanitize_description(str(item or ""))
            if not cleaned or len(cleaned) < 25:
                continue
            if _PHYSICAL_DESC_RE.match(cleaned):
                continue
            meaningful.append(cleaned)
        return " ".join(meaningful).strip()


class GoogleBooksProvider:
    """Google Books API v1 数据源（支持 ISBN 精确查与书名+作者模糊兜底）。"""

    name = "google_books"

    def __init__(self, api_key: str | None = None, max_results: int = 5) -> None:
        self.api_key = (
            api_key
            or os.environ.get("CURIO_GOOGLE_BOOKS_API_KEY")
            or os.environ.get("GOOGLE_BOOKS_API_KEY")
            or os.environ.get("GOOGLEBOOK_API_KEY")
            or None
        )
        self.max_results = max(1, min(max_results, 10))

    def lookup(
        self,
        query: BookLookupQuery,
        *,
        stage: str,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        if stage == "isbn":
            if not query.isbn:
                return None
            return self._query(f"isbn:{query.isbn}", http_get=http_get)

        if stage == "title_author":
            if not query.main_title:
                return None
            authors_to_try: list[str] = []
            if query.author:
                authors_to_try.append(query.author)
            for alt in query.alt_authors:
                if alt not in authors_to_try:
                    authors_to_try.append(alt)

            for author in authors_to_try:
                q = f'intitle:"{query.main_title}" inauthor:"{author}"'
                res = self._query(q, http_get=http_get, expected_title=query.main_title)
                if res is not None:
                    return res

            is_distinctive = (
                len(query.main_title) >= 4
                if query.is_chinese
                else len(re.sub(r"\W+", "", query.main_title)) >= 8
            )
            if not authors_to_try or is_distinctive:
                q = f'intitle:"{query.main_title}"'
                return self._query(q, http_get=http_get, expected_title=query.main_title)
        return None

    def _query(
        self,
        q: str,
        *,
        http_get: HttpGetJson,
        expected_title: str = "",
    ) -> EnrichedMetadata | None:
        params: dict[str, Any] = {"q": q, "maxResults": self.max_results}
        if self.api_key:
            params["key"] = self.api_key
        url = f"https://www.googleapis.com/books/v1/volumes?{urllib.parse.urlencode(params)}"
        data = http_get(url)
        if not data or not isinstance(data.get("items"), list):
            return None

        for item in data["items"]:
            if not isinstance(item, dict):
                continue
            info = item.get("volumeInfo")
            if not isinstance(info, dict):
                continue
            desc = sanitize_description(str(info.get("description") or ""))
            if len(desc) < MIN_DESCRIPTION_LENGTH:
                continue
            cand_title = str(info.get("title") or "")
            if expected_title and not titles_match(expected_title, cand_title):
                continue
            pages = info.get("pageCount")
            raw_cats = info.get("categories") or []
            categories = tuple(
                str(c).strip() for c in raw_cats if isinstance(c, str) and c.strip()
            )
            return EnrichedMetadata(
                description=desc,
                source=self.name,
                page_count=pages if isinstance(pages, int) and pages > 0 else None,
                published_year=_extract_year(info.get("publishedDate")),
                matched_title=cand_title or None,
                categories=categories,
            )
        return None


class OpenLibraryProvider:
    """Open Library 数据源（自动处理 Edition -> Work 二次跳转与搜索兜底）。"""

    name = "open_library"

    def lookup(
        self,
        query: BookLookupQuery,
        *,
        stage: str,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        if stage == "isbn":
            if not query.isbn:
                return None
            return self._lookup_isbn(query.isbn, http_get=http_get)
        if stage == "title_author":
            if not query.main_title:
                return None
            return self._lookup_search(query, http_get=http_get)
        return None

    def _lookup_isbn(
        self,
        isbn: str,
        *,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        edition = http_get(f"https://openlibrary.org/isbn/{urllib.parse.quote(isbn)}.json")
        if not edition:
            return None

        desc = self._extract_text(edition.get("description"))
        work_subjects: list[str] = []
        if not desc:
            for work_ref in edition.get("works") or []:
                if not isinstance(work_ref, dict):
                    continue
                work_key = work_ref.get("key")
                if not isinstance(work_key, str) or not work_key.startswith("/"):
                    continue
                work = http_get(f"https://openlibrary.org{work_key}.json")
                if not work:
                    continue
                desc = self._extract_text(work.get("description"))
                raw_subjs = work.get("subjects") or []
                work_subjects = [
                    str(s).strip() for s in raw_subjs[:6] if isinstance(s, str) and s.strip()
                ]
                if desc:
                    break

        desc = sanitize_description(desc)
        if len(desc) < MIN_DESCRIPTION_LENGTH:
            return None

        pages = edition.get("number_of_pages")
        return EnrichedMetadata(
            description=desc,
            source=self.name,
            page_count=pages if isinstance(pages, int) and pages > 0 else None,
            published_year=_extract_year(edition.get("publish_date")),
            matched_title=str(edition.get("title") or "") or None,
            categories=tuple(work_subjects),
        )

    def _lookup_search(
        self,
        query: BookLookupQuery,
        *,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        params: dict[str, Any] = {"title": query.main_title, "limit": 3}
        author = query.alt_authors[0] if (query.is_chinese and query.alt_authors) else query.author
        if author:
            params["author"] = author
        url = f"https://openlibrary.org/search.json?{urllib.parse.urlencode(params)}"
        data = http_get(url)
        if not data or not isinstance(data.get("docs"), list):
            return None

        for doc in data["docs"]:
            if not isinstance(doc, dict):
                continue
            cand_title = str(doc.get("title") or "")
            if not titles_match(query.main_title, cand_title):
                continue
            work_key = doc.get("key")
            if not isinstance(work_key, str) or not work_key.startswith("/works/"):
                continue
            work = http_get(f"https://openlibrary.org{work_key}.json")
            if not work:
                continue
            desc = sanitize_description(self._extract_text(work.get("description")))
            if len(desc) < MIN_DESCRIPTION_LENGTH:
                continue
            pages = doc.get("number_of_pages_median")
            raw_subjs = work.get("subjects") or doc.get("subject") or []
            categories = tuple(
                str(s).strip() for s in raw_subjs[:6] if isinstance(s, str) and s.strip()
            )
            return EnrichedMetadata(
                description=desc,
                source=self.name,
                page_count=pages if isinstance(pages, int) and pages > 0 else None,
                published_year=_extract_year(doc.get("first_publish_year")),
                matched_title=cand_title or None,
                categories=categories,
            )
        return None

    @staticmethod
    def _extract_text(field_val: Any) -> str:
        if isinstance(field_val, str):
            return field_val
        if isinstance(field_val, dict):
            return str(field_val.get("value") or "")
        return ""


class WikipediaProvider:
    """Wikipedia REST + MediaWiki 搜索 API 兜底数据源（自动处理消歧页并校验作品相关性）。"""

    name = "wikipedia"

    def lookup(
        self,
        query: BookLookupQuery,
        *,
        stage: str,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        if stage != "title_author" or not query.main_title:
            return None

        lang = "zh" if query.is_chinese else "en"
        direct = self._fetch_summary(lang, query.main_title, query=query, http_get=http_get)
        if direct is not None:
            return direct

        # 精确词条 404 或为消歧页（如 "The Borrowers" -> "The Borrowers (book series)"）时，
        # 使用 MediaWiki Search API 搜索带作者的候选词条
        search_term = f"{query.main_title} {query.author}".strip() if query.author else query.main_title
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": search_term,
            "format": "json",
            "srlimit": "5",
        }
        search_url = f"https://{lang}.wikipedia.org/w/api.php?{urllib.parse.urlencode(search_params)}"
        search_data = http_get(search_url)
        hits = (
            search_data.get("query", {}).get("search")
            if isinstance(search_data, dict) and isinstance(search_data.get("query"), dict)
            else None
        )
        if not isinstance(hits, list):
            return None

        for hit in hits:
            if not isinstance(hit, dict):
                continue
            cand_title = str(hit.get("title") or "").strip()
            if not cand_title or cand_title.lower() == query.main_title.lower():
                continue
            if not titles_match(query.main_title, cand_title):
                continue
            res = self._fetch_summary(lang, cand_title, query=query, http_get=http_get)
            if res is not None:
                return res
        return None

    def _fetch_summary(
        self,
        lang: str,
        page_title: str,
        *,
        query: BookLookupQuery,
        http_get: HttpGetJson,
    ) -> EnrichedMetadata | None:
        slug = urllib.parse.quote(page_title.replace(" ", "_"), safe="")
        url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{slug}"
        data = http_get(url)
        if not data or data.get("type") == "disambiguation":
            return None

        cand_title = str(data.get("title") or "")
        if not titles_match(query.main_title, cand_title):
            return None

        extract = sanitize_description(str(data.get("extract") or ""))
        if len(extract) < MIN_DESCRIPTION_LENGTH:
            return None

        short_desc = str(data.get("description") or "").lower()
        combined = f"{short_desc} {extract.lower()}"
        has_book_cue = any(cue in combined for cue in _WIKI_BOOK_CUES)
        has_author_match = _author_matches_text(query, combined)
        if not (has_book_cue or has_author_match):
            return None

        return EnrichedMetadata(
            description=extract,
            source=self.name,
            matched_title=cand_title or None,
        )


# ============================================================================
# 3. 多源聚合检索客户端（带审计探针记录、可选 SQLite 缓存、限流与重试）
# ============================================================================


class HostRequestPacer:
    """同一批次按站点分配请求时间，等待某个站点时不阻塞其他站点。"""

    def __init__(self) -> None:
        self._lock = Lock()
        self._next_request: dict[str, float] = {}

    def wait(self, url: str, interval: float, sleep: Callable[[float], None]) -> None:
        if interval <= 0:
            return
        host = urllib.parse.urlsplit(url).hostname or ""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_request.get(host, now))
            self._next_request[host] = slot + interval
        if slot > now:
            sleep(slot - now)


class BookMetadataFetcher:
    """基于多源瀑布流与 HTTP 审计追踪的图书简介自动补全客户端。"""

    def __init__(
        self,
        cache_db: str | Path | None = DEFAULT_CACHE_DB_PATH,
        *,
        google_api_key: str | None = None,
        min_interval_sec: float = 0.5,
        request_pacer: HostRequestPacer | None = None,
        timeout: float = 8.0,
        negative_ttl_seconds: int = DEFAULT_NEGATIVE_CACHE_TTL_SECONDS,
        user_agent: str = DEFAULT_USER_AGENT,
        enable_wikipedia: bool = True,
        providers: Sequence[MetadataProvider] | None = None,
        chinese_providers: Sequence[MetadataProvider] = (),
        extra_providers: Sequence[MetadataProvider] = (),
        http_get: HttpGetJson | None = None,
        sleep_func: Callable[[float], None] = time.sleep,
    ) -> None:
        self.google_api_key = google_api_key
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.timeout = float(timeout)
        self.negative_ttl_seconds = max(0, int(negative_ttl_seconds))
        self.user_agent = user_agent
        self._sleep = sleep_func
        self._custom_http_get = http_get
        self._request_pacer = request_pacer or HostRequestPacer()
        self._probe_records: list[HttpProbeRecord] = []

        self._chinese_providers = tuple(chinese_providers)
        self._extra_providers = tuple(extra_providers)
        if providers is not None:
            self._explicit_providers: tuple[MetadataProvider, ...] | None = tuple(providers)
            self._douban = None
            self._baidu_baike = None
            self._apple_books = None
            self._internet_archive = None
            self._google = None
            self._open_library = None
            self._wikipedia = None
        else:
            self._explicit_providers = None
            self._douban = DoubanIsbnProvider()
            self._baidu_baike = BaiduBaikeProvider()
            self._apple_books = AppleBooksProvider()
            self._internet_archive = InternetArchiveProvider()
            self._google = GoogleBooksProvider(api_key=google_api_key)
            self._open_library = OpenLibraryProvider()
            self._wikipedia = WikipediaProvider() if enable_wikipedia else None

        self._conn: sqlite3.Connection | None = None
        self.cache_db: Path | None = None
        if cache_db is not None:
            if str(cache_db) == ":memory:":
                self._conn = sqlite3.connect(":memory:")
            else:
                db_path = Path(cache_db)
                db_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_db = db_path
                self._conn = sqlite3.connect(db_path)
            self._init_cache_table()

    def _init_cache_table(self) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS book_metadata_cache (
                cache_key  TEXT PRIMARY KEY,
                payload    TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        """关闭底层 SQLite 缓存连接。"""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> BookMetadataFetcher:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def clear_probes(self) -> None:
        """清空当前累积的 HTTP 审计探针记录。"""
        self._probe_records.clear()

    def take_probes(self) -> tuple[HttpProbeRecord, ...]:
        """取出并清空自上次调用以来累积的全部 HTTP 审计探针记录。"""
        records = tuple(self._probe_records)
        self._probe_records.clear()
        return records

    def _record_probe(
        self,
        url: str,
        *,
        status: str,
        status_code: int | None = None,
        duration_ms: float = 0.0,
        detail: str = "",
    ) -> None:
        self._probe_records.append(
            HttpProbeRecord(
                provider=_infer_provider_from_url(url),
                url=_redact_url_secrets(url),
                status=status,
                status_code=status_code,
                duration_ms=duration_ms,
                detail=detail[:240],
            )
        )

    def _http_get_json(self, url: str) -> dict[str, Any] | None:
        start = time.monotonic()
        if self._custom_http_get is not None:
            result = self._custom_http_get(url)
            self._record_probe(
                url,
                status="ok" if result is not None else "empty",
                status_code=200 if result is not None else None,
                duration_ms=(time.monotonic() - start) * 1000.0,
            )
            return result

        is_html_endpoint = "book.douban.com" in url.lower()
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": DEFAULT_BROWSER_USER_AGENT if is_html_endpoint else self.user_agent,
                "Accept": (
                    "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8"
                    if is_html_endpoint
                    else "application/json"
                ),
            },
        )
        for attempt in range(3):
            self._request_pacer.wait(url, self.min_interval_sec, self._sleep)
            req_start = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    elapsed_ms = (time.monotonic() - req_start) * 1000.0
                    resp_status = getattr(resp, "status", 200)
                    if is_html_endpoint:
                        self._record_probe(
                            url, status="ok", status_code=resp_status, duration_ms=elapsed_ms
                        )
                        return {"_html": raw, "_url": url}
                    parsed = json.loads(raw)
                    self._record_probe(
                        url, status="ok", status_code=resp_status, duration_ms=elapsed_ms
                    )
                    return parsed if isinstance(parsed, dict) else None
            except urllib.error.HTTPError as exc:
                status_code = exc.code
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:200].strip()
                except Exception:
                    err_body = str(exc)
                finally:
                    exc.close()
                elapsed_ms = (time.monotonic() - req_start) * 1000.0
                if status_code == 404:
                    self._record_probe(
                        url,
                        status="http_404",
                        status_code=404,
                        duration_ms=elapsed_ms,
                        detail=err_body,
                    )
                    return None
                is_daily_quota = status_code == 429 and (
                    "queries per day" in err_body.lower()
                    or "daily limit" in err_body.lower()
                )
                if status_code in (429, 500, 502, 503, 504) and not is_daily_quota and attempt < 2:
                    self._sleep(1.5 * (2**attempt))
                    continue
                self._record_probe(
                    url,
                    status="http_429" if status_code == 429 else "http_error",
                    status_code=status_code,
                    duration_ms=elapsed_ms,
                    detail=err_body or f"HTTP {status_code}",
                )
                return None
            except TimeoutError as exc:
                self._record_probe(
                    url,
                    status="timeout",
                    duration_ms=(time.monotonic() - req_start) * 1000.0,
                    detail=str(exc) or "request timed out",
                )
                return None
            except (urllib.error.URLError, OSError) as exc:
                self._record_probe(
                    url,
                    status="connect_error",
                    duration_ms=(time.monotonic() - req_start) * 1000.0,
                    detail=str(exc),
                )
                return None
            except json.JSONDecodeError as exc:
                self._record_probe(
                    url,
                    status="invalid_json",
                    duration_ms=(time.monotonic() - req_start) * 1000.0,
                    detail=str(exc),
                )
                return None
        return None

    @staticmethod
    def _build_cache_key(query: BookLookupQuery) -> str | None:
        if query.isbn:
            return f"isbn:{query.isbn}"
        if query.main_title:
            return f"ta:{query.main_title.lower()}|{query.author.lower()}"
        return None

    def _read_cache(self, cache_key: str) -> tuple[bool, EnrichedMetadata | None]:
        """读取缓存，返回 ``(是否命中缓存, 缓存值)``。"""
        if self._conn is None:
            return False, None
        row = self._conn.execute(
            "SELECT payload, updated_at FROM book_metadata_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return False, None

        payload_raw, updated_at = row
        try:
            cached = json.loads(payload_raw)
        except json.JSONDecodeError:
            return False, None

        if not cached:
            if self.negative_ttl_seconds > 0 and (time.time() - int(updated_at)) > self.negative_ttl_seconds:
                return False, None
            return True, None
        return True, EnrichedMetadata.from_dict(cached)

    def _write_cache(self, cache_key: str, metadata: EnrichedMetadata | None) -> None:
        if self._conn is None:
            return
        payload = json.dumps(metadata.to_dict() if metadata else {}, ensure_ascii=False)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO book_metadata_cache (cache_key, payload, updated_at)
            VALUES (?, ?, ?)
            """,
            (cache_key, payload, int(time.time())),
        )
        self._conn.commit()

    def _providers_for_stage(self, query: BookLookupQuery, stage: str) -> list[MetadataProvider]:
        if self._explicit_providers is not None:
            return list(self._explicit_providers)

        assert (
            self._douban is not None
            and self._baidu_baike is not None
            and self._apple_books is not None
            and self._internet_archive is not None
            and self._google is not None
            and self._open_library is not None
        )
        if stage == "isbn":
            if query.is_chinese:
                return [
                    *self._chinese_providers,
                    self._douban,
                    self._google,
                    self._apple_books,
                    self._open_library,
                    self._internet_archive,
                    *self._extra_providers,
                ]
            return [
                self._google,
                self._apple_books,
                self._open_library,
                self._internet_archive,
                self._douban,
                *self._extra_providers,
            ]

        ordered: list[MetadataProvider] = []
        if query.is_chinese:
            ordered.extend(self._chinese_providers)
            ordered.append(self._baidu_baike)
        ordered.append(self._google)
        ordered.append(self._apple_books)
        ordered.append(self._open_library)
        if self._wikipedia is not None:
            ordered.append(self._wikipedia)
        ordered.extend(self._extra_providers)
        return ordered

    def fetch(
        self,
        title: str = "",
        author: str = "",
        isbn: str | None = None,
        *,
        force_refresh: bool = False,
    ) -> EnrichedMetadata | None:
        """按「清洗 → 查缓存 → ISBN精确查 → 书名+作者模糊兜底 → 写缓存」获取图书简介与基础元数据。"""
        query = BookLookupQuery.from_raw(title=title, author=author, isbn=isbn)
        cache_key = self._build_cache_key(query)
        if cache_key is None:
            return None

        if not force_refresh:
            hit, cached_result = self._read_cache(cache_key)
            if hit:
                return cached_result

        result: EnrichedMetadata | None = None

        if query.isbn:
            for provider in self._providers_for_stage(query, "isbn"):
                result = provider.lookup(query, stage="isbn", http_get=self._http_get_json)
                if result is not None:
                    break

        if result is None and query.main_title:
            for provider in self._providers_for_stage(query, "title_author"):
                result = provider.lookup(query, stage="title_author", http_get=self._http_get_json)
                if result is not None:
                    break

        self._write_cache(cache_key, result)
        return result

    def enrich_book(
        self,
        book: Book,
        *,
        overwrite_description: bool = True,
        force_refresh: bool = False,
        require_online: bool = False,
    ) -> EnrichedMetadata | None:
        """强制通过线上图书数据库查询并补全 ``Book`` 的简介、页数、篇幅分档与出版年份。"""
        meta = self.fetch(
            title=book.title,
            author=book.author,
            isbn=book.isbn,
            force_refresh=force_refresh,
        )
        if meta is None:
            if require_online:
                raise LookupError(
                    f"未能在线上图书数据库查询到《{book.title}》（ISBN: {book.isbn or '无'}）的书籍简介。"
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
