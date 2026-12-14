"""线上书籍数据库元数据提取、脏数据清洗、本地缓存与打标集成测试套件（全离线 Mock）。"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any
import unittest
from unittest.mock import patch
import urllib.error

from curio.cli import main as cli_main
from curio.enrichment import (
    BookLookupQuery,
    BookMetadataFetcher,
    EnrichedMetadata,
    HostRequestPacer,
    clean_author,
    clean_isbn,
    clean_title,
    extract_author_candidates,
    is_valid_isbn,
    sanitize_description,
    titles_match,
)
from curio.excel import create_xlsx, find_reference_excel, read_xlsx, tag_excel_books
from curio.models import Book
from curio.storage import LibraryRepository


class _DummyChineseProvider:
    name = "cn_sru_mock"

    def __init__(self, responses: dict[str, EnrichedMetadata]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str | None]] = []

    def lookup(self, query: BookLookupQuery, *, stage: str, http_get: Any) -> EnrichedMetadata | None:
        self.calls.append((stage, query.isbn))
        if stage == "isbn" and query.isbn and query.isbn in self.responses:
            return self.responses[query.isbn]
        return None


class TestCatalogCleaning(unittest.TestCase):
    def test_clean_isbn_and_validation(self) -> None:
        self.assertTrue(is_valid_isbn("9787300200811"))
        self.assertTrue(is_valid_isbn("0152047379"))
        self.assertFalse(is_valid_isbn("0152047370"))
        self.assertTrue(is_valid_isbn("0306406152"))

        self.assertEqual(clean_isbn("978-7-30020081-1"), "9787300200811")
        self.assertEqual(clean_isbn("978-0-15-204737-5 (pbk.)"), "9780152047375")
        self.assertEqual(clean_isbn("978-0-06-085052-4 ; 0-06-085052-3"), "9780060850524")
        self.assertEqual(clean_isbn("0-306-40615-2"), "0306406152")
        self.assertEqual(clean_isbn("0-8044-2957-x"), "080442957X")

        # Excel 科学计数法：完整 13 位可恢复，截断失真必须拒绝
        self.assertEqual(clean_isbn("9.787300200811E+12"), "9787300200811")
        self.assertIsNone(clean_isbn("9.787E+12"))
        self.assertIsNone(clean_isbn(""))
        self.assertIsNone(clean_isbn("无书号"))

    def test_clean_title_handles_marc_punctuation_and_subtitles(self) -> None:
        self.assertEqual(clean_title("像数学家一样思考."), ("像数学家一样思考", "像数学家一样思考"))
        self.assertEqual(clean_title("卧底经济学.1"), ("卧底经济学", "卧底经济学"))
        self.assertEqual(
            clean_title("Artificial intelligence : building smarter machines"),
            (
                "Artificial intelligence: building smarter machines",
                "Artificial intelligence",
            ),
        )
        self.assertEqual(clean_title("地道风物：湘西"), ("地道风物：湘西", "地道风物"))
        # 不应破坏英文连字符词
        self.assertEqual(
            clean_title("Spider-Man: Homecoming"),
            ("Spider-Man: Homecoming", "Spider-Man"),
        )

    def test_clean_author_and_alternate_names(self) -> None:
        primary, alts = extract_author_candidates("(英)戴维·埃德蒙兹(David Edmonds)")
        self.assertEqual(primary, "戴维·埃德蒙兹")
        self.assertEqual(alts, ("David Edmonds",))

        self.assertEqual(clean_author("(德)克里斯蒂安·黑塞."), "克里斯蒂安·黑塞")
        self.assertEqual(clean_author("冰心 著"), "冰心")
        self.assertEqual(clean_author("Huxley, Aldous, 1894-1963."), "Aldous Huxley")
        self.assertEqual(clean_author("Wright, Anthony, 1948-"), "Anthony Wright")
        self.assertEqual(
            clean_author("McPherson, Stephanie Sammartino."),
            "Stephanie Sammartino McPherson",
        )

    def test_sanitize_description_and_title_matching(self) -> None:
        raw = "<p>A <b>bold</b> &amp; insightful<br/>story   about ecology.</p>"
        self.assertEqual(sanitize_description(raw), "A bold & insightful story about ecology.")

        self.assertTrue(titles_match("Brave New World", "Brave New World: A Novel"))
        self.assertTrue(titles_match("卧底经济学", "卧底经济学（珍藏版）"))
        self.assertFalse(titles_match("Brave New World", "1984"))
        self.assertFalse(titles_match("Art", "Artificial Intelligence"))


class TestBookMetadataFetcher(unittest.TestCase):
    def test_google_books_isbn_exact_hit_and_sqlite_cache_reuse(self) -> None:
        calls: list[str] = []

        def fake_http(url: str) -> dict[str, Any] | None:
            calls.append(url)
            if "googleapis.com" in url and "isbn%3A9780060850524" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "Brave New World",
                                "description": "<p>A classic dystopian novel exploring technology &amp; society.</p>",
                                "pageCount": 288,
                                "publishedDate": "2006-10-17",
                                "categories": ["Fiction", "Dystopian"],
                            }
                        }
                    ]
                }
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "meta_cache.sqlite3"
            with BookMetadataFetcher(cache_db=cache_path, http_get=fake_http) as fetcher:
                res1 = fetcher.fetch(
                    title="Brave New World",
                    author="Huxley, Aldous, 1894-1963.",
                    isbn="978-0-06-085052-4",
                )
            self.assertIsNotNone(res1)
            assert res1 is not None
            self.assertEqual(res1.source, "google_books")
            self.assertEqual(
                res1.description,
                "A classic dystopian novel exploring technology & society.",
            )
            self.assertEqual(res1.page_count, 288)
            self.assertEqual(res1.published_year, 2006)
            self.assertEqual(len(calls), 1)

            # 新实例读取同一 SQLite 缓存，不应再次触发网络请求
            with BookMetadataFetcher(cache_db=cache_path, http_get=fake_http) as fetcher2:
                res2 = fetcher2.fetch(isbn="9780060850524")
            self.assertEqual(res2, res1)
            self.assertEqual(len(calls), 1)

    def test_open_library_edition_to_work_fallback(self) -> None:
        def fake_http(url: str) -> dict[str, Any] | None:
            if "googleapis.com" in url:
                return {"items": []}
            if url == "https://openlibrary.org/isbn/9780152047375.json":
                return {
                    "title": "The Borrowers",
                    "number_of_pages": 192,
                    "publish_date": "2003",
                    "works": [{"key": "/works/OL262421W"}],
                }
            if url == "https://openlibrary.org/works/OL262421W.json":
                return {
                    "description": {
                        "type": "/type/text",
                        "value": "Miniature people live secretly beneath the floorboards of an English house.",
                    },
                    "subjects": ["Fantasy", "Juvenile fiction"],
                }
            return None

        with BookMetadataFetcher(cache_db=":memory:", http_get=fake_http) as fetcher:
            res = fetcher.fetch(
                title="The Borrowers",
                author="Norton, Mary.",
                isbn="978-0-15-204737-5 (pbk.)",
            )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.source, "open_library")
        self.assertIn("Miniature people", res.description)
        self.assertEqual(res.page_count, 192)
        self.assertEqual(res.published_year, 2003)

    def test_title_author_fallback_rejects_mismatched_title_and_uses_alt_author(self) -> None:
        requested_urls: list[str] = []

        def fake_http(url: str) -> dict[str, Any] | None:
            requested_urls.append(url)
            if "googleapis.com" in url and "isbn" in url:
                return {"items": []}
            if "openlibrary.org" in url:
                return None
            if "googleapis.com" in url and "David+Edmonds" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                # 故意放一条不匹配的书名排在前面，检验书名校验拦截
                                "title": "Completely Unrelated Ethics Handbook",
                                "description": "This unrelated book should be ignored by title validation.",
                            }
                        },
                        {
                            "volumeInfo": {
                                "title": "你会杀死那个胖子吗？",
                                "description": "通过电车难题深入浅出地探讨哲学伦理与道德困境的思想实验读物。",
                                "pageCount": 240,
                                "publishedDate": "2014",
                            }
                        },
                    ]
                }
            return None

        with BookMetadataFetcher(
            cache_db=":memory:",
            enable_wikipedia=False,
            http_get=fake_http,
        ) as fetcher:
            res = fetcher.fetch(
                title="你会杀死那个胖子吗",
                author="(英)戴维·埃德蒙兹(David Edmonds)",
                isbn="978-7-30020081-1",
            )

        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.source, "google_books")
        self.assertIn("哲学伦理", res.description)
        self.assertEqual(res.page_count, 240)
        self.assertTrue(any("David+Edmonds" in u for u in requested_urls))

    def test_wikipedia_fallback_validates_book_relevance_and_rejects_disambiguation(self) -> None:
        def fake_http(url: str) -> dict[str, Any] | None:
            if "wikipedia.org/api/rest_v1/page/summary/Brave_New_World" in url:
                return {
                    "type": "standard",
                    "title": "Brave New World",
                    "description": "1932 dystopian novel by Aldous Huxley",
                    "extract": "Brave New World is a dystopian novel by English author Aldous Huxley, written in 1931.",
                }
            if "wikipedia.org/api/rest_v1/page/summary/Mercury" in url:
                return {
                    "type": "disambiguation",
                    "title": "Mercury",
                    "extract": "Mercury may refer to a planet, an element, or several books.",
                }
            return None

        with BookMetadataFetcher(cache_db=":memory:", http_get=fake_http) as fetcher:
            ok = fetcher.fetch(title="Brave New World", author="Aldous Huxley")
            self.assertIsNotNone(ok)
            assert ok is not None
            self.assertEqual(ok.source, "wikipedia")
            self.assertIn("dystopian novel", ok.description)

            rejected = fetcher.fetch(title="Mercury", author="Someone")
            self.assertIsNone(rejected)

    def test_language_routing_uses_chinese_provider_only_for_chinese_books(self) -> None:
        cn_meta = EnrichedMetadata(
            description="中国国家图书馆 CNMARC 330 字段提取的中文内容提要，详细介绍湘西风土人情。",
            source="cn_sru_mock",
        )
        cn_provider = _DummyChineseProvider({"9787508657271": cn_meta})

        def fake_http(url: str) -> dict[str, Any] | None:
            if "isbn%3A9780060850524" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "Brave New World",
                                "description": "A dystopian classic about a futuristic world state.",
                            }
                        }
                    ]
                }
            return None

        with BookMetadataFetcher(
            cache_db=":memory:",
            chinese_providers=[cn_provider],
            http_get=fake_http,
        ) as fetcher:
            res_zh = fetcher.fetch(title="地道风物：湘西", isbn="978-7-50865727-1")
            res_en = fetcher.fetch(title="Brave New World", isbn="978-0-06-085052-4")

        self.assertEqual(res_zh, cn_meta)
        self.assertIsNotNone(res_en)
        assert res_en is not None
        self.assertEqual(res_en.source, "google_books")
        # 中文书命中 cn_provider，英文书不应调用 cn_provider
        self.assertEqual(cn_provider.calls, [("isbn", "9787508657271")])

    def test_negative_cache_and_ttl_expiration(self) -> None:
        call_count = 0

        def fake_http(_url: str) -> dict[str, Any] | None:
            nonlocal call_count
            call_count += 1
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "neg_cache.sqlite3"
            with BookMetadataFetcher(
                cache_db=cache_path,
                negative_ttl_seconds=3600,
                http_get=fake_http,
            ) as fetcher:
                self.assertIsNone(fetcher.fetch(isbn="9787300200811"))
                first_calls = call_count
                self.assertGreater(first_calls, 0)

                # 命中负缓存，不再重复发起请求
                self.assertIsNone(fetcher.fetch(isbn="9787300200811"))
                self.assertEqual(call_count, first_calls)

                # 强制刷新会重新发起请求
                self.assertIsNone(fetcher.fetch(isbn="9787300200811", force_refresh=True))
                self.assertGreater(call_count, first_calls)

            # 人工把缓存时间戳调早使其过期
            conn = sqlite3.connect(cache_path)
            conn.execute(
                "UPDATE book_metadata_cache SET updated_at = ?",
                (int(time.time()) - 7200,),
            )
            conn.commit()
            conn.close()

            before_expired = call_count
            with BookMetadataFetcher(
                cache_db=cache_path,
                negative_ttl_seconds=3600,
                http_get=fake_http,
            ) as fetcher2:
                self.assertIsNone(fetcher2.fetch(isbn="9787300200811"))
            self.assertGreater(call_count, before_expired)

    def test_request_pacer_reserves_separate_slots_per_host(self) -> None:
        pacer = HostRequestPacer()
        sleeps: list[float] = []
        with patch("curio.enrichment.time.monotonic", return_value=10.0):
            for host in ["a", "b", "a", "a", "b"]:
                pacer.wait(f"https://{host}.example/books", 0.25, sleeps.append)
        self.assertEqual(sleeps, [0.25, 0.5, 0.25])

    def test_http_429_exponential_backoff_retry(self) -> None:
        sleeps: list[float] = []
        attempts = 0

        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {
                        "items": [
                            {
                                "volumeInfo": {
                                    "title": "Retry Book",
                                    "description": "Successfully fetched after rate limit backoff retry.",
                                }
                            }
                        ]
                    }
                ).encode("utf-8")

        def fake_urlopen(_req: Any, timeout: float = 8.0) -> _FakeResp:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise urllib.error.HTTPError(
                    url="https://example.test",
                    code=429,
                    msg="Too Many Requests",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=None,
                )
            return _FakeResp()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with BookMetadataFetcher(
                cache_db=None,
                min_interval_sec=0.0,
                sleep_func=sleeps.append,
            ) as fetcher:
                res = fetcher.fetch(isbn="9780060850524")

        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(attempts, 2)
        self.assertEqual(sleeps, [1.5])

    def test_enrich_book_populates_description_pages_length_bucket_and_year(self) -> None:
        def fake_http(_url: str) -> dict[str, Any] | None:
            return {
                "items": [
                    {
                        "volumeInfo": {
                            "title": "深海行动",
                            "description": "初中生用 Python 追踪海洋塑料污染并守护生态环境的科学探究故事。",
                            "pageCount": 168,
                            "publishedDate": "2024-05-01",
                        }
                    }
                ]
            }

        book = Book(id="b99", title="深海行动", author="林海", isbn="978-7-30020081-1")
        with BookMetadataFetcher(cache_db=":memory:", http_get=fake_http) as fetcher:
            meta = fetcher.enrich_book(book)

        self.assertIsNotNone(meta)
        self.assertIn("塑料污染", book.description)
        self.assertEqual(book.format_info.page_count, 168)
        self.assertEqual(book.format_info.length_bucket, "中篇(50-200页)")
        self.assertEqual(book.year, 2024)

    def test_new_providers_douban_baidu_apple_archive_and_wiki_search(self) -> None:
        def fake_http(url: str) -> dict[str, Any] | None:
            if "book.douban.com/isbn/9787508657271/" in url:
                return {
                    "_html": (
                        '<span property="v:itemreviewed">地道风物·湘西</span>'
                        '<span class="pl">页数:</span> 280<br/>'
                        '<span class="pl">出版年:</span> 2016-1<br/>'
                        '<div id="link-report"><div class="all hidden"><div class="intro">'
                        "<p>中国国家地理原创团队倾力打造，深入探索湘西山水格局与地域人文历史。</p>"
                        "</div></div></div>"
                    )
                }
            if "baike.baidu.com" in url and "%E5%8D%A7%E5%BA%95%E7%BB%8F%E6%B5%8E%E5%AD%A6" in url:
                return {
                    "title": "卧底经济学",
                    "desc": "2009年中信出版社出版的图书",
                    "abstract": "《卧底经济学》通过日常生活中的咖啡定价、交通拥堵等现象深入浅出解读微观经济学原理。",
                    "card": [
                        {"name": "页数", "value": ["288页"]},
                        {"name": "出版时间", "value": ["2009年"]},
                    ],
                }
            if "baike.baidu.com" in url and "%E5%9C%B0%E9%81%93%E9%A3%8E%E7%89%A9" in url:
                # 自媒体词条非图书，应被 BaiduBaikeProvider 拦截
                return {
                    "title": "地道风物",
                    "desc": "地理类自媒体账号",
                    "abstract": "地道风物是专注地理风物报道的原创内容自媒体平台。",
                    "card": [{"name": "中文名", "value": ["地道风物"]}],
                }
            if "itunes.apple.com/search" in url and "British+politics" in url:
                return {
                    "results": [
                        {
                            "trackName": "British Politics: A Very Short Introduction",
                            "artistName": "Tony Wright",
                            "description": "<p>An authoritative introduction to the institutions and evolution of British politics.</p>",
                            "releaseDate": "2013-02-28T08:00:00Z",
                            "genres": ["Politics & Current Events"],
                        }
                    ]
                }
            if "archive.org/advancedsearch.php" in url and "9781420508628" in url:
                return {
                    "response": {
                        "docs": [
                            {
                                "title": "Comic art",
                                "description": [
                                    "112 pages : 24 cm",
                                    "A historical overview of comic art from early newspaper strips to modern graphic novels.",
                                ],
                                "date": "2013",
                                "subject": ["Comic books", "Art"],
                            }
                        ]
                    }
                }
            if "en.wikipedia.org/api/rest_v1/page/summary/The_Borrowers" in url and "series" not in url:
                return {"type": "disambiguation", "title": "The Borrowers", "extract": "May refer to..."}
            if "en.wikipedia.org/w/api.php" in url and "The+Borrowers" in url:
                return {"query": {"search": [{"title": "The Borrowers (book series)"}]}}
            if "en.wikipedia.org/api/rest_v1/page/summary/The_Borrowers_%28book_series%29" in url:
                return {
                    "type": "standard",
                    "title": "The Borrowers (book series)",
                    "description": "Series of children's fantasy novels by Mary Norton",
                    "extract": "The Borrowers is a series of children's fantasy novels by English author Mary Norton.",
                }
            return None

        with BookMetadataFetcher(cache_db=None, http_get=fake_http) as fetcher:
            r_douban = fetcher.fetch(title="地道风物：湘西", author="范亚昆", isbn="978-7-50865727-1")
            self.assertIsNotNone(r_douban)
            assert r_douban is not None
            self.assertEqual(r_douban.source, "douban_isbn")
            self.assertEqual(r_douban.page_count, 280)
            self.assertEqual(r_douban.published_year, 2016)

            r_baike = fetcher.fetch(title="卧底经济学.1", author="(英)蒂姆·哈福德")
            self.assertIsNotNone(r_baike)
            assert r_baike is not None
            self.assertEqual(r_baike.source, "baidu_baike")
            self.assertEqual(r_baike.page_count, 288)

            # 非图书自媒体词条不应被误命中
            self.assertIsNone(fetcher.fetch(title="地道风物", author="范亚昆"))

            r_apple = fetcher.fetch(
                title="British politics : a very short introduction",
                author="Wright, Anthony, 1948-",
            )
            self.assertIsNotNone(r_apple)
            assert r_apple is not None
            self.assertEqual(r_apple.source, "apple_books")
            self.assertIn("British politics", r_apple.description)

            r_archive = fetcher.fetch(
                title="Comic art",
                author="Uschan, Michael V., 1948-",
                isbn="978-1-42050862-8",
            )
            self.assertIsNotNone(r_archive)
            assert r_archive is not None
            self.assertEqual(r_archive.source, "internet_archive")
            self.assertNotIn("24 cm", r_archive.description)
            self.assertIn("graphic novels", r_archive.description)

            r_wiki = fetcher.fetch(title="The Borrowers", author="Norton, Mary.")
            self.assertIsNotNone(r_wiki)
            assert r_wiki is not None
            self.assertEqual(r_wiki.source, "wikipedia")
            self.assertIn("fantasy novels", r_wiki.description)


class TestEnrichmentIntegrationWithExcelAndCli(unittest.TestCase):
    def test_excel_enrichment_drives_tagging_and_writes_description_column(self) -> None:
        def fake_http(url: str) -> dict[str, Any] | None:
            if "isbn%3A9787300200811" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "海湾日记",
                                "description": "七年级学生在海洋生态调查中用 Python 分析塑料污染数据并探索人工智能应用。",
                                "pageCount": 170,
                                "publishedDate": "2023",
                            }
                        }
                    ]
                }
            if "isbn%3A9780060850524" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "灰烬之城",
                                "description": "故事发生在战争残酷与心理创伤笼罩下的反乌托邦社会。",
                                "pageCount": 310,
                            }
                        }
                    ]
                }
            if "isbn%3A9787508669656" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "线上覆盖验证书",
                                "description": "从线上图书数据库强制提取的经济学与商业思维经典读物简介。",
                                "pageCount": 260,
                            }
                        }
                    ]
                }
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            in_xlsx = Path(tmpdir) / "books_no_desc.xlsx"
            out_xlsx = Path(tmpdir) / "books_enriched.xlsx"
            create_xlsx(
                in_xlsx,
                headers=["书名", "作者", "ISBN", "内容简介"],
                rows=[
                    ["海湾日记", "林海", "978-7-30020081-1", ""],
                    ["灰烬之城", "陈明", "978-0-06-085052-4", ""],
                    ["线上覆盖验证书", "张华", "978-7-50866965-6", "本地旧备注信息"],
                ],
            )

            # 不允许关闭强制线上获取
            with self.assertRaises(ValueError):
                tag_excel_books(in_xlsx, out_xlsx, fetch_description=False)

            with BookMetadataFetcher(cache_db=None, http_get=fake_http) as fetcher:
                result = tag_excel_books(
                    in_xlsx,
                    out_xlsx,
                    metadata_fetcher=fetcher,
                    write_description_column="内容简介",
                    corpus=None,
                )

            self.assertEqual(result.tagged_rows, 3)
            self.assertEqual(result.enriched_rows, 3)
            self.assertTrue(all(e.online_lookup_attempted for e in result.entries))
            self.assertEqual(result.description_column, "内容简介")
            # 原表的「内容简介」原地更新，双语简介和标签另列保存。
            self.assertEqual(result.description_column_letter, "D")
            self.assertEqual(result.column_letter, "G")
            self.assertEqual(result.grade_column_letter, "I")

            # 第 1 行因线上简介命中了「人工智能」「计算机」「生态」等简洁双语标签
            row1 = result.entries[0]
            self.assertEqual(row1.description_source, "google_books")
            self.assertTrue(
                {
                    "人工智能(Artificial Intelligence)",
                    "计算机(Computer Science)",
                    "生态(Ecology)",
                }
                & set(row1.tags),
                f"期望线上简介触发对应标签，实际: {row1.tags}",
            )
            # 第 2 行因线上简介命中了「高年级慎读」护栏并标记馆员复核，但不混入关键词标签列
            row2 = result.entries[1]
            self.assertTrue(row2.needs_review)
            self.assertIn("反乌托邦(Dystopian)", row2.tags)
            self.assertNotIn("高年级慎读(Mature)", row2.tags)
            # 第 3 行即使 Excel 有本地备注，依然强制查询线上数据库并采用线上简介
            row3 = result.entries[2]
            self.assertEqual(row3.description_source, "google_books")
            self.assertIn("经济学与商业思维", row3.description)

            sheet = read_xlsx(out_xlsx)
            self.assertEqual(sheet.headers[4], "内容简介")
            self.assertEqual(sheet.header_list[4:], ["中文简介", "英文简介", "中文标签", "英文标签", "适合阅读年级"])
            self.assertEqual(sheet.rows[0].cells[5], row1.description)
            self.assertEqual(sheet.rows[0].cells[6], "")
            self.assertIn("塑料污染", sheet.rows[0].cells[4])
            self.assertIn("战争残酷", sheet.rows[1].cells[4])
            self.assertIn("经济学与商业思维", sheet.rows[2].cells[4])
            self.assertEqual(sheet.rows[0].cells[9], "G7")
            self.assertEqual(sheet.rows[1].cells[9], "G9,G10,G11,G12")
            self.assertEqual(sheet.rows[2].cells[9], "G9,G10,G11,G12")

            # 严格模式下若线上未命中简介应抛出 LookupError
            with BookMetadataFetcher(cache_db=None, http_get=lambda _u: None) as empty_fetcher:
                with self.assertRaises(LookupError):
                    tag_excel_books(
                        in_xlsx,
                        out_xlsx,
                        metadata_fetcher=empty_fetcher,
                        require_online_description=True,
                    )

            # 若原表没有简介列且指定 write_description_column=True，额外新增原文列。
            no_desc_col_xlsx = Path(tmpdir) / "books_minimal.xlsx"
            no_desc_out = Path(tmpdir) / "books_minimal_out.xlsx"
            create_xlsx(
                no_desc_col_xlsx,
                headers=["书名", "作者", "ISBN"],
                rows=[["海湾日记", "林海", "978-7-30020081-1"]],
            )
            with BookMetadataFetcher(cache_db=None, http_get=fake_http) as fetcher:
                res_min = tag_excel_books(
                    no_desc_col_xlsx,
                    no_desc_out,
                    metadata_fetcher=fetcher,
                    write_description_column=True,
                    corpus=None,
                )
            self.assertEqual(res_min.description_column_letter, "D")
            self.assertEqual(res_min.column_letter, "G")
            self.assertEqual(res_min.grade_column_letter, "I")
            min_sheet = read_xlsx(no_desc_out)
            self.assertEqual(min_sheet.headers[4], "内容简介")
            self.assertEqual(min_sheet.headers[7], "中文标签")
            self.assertEqual(min_sheet.headers[8], "英文标签")
            self.assertIn("塑料污染", min_sheet.rows[0].cells[4])
            self.assertEqual(min_sheet.rows[0].cells[9], "G7")

            # find_reference_excel 应忽略 *_tagged.xlsx 和临时锁文件，仅定位原始参考 Excel
            ref_dir = Path(tmpdir) / "ref_data"
            ref_dir.mkdir()
            raw_ref = ref_dir / "catalog.xlsx"
            create_xlsx(raw_ref, headers=["Title"], rows=[["Sample"]])
            create_xlsx(ref_dir / "catalog_tagged.xlsx", headers=["Title"], rows=[["Sample"]])
            (ref_dir / "~$catalog.xlsx").write_bytes(b"lock")
            self.assertEqual(find_reference_excel(ref_dir), raw_ref)

    def test_cli_lookup_add_book_auto_tag_and_tag_excel_with_enrichment(self) -> None:
        def fake_http_get_json(_self: BookMetadataFetcher, url: str) -> dict[str, Any] | None:
            if "9787300200811" in url:
                return {
                    "items": [
                        {
                            "volumeInfo": {
                                "title": "海洋微塑料追踪",
                                "description": "七年级学生合作研究海洋生态与塑料污染，用 Python 进行数据分析。",
                                "pageCount": 160,
                                "publishedDate": "2024",
                            }
                        }
                    ]
                }
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "library.json"
            cache_path = Path(tmpdir) / "cache.sqlite3"
            in_xlsx = Path(tmpdir) / "in.xlsx"
            out_xlsx = Path(tmpdir) / "out.xlsx"
            create_xlsx(
                in_xlsx,
                headers=["Title", "Author", "ISBN"],
                rows=[["海洋微塑料追踪", "林海", "978-7-30020081-1"]],
            )

            with patch.object(BookMetadataFetcher, "_http_get_json", fake_http_get_json):
                # 1) curio lookup
                buf_lookup = io.StringIO()
                with redirect_stdout(buf_lookup):
                    code_lookup = cli_main(
                        [
                            "--db",
                            str(db_path),
                            "lookup",
                            "--isbn",
                            "978-7-30020081-1",
                            "--model",
                            "router",
                            "--cache-db",
                            str(cache_path),
                        ]
                    )
                self.assertEqual(code_lookup, 0)
                self.assertIn("命中数据源: google_books", buf_lookup.getvalue())
                self.assertIn("塑料污染", buf_lookup.getvalue())

                # 缺少参数应报错返回 1
                err_buf = io.StringIO()
                with redirect_stderr(err_buf):
                    bad_lookup = cli_main(["--db", str(db_path), "lookup"])
                self.assertEqual(bad_lookup, 1)

                # 2) curio add-book（默认强制访问线上数据库，无需 --fetch-description）
                buf_add = io.StringIO()
                with redirect_stdout(buf_add):
                    code_add = cli_main(
                        [
                            "--db",
                            str(db_path),
                            "add-book",
                            "--id",
                            "b90",
                            "--title",
                            "海洋微塑料追踪",
                            "--author",
                            "林海",
                            "--isbn",
                            "978-7-30020081-1",
                            "--model",
                            "router",
                            "--auto-tag",
                        ]
                    )
                self.assertEqual(code_add, 0)
                self.assertIn("已从线上数据库 [google_books] 获取书籍简介", buf_add.getvalue())

                repo = LibraryRepository.load_or_create_sample(db_path)
                b90 = repo.get_book("b90")
                self.assertIsNotNone(b90)
                assert b90 is not None
                self.assertIn("塑料污染", b90.description)
                self.assertEqual(b90.format_info.page_count, 160)
                self.assertEqual(b90.year, 2024)
                self.assertIn("生态", b90.subjects.genres)
                self.assertEqual(b90.ib.pyp_themes, [])

                # 3) curio auto-tag（默认强制访问线上数据库，无需 --fetch-description）
                repo.upsert_book(
                    Book(id="b91", title="海洋微塑料追踪", author="林海", isbn="978-7-30020081-1")
                )
                repo.save()
                buf_auto = io.StringIO()
                with redirect_stdout(buf_auto):
                    code_auto = cli_main(
                        [
                            "--db",
                            str(db_path),
                            "auto-tag",
                            "--book",
                            "b91",
                            "--model",
                            "router",
                            "--apply",
                        ]
                    )
                self.assertEqual(code_auto, 0)
                self.assertIn("获取线上简介", buf_auto.getvalue())
                b91 = LibraryRepository.load_or_create_sample(db_path).get_book("b91")
                assert b91 is not None
                self.assertIn("塑料污染", b91.description)

                # 4) curio tag-excel（默认强制访问线上数据库且不生成本地缓存/JSON，仅以 Excel 为参考信息）
                buf_excel = io.StringIO()
                with redirect_stdout(buf_excel):
                    code_excel = cli_main(
                        [
                            "--db",
                            str(Path(tmpdir) / "unused_library.json"),
                            "tag-excel",
                            str(in_xlsx),
                            "-o",
                            str(out_xlsx),
                            "--model",
                            "router",
                            "--write-description",
                        ]
                    )
                self.assertEqual(code_excel, 0)
                self.assertFalse((Path(tmpdir) / "unused_library.json").exists())
                self.assertIn("线上简介获取：成功命中 1/1 条记录", buf_excel.getvalue())
                self.assertIn("简介回写列 D（内容简介）", buf_excel.getvalue())
                out_sheet = read_xlsx(out_xlsx)
                self.assertEqual(out_sheet.headers[4], "内容简介")
                self.assertEqual(out_sheet.headers[7], "中文标签")
                self.assertEqual(out_sheet.headers[8], "英文标签")
                self.assertIn("塑料污染", out_sheet.rows[0].cells[4])
                self.assertEqual(out_sheet.rows[0].cells[9], "G7")


if __name__ == "__main__":
    unittest.main()
