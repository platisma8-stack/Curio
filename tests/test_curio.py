"""Curio（奇阅）IB K-12 六维图书打标签、安全分级护栏与推荐系统测试套件。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from curio.cli import main as cli_main
from curio.enrichment import BookMetadataFetcher
from curio.models import (
    Book,
    FormatEffortProfile,
    ReadabilityProfile,
    ReaderProfile,
    RecommendationFilter,
)
from curio.recommender import BookRecommender
from curio.sample_data import (
    create_sample_books,
    create_sample_ratings,
    create_sample_readers,
)
from curio.storage import LibraryRepository
from curio.tagging import (
    BookTagOutput,
    BookTagger,
    OpenTopic,
    fold_redundant_tags,
    tags_conflict,
    validate_open_topic,
)
from curio.taxonomy import (
    ALL_GENRES,
    export_taxonomy_json_schema,
    format_academic_summary,
    format_bilingual_tag,
    format_junior_badges,
    parse_lexile,
)


class TestTaxonomyAndModels(unittest.TestCase):
    def test_parse_lexile_prefixes_and_measures(self) -> None:
        hl = parse_lexile("hl620l")
        self.assertIsNotNone(hl)
        assert hl is not None
        self.assertEqual(hl.raw, "HL620L")
        self.assertEqual(hl.prefix, "HL")
        self.assertEqual(hl.measure, 620)

        ad = parse_lexile("AD460L")
        assert ad is not None
        self.assertEqual(ad.prefix, "AD")
        self.assertEqual(ad.measure, 460)

        br = parse_lexile("BR120L")
        assert br is not None
        self.assertEqual(br.prefix, "BR")
        self.assertEqual(br.measure, -120)

        self.assertIsNone(parse_lexile("invalid-lexile"))

    def test_sample_library_strictly_conforms_to_controlled_vocabularies(self) -> None:
        tagger = BookTagger()
        books = create_sample_books()
        self.assertEqual(len(books), 24)
        for book in books:
            errors = tagger.validate_book_controlled_tags(book)
            self.assertEqual(
                errors,
                [],
                f"示例图书 {book.id}《{book.title}》存在非受控词表错误: {errors}",
            )

    def test_role_views_and_json_schema_export(self) -> None:
        books = {b.id: b for b in create_sample_books()}
        junior_badges = format_junior_badges(books["b06"])
        self.assertTrue(any("爆笑" in b and "Laugh Out Loud" in b for b in junior_badges))

        academic_text = format_academic_summary(books["b15"])
        self.assertIn("高年级慎读(Mature)", academic_text)
        self.assertIn("TOK:自然科学(Natural Sciences)", academic_text)
        self.assertIn("地球往事#1·强连贯", academic_text)

        self.assertEqual(format_bilingual_tag("哲学"), "哲学(Philosophy)")
        self.assertEqual(format_bilingual_tag("大声朗读(Read-Aloud)"), "大声朗读(Read-Aloud)")
        self.assertEqual(format_bilingual_tag("G6-G8"), "G6-G8")
        # 受控主题词表均简洁无“与”拼接词
        self.assertFalse(any("与" in g for g in ALL_GENRES))

        schema = export_taxonomy_json_schema()
        self.assertEqual(schema["title"], "CurioBookTagSchema")
        self.assertIn("subjects", schema["properties"])
        self.assertIn("readability", schema["properties"])
        self.assertIn("ib", schema["properties"])


class TestBookTagger(unittest.TestCase):
    def setUp(self) -> None:
        self.tagger = BookTagger()
        self.corpus = create_sample_books()

    def test_bilingual_synonym_normalization_and_dimension_routing(self) -> None:
        book = Book(id="t1", title="测试探究书", author="作者", language="en")
        self.assertEqual(book.language, "英文原版")

        self.tagger.add_tags(
            book,
            [
                "who we are",
                "caring",
                "sci-fi",
                "sel",
                "graphic novel",
                "海洋塑料微粒",
            ],
        )
        self.assertIn("我们是谁", book.ib.pyp_themes)
        self.assertIn("懂得关爱", book.ib.learner_profile)
        self.assertIn("科幻", book.subjects.genres)
        self.assertEqual(book.subjects.fiction_type, "虚构")
        self.assertIn("SEL社交情感支持", book.operations.scenarios)
        self.assertEqual(book.format_info.book_format, "图像小说/漫画")
        self.assertIn("海洋塑料微粒", book.subjects.micro_topics)

        # 按英文别名或完整双语标签移除同样能清理对应结构化维度
        self.assertEqual(self.tagger.normalize_tag("哲学(Philosophy)"), "哲学")
        self.assertEqual(self.tagger.normalize_tag("经济学"), "经济")
        self.assertEqual(self.tagger.normalize_tag("管理"), "商业")
        self.tagger.remove_tags(book, ["science fiction", "我们是谁(Who We Are)"])
        self.assertNotIn("科幻", book.subjects.genres)
        self.assertNotIn("我们是谁", book.ib.pyp_themes)

    def test_fold_redundant_tags_splits_and_dedups_similar_shared_fields_and_caps_at_five(self) -> None:
        # 1) 含“与”拼接词拆分为独立简洁标签
        self.assertEqual(fold_redundant_tags(["政治与社会", "校园与成长"]), ["政治", "社会", "校园", "成长"])
        self.assertEqual(fold_redundant_tags(["地理与地域文化"]), ["地理", "地域文化"])
        self.assertEqual(fold_redundant_tags(["海洋生态与塑料污染"]), ["海洋生态", "塑料污染"])

        # 2) 意思相似仅保留其中一个（含拆分后再去重）
        self.assertEqual(fold_redundant_tags(["经济与商业", "商业与管理", "经济", "管理"]), ["经济"])
        self.assertEqual(fold_redundant_tags(["天文与宇宙", "航天"]), ["天文"])
        self.assertEqual(fold_redundant_tags(["推理", "悬疑"]), ["推理"])
        self.assertEqual(fold_redundant_tags(["哲学思辨", "哲学", "变化", "联系", "功能"]), ["哲学"])

        # 3) 带有相同字段仅保留最核心/最简洁的 1 个
        self.assertTrue(tags_conflict("数学", "数学思维"))
        self.assertTrue(tags_conflict("政治", "英国政治"))
        self.assertTrue(tags_conflict("人工智能", "人工智能风险"))
        self.assertFalse(tags_conflict("地理", "地域文化"))
        self.assertEqual(fold_redundant_tags(["数学思维", "数学"]), ["数学"])
        self.assertEqual(fold_redundant_tags(["政治", "英国政治"]), ["政治"])
        self.assertEqual(
            fold_redundant_tags(["计算机", "人工智能", "人工智能风险(Artificial Intelligence Risks)"]),
            ["计算机", "人工智能"],
        )
        self.assertEqual(fold_redundant_tags(["历史", "历史小说"]), ["历史"])

        # 4) 每本书最多五个标签（即便传入 max_tags=10）
        self.assertEqual(
            len(fold_redundant_tags(["哲学", "伦理", "历史", "政治", "社会", "艺术", "设计"], max_tags=10)),
            5,
        )

    def test_auto_tag_infers_metadata_cues_safety_review_and_optional_age_gated_ib(self) -> None:
        book = Book(
            id="t2",
            title="战火中的人工智能伦理手记",
            author="测试作者",
            description="在战争残酷与心理创伤背景下，青年科学家用 Python 剖析神经网络算法偏见与科技伦理。",
            readability=ReadabilityProfile(interest_levels=["G9-G10"], lexile="HL680L"),
            format_info=FormatEffortProfile(page_count=180),
        )
        suggestions = self.tagger.auto_tag_book(book, corpus=self.corpus, max_tags=10)
        suggested_map = {s.tag: s for s in suggestions}

        # 默认不输出 IB 标签；蓝思 HL 前缀触发 Hi-Lo 场景，页数自动推导中篇负荷
        self.assertEqual(book.format_info.length_bucket, "中篇(50-200页)")
        self.assertIn("Hi-Lo(高兴趣低难度)", suggested_map)
        self.assertIn("计算机", book.subjects.genres)
        self.assertIn("人工智能", book.subjects.micro_topics)
        self.assertLessEqual(len(book.keyword_tags()), 5)
        self.assertEqual(book.ib.pyp_themes, [])
        self.assertEqual(book.ib.myp_global_contexts, [])

        # 战争残酷与心理创伤应触发高年级慎读，且强制标记馆员人工复核
        self.assertEqual(book.readability.content_advisory, "高年级慎读")
        self.assertTrue(suggested_map["高年级慎读"].needs_review)

        # 显式开启 include_ib=True 时按学段互斥：中学书目严禁输出 PYP 标签，但允许 MYP/TOK
        self.tagger.auto_tag_book(book, max_tags=10, include_ib=True)
        self.assertEqual(book.ib.pyp_themes, [])
        self.assertEqual(book.ib.pyp_concepts, [])
        self.assertTrue({"科学与技术创新", "公平与发展"} & set(book.ib.myp_global_contexts))

    def test_dimension_statistics(self) -> None:
        dim_stats = BookTagger.dimension_statistics(self.corpus)
        self.assertIn("ib", dim_stats)
        self.assertTrue(len(dim_stats["ib"]) > 0)
        self.assertTrue(len(dim_stats["readability"]) > 0)

    def test_llm_structured_tagging_schema_evidence_and_guardrail(self) -> None:
        # 1) 受控枚举强校验：拒绝词表外乱造标签、非主题 IB/空泛词及超出 G6–G12 范围的阅读年级
        with self.assertRaises(ValidationError):
            BookTagOutput.model_validate(
                {
                    "controlled_tags": [
                        {"tag": "词表外乱造标签", "confidence": 0.9, "evidence": "原文"}
                    ]
                }
            )
        with self.assertRaises(ValidationError):
            BookTagOutput.model_validate({"reading_grades": ["G5"]})
        for bad_topic in (
            "电车难题：少数人牺牲有必要吗",
            "科学与技术",
            "失家与迁徙",
            "被迫迁徙",
            "咖啡店选址",
            "变化",
            "功能",
        ):
            self.assertIsNotNone(validate_open_topic(bad_topic))
            with self.assertRaises(ValidationError):
                OpenTopic(zh=bad_topic, en="Bad Topic", confidence=0.9, evidence="原文")

        # 2) OutputGuardrail 拦截相似/同字段冲突标签并触发重试，重试后输出干净标签
        saw_retry = False

        def fake_tagger_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal saw_retry
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, (RetryPromptPart, ToolReturnPart)) and (
                            "相同字段" in str(part.content) or "属于受控词表" in str(part.content)
                        ):
                            saw_retry = True

            if not saw_retry:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=info.output_tools[0].name,
                            args={
                                "insufficient_context": False,
                                "content_advisory": "高年级慎读",
                                "advisory_evidence": "描写极权监控与社会压迫",
                                "controlled_tags": [
                                    {"tag": "反乌托邦", "confidence": 0.95, "evidence": "极权监控下的未来社会"},
                                    {"tag": "经典文学", "confidence": 0.85, "evidence": "反乌托邦文学代表作"},
                                ],
                                "micro_topics": [
                                    # 与已选标签“经典文学”共享字段“文学”，应被 OutputGuardrail 拦截并要求重试
                                    {
                                        "zh": "现代文学",
                                        "en": "Modern Literature",
                                        "confidence": 0.8,
                                        "evidence": "现代文学代表作",
                                    }
                                ],
                            },
                        )
                    ]
                )

            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args={
                            "insufficient_context": False,
                            "content_advisory": "高年级慎读",
                            "advisory_evidence": "描写极权监控与社会压迫",
                            "reading_grades": ["G11", "G9", "G10", "G9"],
                            "controlled_tags": [
                                {"tag": "反乌托邦", "confidence": 0.95, "evidence": "极权监控下的未来社会"},
                                # 无原文依据与低置信度标签应被过滤
                                {"tag": "幽默", "confidence": 0.90, "evidence": "   "},
                                {"tag": "奇幻", "confidence": 0.10, "evidence": "微弱线索"},
                            ],
                            "micro_topics": [
                                {
                                    "zh": "极权监控",
                                    "en": "Totalitarian Surveillance",
                                    "confidence": 0.88,
                                    "evidence": "描写极权监控与社会压迫",
                                },
                                {
                                    "zh": "人工智能",
                                    "en": "AI",
                                    "confidence": 0.75,
                                    "evidence": "监控算法与系统控制",
                                },
                            ],
                        },
                    )
                ]
            )

        tagger = BookTagger(model=FunctionModel(fake_tagger_llm, model_name="mock-tag-llm"))
        book = Book(
            id="t_llm",
            title="1984",
            author="George Orwell",
            language="英文原版",
            description="一部描写极权监控与社会压迫、引发对权力与人性深刻反思的未来社会小说。",
            readability=ReadabilityProfile(lexile="HL640L"),
        )
        suggestions = tagger.auto_tag_book(book, max_tags=6, min_score=0.25)
        by_tag = {s.tag: s for s in suggestions}

        self.assertTrue(saw_retry, "OutputGuardrail 应拦截带有相同字段的冲突标签并触发重试")
        self.assertIn("反乌托邦", by_tag)
        self.assertEqual(by_tag["反乌托邦"].matched_keywords, ("极权监控下的未来社会",))
        self.assertIn("极权监控(Totalitarian Surveillance)", book.subjects.micro_topics)
        self.assertIn("人工智能", book.subjects.micro_topics)
        self.assertEqual(format_bilingual_tag("人工智能"), "人工智能(Artificial Intelligence)")
        self.assertIn("Hi-Lo(高兴趣低难度)", by_tag)
        self.assertNotIn("幽默", by_tag)
        self.assertNotIn("奇幻", by_tag)
        self.assertEqual(book.readability.content_advisory, "高年级慎读")
        self.assertEqual(book.readability.reading_grades, ["G9", "G10", "G11"])
        self.assertTrue(by_tag["高年级慎读"].needs_review)
        self.assertEqual(tagger.validate_book_controlled_tags(book), [])

    def test_llm_structured_tagging_refusal_and_empty_description(self) -> None:
        calls = 0

        def refusing_llm(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args={
                            "insufficient_context": True,
                            "controlled_tags": [
                                {"tag": "科幻", "confidence": 0.9, "evidence": "臆测"}
                            ],
                        },
                    )
                ]
            )

        tagger = BookTagger(model=FunctionModel(refusing_llm, model_name="mock-refuse-llm"))

        # 空简介直接跳过 LLM 调用
        empty_book = Book(id="t_empty", title="无简介书", author="作者", description="")
        self.assertEqual(tagger.suggest_tags(empty_book), [])
        self.assertEqual(calls, 0)

        # 低信息量营销简介由 LLM 显式拒答，不输出臆测标签与阅读年级
        fluff_book = Book(id="t_fluff", title="神秘畅销书", author="作者", description="全球热销百万册，年度必读！")
        self.assertEqual(tagger.auto_tag_book(fluff_book), [])
        self.assertEqual(fluff_book.readability.reading_grades, [])
        self.assertEqual(calls, 1)


class TestK12BookRecommender(unittest.TestCase):
    def setUp(self) -> None:
        self.books = create_sample_books()
        self.readers = create_sample_readers()
        self.ratings = create_sample_ratings()
        self.recommender = BookRecommender(self.books, self.ratings, self.readers)

    def test_safety_guardrail_blocks_high_advisory_and_cross_age_mismatch_for_primary(
        self,
    ) -> None:
        # leo_g4 是四年级英语牛娃（蓝思 900L），喜欢工程与奇幻
        recs = self.recommender.recommend_for_user("leo_g4", top_k=10)
        rec_ids = {r.book.id for r in recs}

        # 绝不能出现高年级慎读图书（如 b15《三体》、b18 低蓝思但涉战争的 Persepolis）
        for r in recs:
            self.assertNotEqual(
                r.book.readability.content_advisory,
                "高年级慎读",
                f"小学生不应获推高敏书籍: {r.book.title}",
            )
        self.assertNotIn("b15", rec_ids)
        self.assertNotIn("b18", rec_ids)
        # 也不应出现纯 G11-G12 学术专著（如 b20 Thinking, Fast and Slow）
        self.assertNotIn("b20", rec_ids)
        # 应包含适龄的《哈利·波特2》(b10)、《火星救援》(b14) 或《隐藏人物青少版》(b24)
        self.assertTrue({"b10", "b14", "b24"} & rec_ids)

    def test_kg_guardrail_only_allows_all_ages_safe_books(self) -> None:
        kg_reader = ReaderProfile(user_id="tim_kg", role="primary_student", grade="KG")
        recs = self.recommender.recommend_for_user("tim_kg", top_k=10, reader=kg_reader)
        self.assertTrue(len(recs) >= 2)
        for r in recs:
            self.assertEqual(r.book.readability.content_advisory, "全龄安全")

    def test_eal_middle_school_student_gets_hilo_not_baby_picture_books(self) -> None:
        # maya_g8 是八年级 EAL 学生（蓝思 580L），已读完 Harry Potter #1 (b09)
        recs = self.recommender.recommend_for_user("maya_g8", top_k=6)
        rec_ids = [r.book.id for r in recs]

        # 不应出现 KG / G1-G2 低幼绘本（b01 毛毛虫、b02 石头汤）
        self.assertNotIn("b01", rec_ids)
        self.assertNotIn("b02", rec_ids)
        # 不应跳册推荐 Harry Potter #5 (b11)，而应优先续推 Harry Potter #2 (b10)
        self.assertIn("b10", rec_ids[:2])
        self.assertNotIn("b11", rec_ids)
        # 应召回高心智兴趣、低语言难度的 Ghost (b12, HL620L) 或 New Kid (b13, GN320L)
        self.assertTrue({"b12", "b13"} & set(rec_ids))

    def test_series_continuity_prevents_skipping_and_boosts_sequel(self) -> None:
        # 未读过《三体》系列的 DP 新生检索硬核科幻时，只会出现第1册(b15)，不会直接跳推第2册(b16)
        dp_new = ReaderProfile(user_id="dp_new", role="dp_student", grade="G11")
        tag_recs = self.recommender.recommend_by_tags(
            ["sci-fi"], top_k=10, reader=dp_new
        )
        tag_rec_ids = {r.book.id for r in tag_recs}
        self.assertIn("b15", tag_rec_ids)
        self.assertNotIn("b16", tag_rec_ids)

        # 而已读完第1册(b15)的 sophia_dp11 个性化推荐中，第2册《三体II：黑暗森林》(b16) 排在前列且带续推理由
        sophia_recs = self.recommender.recommend_for_user("sophia_dp11", top_k=4)
        sophia_ids = [r.book.id for r in sophia_recs]
        self.assertIn("b16", sophia_ids[:2])
        b16_rec = next(r for r in sophia_recs if r.book.id == "b16")
        self.assertTrue(any("系列连载续推" in reason for reason in b16_rec.reasons))

        # 以书推书：查询 Harry Potter #1 (b09) 时，#2 (b10) 得分显著高于 #5 (b11)
        sim_recs = self.recommender.recommend_similar_books("b09", top_k=5)
        self.assertEqual(sim_recs[0].book.id, "b10")

    def test_ib_curriculum_filters_and_hidden_gems_boost(self) -> None:
        # 教师筛选 PYP 超学科主题「共享地球」+ 沧海遗珠
        flt = RecommendationFilter(
            pyp_themes=("共享地球",),
            discover_hidden_gems=True,
        )
        recs = self.recommender.recommend_by_tags(["sharing the planet"], filters=flt)
        self.assertTrue(len(recs) >= 1)
        self.assertEqual(recs[0].book.id, "b08")
        self.assertTrue(any("沧海遗珠" in reason for reason in recs[0].reasons))

        # DP 学生筛选 TOK + EE 一手研究数据
        dp_flt = RecommendationFilter(
            tok_only=True,
            ee_depth="一手史料/研究数据",
        )
        dp_recs = self.recommender.recommend_by_tags([], filters=dp_flt)
        self.assertEqual([r.book.id for r in dp_recs], ["b20"])


class TestStorageAndCli(unittest.TestCase):
    def test_repository_roundtrip_and_cli_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "library.json"
            schema_path = Path(tmpdir) / "schema.json"

            repo = LibraryRepository.load_or_create_sample(db_path)
            self.assertTrue(db_path.exists())
            self.assertEqual(len(repo.list_books()), 24)
            self.assertEqual(len(repo.list_readers()), 6)

            # 导出 JSON Schema
            buf_schema = io.StringIO()
            with redirect_stdout(buf_schema):
                code_schema = cli_main(
                    ["--db", str(db_path), "schema", "--output", str(schema_path)]
                )
            self.assertEqual(code_schema, 0)
            loaded_schema = json.loads(schema_path.read_text(encoding="utf-8"))
            self.assertIn("ib", loaded_schema["properties"])

            # 通过 CLI 录入新书并自动打六维标签（Mock 线上查询避免测试发起真实外网请求）
            buf_add = io.StringIO()
            with patch.object(BookMetadataFetcher, "_http_get_json", return_value=None):
                with redirect_stdout(buf_add):
                    code_add = cli_main(
                        [
                            "--db",
                            str(db_path),
                            "add-book",
                            "--title",
                            "Python 人工智能与海洋生态探究",
                            "--author",
                            "林致远",
                            "--description",
                            "面向初中生的跨学科探究读物，用 Python 分析海洋生态与塑料污染数据。",
                            "--interest",
                            "G6-G8",
                            "--pages",
                            "160",
                            "--model",
                            "router",
                            "--auto-tag",
                        ]
                    )
            self.assertEqual(code_add, 0)
            self.assertIn("已保存图书 [b25]", buf_add.getvalue())

            # 分维度标签统计与推荐演示均可正常执行
            buf_demo = io.StringIO()
            with redirect_stdout(buf_demo):
                code_tags = cli_main(["--db", str(db_path), "tags", "--by-dimension"])
                code_demo = cli_main(["--db", str(db_path), "demo"])
            self.assertEqual(code_tags, 0)
            self.assertEqual(code_demo, 0)
            self.assertIn("分维度标签统计", buf_demo.getvalue())
            self.assertIn("趣味徽章", buf_demo.getvalue())

            # 重新加载验证结构化字段持久化完整（不自动污染 PYP 标签）
            reloaded = LibraryRepository.load_or_create_sample(db_path)
            b25 = reloaded.get_book("b25")
            self.assertIsNotNone(b25)
            assert b25 is not None
            self.assertEqual(b25.format_info.length_bucket, "中篇(50-200页)")
            self.assertIn("生态", b25.subjects.genres)
            self.assertEqual(b25.ib.pyp_themes, [])

    def test_readonly_cli_commands_do_not_generate_library_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "library.json"
            self.assertFalse(db_path.exists())

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli_main(["--db", str(db_path), "list"]), 0)
                self.assertEqual(cli_main(["--db", str(db_path), "tags"]), 0)
                self.assertEqual(cli_main(["--db", str(db_path), "readers"]), 0)
                self.assertEqual(cli_main(["--db", str(db_path), "demo"]), 0)
                self.assertEqual(cli_main(["--db", str(db_path), "schema"]), 0)

            self.assertFalse(
                db_path.exists(),
                "只读 CLI 命令不应自动在磁盘上生成 library.json",
            )


if __name__ == "__main__":
    unittest.main()
