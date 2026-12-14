"""命令行界面（CLI）：支持图书编目、自动主题打标、多角色视图与安全分级推荐。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from curio.enrichment import (
    DEFAULT_CACHE_DB_PATH,
    BookLookupQuery,
)
from curio.excel import DEFAULT_EXCEL_WORKERS, tag_excel_books
from curio.harness_enrichment import BookMetadataHarness, load_curio_env
from curio.models import (
    Book,
    FormatEffortProfile,
    IBCurriculumProfile,
    Rating,
    ReadabilityProfile,
    ReaderProfile,
    Recommendation,
    RecommendationFilter,
    SubjectTopicProfile,
)
from curio.recommender import BookRecommender
from curio.storage import LibraryRepository
from curio.tagging import BookTagger
from curio.taxonomy import (
    DIMENSION_LABELS,
    export_taxonomy_json_schema,
    format_academic_summary,
    format_bilingual_tag,
    format_junior_badges,
)
from curio.usage import BookUsageItem, TokenUsage, format_usage_report

DEFAULT_DB_PATH = Path("data") / "library.json"


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]


def _resolve_view_mode(view_arg: str, reader: ReaderProfile | None = None) -> str:
    if view_arg != "auto":
        return view_arg
    if reader is None:
        return "standard"
    if reader.role == "primary_student":
        return "junior"
    if reader.role in ("dp_student", "teacher"):
        return "academic"
    return "standard"


def _build_filter_from_args(args: argparse.Namespace) -> RecommendationFilter | None:
    flt = RecommendationFilter(
        grade=getattr(args, "grade", None),
        max_advisory=getattr(args, "advisory", None),
        lexile_min=getattr(args, "lexile_min", None),
        lexile_max=getattr(args, "lexile_max", None),
        languages=tuple(_parse_csv(getattr(args, "language", None))),
        book_formats=tuple(_parse_csv(getattr(args, "format", None))),
        pyp_themes=tuple(_parse_csv(getattr(args, "pyp_theme", None))),
        pyp_concepts=tuple(_parse_csv(getattr(args, "pyp_concept", None))),
        myp_contexts=tuple(_parse_csv(getattr(args, "myp_context", None))),
        dp_subjects=tuple(_parse_csv(getattr(args, "dp_subject", None))),
        tok_only=bool(getattr(args, "tok", False)),
        ee_depth=getattr(args, "ee_depth", None),
        learner_profile=tuple(_parse_csv(getattr(args, "learner_profile", None))),
        moods=tuple(_parse_csv(getattr(args, "mood", None))),
        scenarios=tuple(_parse_csv(getattr(args, "scenario", None))),
        discover_hidden_gems=bool(getattr(args, "hidden_gems", False)),
    )
    has_any = any(
        (
            flt.grade,
            flt.max_advisory,
            flt.lexile_min is not None,
            flt.lexile_max is not None,
            flt.languages,
            flt.book_formats,
            flt.pyp_themes,
            flt.pyp_concepts,
            flt.myp_contexts,
            flt.dp_subjects,
            flt.tok_only,
            flt.ee_depth,
            flt.learner_profile,
            flt.moods,
            flt.scenarios,
            flt.discover_hidden_gems,
        )
    )
    return flt if has_any else None


def _format_book_line(book: Book, view: str = "standard") -> str:
    year_part = f" ({book.year})" if book.year else ""
    if view == "junior":
        badges = " ".join(format_junior_badges(book))
        return f"[{book.id}] 《{book.title}》 - {book.author}{year_part}\n     趣味看点: {badges}"
    if view == "academic":
        summary = format_academic_summary(book)
        topics = ", ".join(
            map(format_bilingual_tag, book.subjects.micro_topics or book.subjects.genres)
        )
        return (
            f"[{book.id}] 《{book.title}》 - {book.author}{year_part}\n"
            f"     {summary}\n"
            f"     题材与探究母题: {topics or '未标注'}"
        )
    levels = "/".join(book.readability.interest_levels) or "全学段"
    tags_str = ", ".join(map(format_bilingual_tag, book.all_tags()[:6])) or "未打标"
    return (
        f"[{book.id}] 《{book.title}》 - {book.author}{year_part} "
        f"[{levels} | {format_bilingual_tag(book.readability.content_advisory)}] | 标签: {tags_str}"
    )


def _print_recommendations(recs: list[Recommendation], view: str = "standard") -> None:
    if not recs:
        print("暂无符合条件的推荐结果。")
        return
    for idx, rec in enumerate(recs, start=1):
        book = rec.book
        print(
            f"{idx}. [{book.id}] 《{book.title}》 - {book.author} "
            f"(综合分: {rec.score:.3f})"
        )
        if view == "junior":
            print(f"   趣味徽章: {'  '.join(format_junior_badges(book))}")
        elif view == "academic":
            print(f"   课程与分级: {format_academic_summary(book)}")
            if book.subjects.micro_topics:
                print(
                    f"   探究微主题: {', '.join(map(format_bilingual_tag, book.subjects.micro_topics))}"
                )
        else:
            levels = "/".join(book.readability.interest_levels) or "全学段"
            lex_part = f" · {book.readability.lexile}" if book.readability.lexile else ""
            tags_str = ", ".join(map(format_bilingual_tag, book.all_tags()[:6])) or "无标签"
            print(
                f"   适读: {levels}{lex_part} ({format_bilingual_tag(book.readability.content_advisory)}) | 标签: {tags_str}"
            )
        if rec.reasons:
            print(f"   理由: {'；'.join(rec.reasons)}")


def _print_usage_summary(items: list[BookUsageItem]) -> None:
    print()
    for line in format_usage_report(items):
        print(line)


def cmd_list(repo: LibraryRepository, args: argparse.Namespace) -> int:
    flt = _build_filter_from_args(args)
    books = repo.filter_books(filters=flt, tag=args.tag)
    if not books:
        print("未找到匹配的书籍。")
        return 0
    view = _resolve_view_mode(args.view)
    for book in books:
        print(_format_book_line(book, view=view))
    return 0


def cmd_tags(repo: LibraryRepository, args: argparse.Namespace) -> int:
    books = repo.list_books()
    if args.by_dimension:
        dim_stats = BookTagger.dimension_statistics(books)
        print("分维度标签统计：")
        for dim_key, title in DIMENSION_LABELS.items():
            entries = dim_stats.get(dim_key, [])
            print(f"\n【{title}】")
            if not entries:
                print("  （暂无数据）")
                continue
            for tag, count in entries[:12]:
                print(f"  - {format_bilingual_tag(tag)}: {count} 本")
        return 0

    stats = BookTagger.tag_statistics(books)
    if not stats:
        print("当前书库暂无标签。")
        return 0
    print("全馆综合标签统计（按书籍数量降序）：")
    for tag, count in stats:
        print(f"  - {format_bilingual_tag(tag)}: {count} 本")
    return 0


def cmd_readers(repo: LibraryRepository, _args: argparse.Namespace) -> int:
    readers = repo.list_readers()
    if not readers:
        print("当前暂无注册读者画像。")
        return 0
    print("已注册 K-12 读者与教师画像：")
    for r in readers:
        grade_str = r.grade or "全学段(教师)"
        lex_str = f"{r.lexile_level}L" if r.lexile_level is not None else "未测"
        eal_str = " | EAL支持" if r.eal_learner else ""
        print(
            f"  - [{r.user_id}] {r.name} | 角色: {r.role} | 年级: {grade_str} | 蓝思: {lex_str}{eal_str}"
        )
    return 0


def cmd_schema(_repo: LibraryRepository, args: argparse.Namespace) -> int:
    schema = export_taxonomy_json_schema()
    rendered = json.dumps(schema, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"已导出标签体系 JSON Schema 至: {args.output}")
    else:
        print(rendered)
    return 0


def cmd_add_book(repo: LibraryRepository, args: argparse.Namespace) -> int:
    tagger = BookTagger(
        model=args.model or "auto",
        reasoning_effort=args.reasoning_effort,
    )
    book_id = args.id or repo.next_book_id()
    initial_tags = tagger.normalize_tags(_parse_csv(args.tags))

    book = Book(
        id=book_id,
        title=args.title,
        author=args.author,
        description=args.description or "",
        tags=initial_tags,
        year=args.year,
        language=args.language or "中文简体",
        isbn=args.isbn,
        readability=ReadabilityProfile(
            interest_levels=_parse_csv(args.interest),
            lexile=args.lexile,
            content_advisory=args.advisory or "全龄安全",
        ),
        ib=IBCurriculumProfile(
            pyp_themes=_parse_csv(args.pyp_themes),
            myp_global_contexts=_parse_csv(args.myp_contexts),
            dp_subjects=_parse_csv(args.dp_subjects),
        ),
        format_info=FormatEffortProfile(
            book_format=args.book_format or "纯文字小说",
            page_count=args.pages,
            series_name=args.series,
            series_order=args.series_order,
            series_sequential=bool(args.sequential),
        ),
        subjects=SubjectTopicProfile(
            micro_topics=_parse_csv(args.micro_topics),
        ),
    )
    for t in initial_tags:
        tagger.route_tag_to_dimension(book, t)

    try:
        with BookMetadataHarness(
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            enable_web_research=False if args.no_web_research else None,
            cache_db=args.cache_db,
            google_api_key=args.google_api_key,
        ) as harness:
            enriched = harness.enrich_book(
                book,
                overwrite_description=True,
                require_online=args.strict_online,
            )
            enrichment_usage = harness.last_usage
    except LookupError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    if enriched is not None:
        print(
            f"已从线上数据库 [{enriched.source}] 获取书籍简介（{len(enriched.description)} 字）"
            + (f"，页数: {book.format_info.page_count}" if book.format_info.page_count else "")
            + (f"，年份: {book.year}" if book.year else "")
        )
    else:
        print("未在线上图书数据库查询到可用简介，将继续使用现有参考信息。")

    tagging_usage = TokenUsage()
    if args.auto_tag:
        suggestions = tagger.auto_tag_book(book, corpus=repo.list_books())
        tagging_usage = tagger.last_usage
        if suggestions:
            print("自动打标建议已应用：")
            for s in suggestions:
                rev = " [建议馆员复核]" if s.needs_review else ""
                print(
                    f"  + [{s.dimension}.{s.subdimension}] {format_bilingual_tag(s.tag)} "
                    f"(置信度 {s.score:.2f}, 依据: {', '.join(s.matched_keywords)}){rev}"
                )

    repo.upsert_book(book)
    repo.save()
    print(
        f"已保存图书 [{book.id}] 《{book.title}》，当前标签: "
        f"{', '.join(map(format_bilingual_tag, book.all_tags())) or '无'}"
    )
    _print_usage_summary(
        [
            BookUsageItem(
                label=f"[{book.id}] 《{book.title}》",
                enrichment_usage=enrichment_usage,
                tagging_usage=tagging_usage,
            )
        ]
    )
    return 0


def cmd_tag(repo: LibraryRepository, args: argparse.Namespace) -> int:
    book = repo.get_book(args.book_id)
    if book is None:
        print(f"错误：未找到书籍 {args.book_id}", file=sys.stderr)
        return 1

    tagger = BookTagger()
    if args.set_tags is not None:
        tagger.set_tags(book, _parse_csv(args.set_tags))
    if args.add:
        tagger.add_tags(book, _parse_csv(args.add))
    if args.remove:
        tagger.remove_tags(book, _parse_csv(args.remove))
    if args.interest:
        book.readability.interest_levels = _parse_csv(args.interest)
    if args.lexile:
        book.readability.lexile = args.lexile
    if args.advisory:
        book.readability.content_advisory = args.advisory
    if args.campus_tags:
        for ct in _parse_csv(args.campus_tags):
            if ct not in book.operations.campus_tags:
                book.operations.campus_tags.append(ct)

    errors = tagger.validate_book_controlled_tags(book)
    if errors:
        print("错误：受控词表校验未通过：", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    repo.upsert_book(book)
    repo.save()
    print(
        f"[{book.id}] 《{book.title}》 当前标签: "
        f"{', '.join(map(format_bilingual_tag, book.all_tags())) or '无'}"
    )
    return 0


def cmd_auto_tag(repo: LibraryRepository, args: argparse.Namespace) -> int:
    tagger = BookTagger(
        model=args.model or "auto",
        reasoning_effort=args.reasoning_effort,
    )
    corpus = repo.list_books()
    targets = [repo.get_book(args.book_id)] if args.book_id else corpus

    if any(b is None for b in targets):
        print(f"错误：未找到书籍 {args.book_id}", file=sys.stderr)
        return 1

    harness = BookMetadataHarness(
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        enable_web_research=False if args.no_web_research else None,
        cache_db=args.cache_db,
        google_api_key=args.google_api_key,
    )

    changed = False
    usage_items: list[BookUsageItem] = []
    try:
        for book in targets:
            assert book is not None
            try:
                enriched = harness.enrich_book(
                    book,
                    overwrite_description=True,
                    require_online=args.strict_online,
                )
            except LookupError as exc:
                print(f"错误：{exc}", file=sys.stderr)
                return 1
            enrichment_usage = harness.last_usage
            if enriched is not None:
                print(
                    f"[{book.id}] 《{book.title}》 已从 [{enriched.source}] 获取线上简介"
                    f"（{len(enriched.description)} 字）"
                )

            suggestions = tagger.suggest_tags(
                book=book,
                corpus=corpus,
                max_tags=args.max_tags,
                min_score=args.min_score,
                exclude_existing=not args.overwrite,
            )
            usage_items.append(
                BookUsageItem(
                    label=f"[{book.id}] 《{book.title}》",
                    enrichment_usage=enrichment_usage,
                    tagging_usage=tagger.last_usage,
                )
            )
            print(
                f"[{book.id}] 《{book.title}》 现有标签: "
                f"{', '.join(map(format_bilingual_tag, book.all_tags()[:6])) or '无'}"
            )
            if not suggestions:
                print("  -> 无新增建议标签")
                if args.apply and enriched is not None:
                    repo.upsert_book(book)
                    changed = True
                continue
            for s in suggestions:
                rev = " ⚠️需人工复核" if s.needs_review else ""
                ctrl = "受控" if s.is_controlled else "开放"
                print(
                    f"  -> 建议[{ctrl}|{s.dimension}.{s.subdimension}]: {format_bilingual_tag(s.tag)} "
                    f"(置信度 {s.score:.2f} | 依据: {', '.join(s.matched_keywords)}){rev}"
                )

            if args.apply:
                tagger.apply_suggestions(book, suggestions, overwrite=args.overwrite)
                repo.upsert_book(book)
                changed = True
    finally:
        harness.close()

    if args.apply and changed:
        repo.save()
        print("\n已将自动标签写入书库。")
    elif not args.apply:
        print("\n当前为预览模式；如需写入书库，请追加 --apply 参数。")
    _print_usage_summary(usage_items)
    return 0


def cmd_rate(repo: LibraryRepository, args: argparse.Namespace) -> int:
    try:
        rating = Rating(user_id=args.user, book_id=args.book, score=args.score)
        repo.set_rating(rating)
        repo.save()
    except (KeyError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    book = repo.get_book(args.book)
    title = book.title if book else args.book
    print(
        f"已记录评分：用户 {rating.user_id} 给 《{title}》({rating.book_id}) 打了 {rating.score:.1f} 分"
    )
    return 0


def cmd_recommend(repo: LibraryRepository, args: argparse.Namespace) -> int:
    recommender = BookRecommender(
        repo.list_books(), repo.list_ratings(), repo.list_readers()
    )
    flt = _build_filter_from_args(args)

    if args.user:
        reader = repo.get_reader(args.user)
        view = _resolve_view_mode(args.view, reader)
        role_note = f"（{reader.name} | 视图: {view}）" if reader else f"（视图: {view}）"
        print(f"=== 为用户 [{args.user}] 个性化推荐 {role_note} ===")
        recs = recommender.recommend_for_user(
            args.user, top_k=args.top_k, reader=reader, filters=flt
        )
        _print_recommendations(recs, view=view)
        return 0

    if args.book:
        book = repo.get_book(args.book)
        if book is None:
            print(f"错误：未找到书籍 {args.book}", file=sys.stderr)
            return 1
        view = _resolve_view_mode(args.view)
        print(f"=== 与 《{book.title}》({book.id}) 相似的图书推荐 ===")
        recs = recommender.recommend_similar_books(
            args.book, top_k=args.top_k, filters=flt
        )
        _print_recommendations(recs, view=view)
        return 0

    if args.tags or flt is not None:
        tags = _parse_csv(args.tags)
        view = _resolve_view_mode(args.view)
        label = ", ".join(tags) if tags else "多维课程/分级条件"
        print(f"=== 按 [{label}] 推荐 ===")
        recs = recommender.recommend_by_tags(tags, top_k=args.top_k, filters=flt)
        _print_recommendations(recs, view=view)
        return 0

    print("请至少指定 --user、--book、--tags 或任一 IB/分级筛选参数。", file=sys.stderr)
    return 1


def cmd_demo(repo: LibraryRepository, _args: argparse.Namespace) -> int:
    tagger = BookTagger()
    recommender = BookRecommender(
        repo.list_books(), repo.list_ratings(), repo.list_readers(), tagger=tagger
    )

    print("【1. 新书多维冷启动自动打标 + 安全护栏人工复核提示】")
    demo_book = Book(
        id="demo",
        title="深海塑料迷踪与少年海洋卫士",
        author="示例作者",
        language="英文原版",
        description="七年级少年在校园摩擦与偏见中组建海洋生态调查小队，用 Python 分析塑料污染数据并守护珊瑚礁。",
        readability=ReadabilityProfile(lexile="HL640L"),
        format_info=FormatEffortProfile(page_count=168),
    )
    suggestions = tagger.auto_tag_book(demo_book, corpus=repo.list_books(), max_tags=7)
    print(f"新书：《{demo_book.title}》（蓝思: {demo_book.readability.lexile}, 篇幅: {demo_book.format_info.length_bucket}）")
    for s in suggestions:
        rev = " ⚠️[馆员复核]" if s.needs_review else ""
        print(
            f"  + [{s.dimension}.{s.subdimension}] {format_bilingual_tag(s.tag)} "
            f"(置信度 {s.score:.2f} | 依据: {', '.join(s.matched_keywords)}){rev}"
        )

    print("\n【2. K-12 安全护栏与趣味视图：四年级英语牛娃 leo_g4（蓝思 900L，自动屏蔽《三体》等高敏书）】")
    leo = repo.get_reader("leo_g4")
    _print_recommendations(
        recommender.recommend_for_user("leo_g4", top_k=3, reader=leo),
        view="junior",
    )

    print("\n【3. EAL 二语进阶与丛书续推：八年级 maya_g8（蓝思 580L，已读《哈利·波特1》，续推第2册与 Hi-Lo）】")
    maya = repo.get_reader("maya_g8")
    _print_recommendations(
        recommender.recommend_for_user("maya_g8", top_k=3, reader=maya),
        view="standard",
    )

    print("\n【4. DP 预科生专业学术视图：sophia_dp11（续推《三体II》及 TOK/EE 深度文献 + 沧海遗珠）】")
    sophia = repo.get_reader("sophia_dp11")
    _print_recommendations(
        recommender.recommend_for_user(
            "sophia_dp11",
            top_k=3,
            reader=sophia,
            filters=RecommendationFilter(discover_hidden_gems=True),
        ),
        view="academic",
    )

    print("\n【5. IB 教师单元备课检索：PYP 超学科主题「共享地球」+ 沧海遗珠盘活】")
    uoi_filter = RecommendationFilter(
        pyp_themes=("共享地球",),
        discover_hidden_gems=True,
    )
    _print_recommendations(
        recommender.recommend_by_tags(["共享地球"], top_k=3, filters=uoi_filter),
        view="academic",
    )
    return 0


def cmd_tag_excel(_repo: LibraryRepository | None, args: argparse.Namespace) -> int:
    write_desc_col: str | bool = args.description_column if args.write_description else False
    try:
        result = tag_excel_books(
            input_path=args.input,
            output_path=args.output,
            sheet=args.sheet,
            tag_column=args.tag_column,
            tag_column_en=args.tag_column_en,
            grade_column=args.grade_column,
            separator=args.separator,
            tag_format=args.tag_format,
            max_tags=args.max_tags,
            min_score=args.min_score,
            corpus=None,
            header_row=args.header_row,
            overwrite_existing_column=not args.always_append,
            fetch_description=True,
            agent_model=args.model,
            reasoning_effort=args.reasoning_effort,
            enable_web_research=False if args.no_web_research else None,
            cache_db=args.cache_db,
            google_api_key=args.google_api_key,
            write_description_column=write_desc_col,
            require_online_description=args.strict_online,
            include_ib_mapping=args.include_ib_mapping,
            ib_column=args.ib_column,
            audit_log_path=args.audit_log,
            workers=args.workers,
        )
    except (FileNotFoundError, LookupError, ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    print(
        f"已完成 Excel 图书批量打标：参考表格 [{result.input_path}]（工作表 {result.sheet_name}），"
        f"共处理 {result.tagged_rows}/{result.total_rows} 条记录，"
        f"简介写入列 {result.description_zh_column_letter}（中文简介）、列 {result.description_en_column_letter}（英文简介），"
        f"标签写入列 {result.column_letter}（{result.tag_column}）、列 {result.column_letter_en}（{result.tag_column_en}），"
        f"适合阅读年级写入列 {result.grade_column_letter}（{result.grade_column}）。"
    )
    desc_note = (
        f"，简介回写列 {result.description_column_letter}（{result.description_column}）"
        if result.description_column and result.description_column_letter
        else ""
    )
    print(
        f"线上简介获取：成功命中 {result.enriched_rows}/{result.tagged_rows} 条记录{desc_note}。"
    )
    print(f"输出文件: {result.output_path}")
    if result.audit_log_path is not None:
        print(f"审计日志: {result.audit_log_path}")
    for entry in result.entries:
        review_flag = " ⚠️[建议馆员复核]" if entry.needs_review else ""
        if entry.description_source:
            src_flag = f" [简介:{entry.description_source}]"
        elif entry.diagnostic_summary:
            src_flag = f" [线上未命中简介: {entry.diagnostic_summary}]"
        else:
            src_flag = " [线上未命中简介]"
        grade_flag = (
            f" [适读:{entry.formatted_reading_grades}]"
            if entry.formatted_reading_grades
            else ""
        )
        print(
            f"  - 第 {entry.row_number} 行 《{entry.title}》 -> "
            f"中文标签：{entry.formatted_tags_zh or '（无）'} | 英文标签：{entry.formatted_tags_en or '（无）'}"
            f"{grade_flag}{src_flag}{review_flag}"
        )
    _print_usage_summary(
        [
            BookUsageItem(
                label=f"第 {entry.row_number} 行 《{entry.title}》",
                enrichment_usage=entry.enrichment_usage,
                tagging_usage=entry.tagging_usage,
            )
            for entry in result.entries
        ]
    )
    return 0


def cmd_lookup(_repo: LibraryRepository | None, args: argparse.Namespace) -> int:
    if not any((args.isbn, args.title)):
        print("错误：请至少提供 --isbn 或 --title 参数。", file=sys.stderr)
        return 1

    query = BookLookupQuery.from_raw(
        title=args.title or "",
        author=args.author or "",
        isbn=args.isbn,
    )
    print(
        f"清洗后检索条件：ISBN={query.isbn or '无'} | "
        f"主书名={query.main_title or '无'} | 作者={query.author or '无'}"
    )
    with BookMetadataHarness(
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        enable_web_research=False if args.no_web_research else None,
        cache_db=args.cache_db,
        google_api_key=args.google_api_key,
    ) as harness:
        trace = harness.lookup_with_trace(
            title=args.title or "",
            author=args.author or "",
            isbn=args.isbn,
            force_refresh=args.refresh,
        )

    effort_note = f" (reasoning={trace.reasoning_effort})" if trace.reasoning_effort else ""
    print(
        f"Harness 引擎: {trace.model_name}{effort_note} | "
        f"调用工具: {', '.join(trace.tools_called) or ('命中缓存' if trace.from_cache else '无')}"
    )
    if args.audit_log:
        args.audit_log.parent.mkdir(parents=True, exist_ok=True)
        args.audit_log.write_text(
            json.dumps(trace.to_audit_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"审计日志: {args.audit_log}")
    meta = trace.metadata
    book_label = (
        f"《{meta.matched_title}》"
        if meta and meta.matched_title
        else (f"《{query.full_title}》" if query.full_title else f"ISBN {query.isbn or '未知'}")
    )
    if meta is None:
        diag = trace.failure_summary()
        suffix = f"（诊断: {diag}）" if diag else ""
        print(f"未在线上公共图书数据库查询到可用简介{suffix}。")
        _print_usage_summary([BookUsageItem(label=book_label, enrichment_usage=trace.usage)])
        return 0

    print(f"命中数据源: {meta.source}")
    if meta.matched_title:
        print(f"匹配书名: {meta.matched_title}")
    if meta.published_year:
        print(f"出版年份: {meta.published_year}")
    if meta.page_count:
        print(f"页数: {meta.page_count}")
    print(f"书籍简介: {meta.description}")
    _print_usage_summary([BookUsageItem(label=book_label, enrichment_usage=trace.usage)])
    return 0


def _add_filter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--grade", help="按读者年级或适读学段过滤（如 KG, G4, G6-G8, G11）")
    parser.add_argument("--advisory", help="最高允许内容敏感度（全龄安全 / 轻度冲突 / 高年级慎读）")
    parser.add_argument("--lexile-min", type=int, help="最低英文蓝思数值（如 500）")
    parser.add_argument("--lexile-max", type=int, help="最高英文蓝思数值（如 950）")
    parser.add_argument("--language", help="语种过滤，逗号分隔（如 英文原版,中英双语）")
    parser.add_argument("--format", help="载体形态过滤，逗号分隔（如 图画书,图像小说/漫画）")
    parser.add_argument("--pyp-theme", help="PYP 超学科主题过滤，逗号分隔")
    parser.add_argument("--pyp-concept", help="PYP 重要概念过滤，逗号分隔")
    parser.add_argument("--myp-context", help="MYP 全球背景过滤，逗号分隔")
    parser.add_argument("--dp-subject", help="DP 学科过滤，逗号分隔")
    parser.add_argument("--tok", action="store_true", help="仅筛选含 TOK 认识论关联的图书")
    parser.add_argument("--ee-depth", help="按 EE 拓展论文文献深度过滤（如 一手史料/研究数据）")
    parser.add_argument("--learner-profile", help="按 IB 十大学习者培养目标过滤，逗号分隔")
    parser.add_argument("--mood", help="按阅读情绪基调过滤，逗号分隔")
    parser.add_argument("--scenario", help="按校本功能场景过滤，逗号分隔（如 SEL社交情感支持）")
    parser.add_argument(
        "--hidden-gems",
        action="store_true",
        help="启用沧海遗珠加权，优先发掘低借阅高品质馆藏",
    )
    parser.add_argument(
        "--view",
        choices=("auto", "standard", "junior", "academic"),
        default="auto",
        help="展示视图：junior(低年级趣味图标) / academic(DP与教师专业课程视图) / standard / auto",
    )


def _add_harness_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-db",
        type=Path,
        default=DEFAULT_CACHE_DB_PATH,
        help="可选：指定本地 SQLite 缓存文件路径（默认不生成缓存文件，每次强制访问线上数据库）",
    )
    parser.add_argument(
        "--model",
        help="Pydantic AI 模型（同时驱动线上简介提取与 LLM 结构化打标，如 openai:gpt-6.1-terra / router / auto）",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        help="外部大模型推理强度（如 high；也可通过 CURIO_REASONING_EFFORT 配置）",
    )
    parser.add_argument(
        "--no-web-research",
        action="store_true",
        help="禁用外部模型原生 WebSearch/WebFetch（第三方兼容网关默认已自动禁用）",
    )
    parser.add_argument(
        "--google-api-key",
        help="可选 Google Books API Key（也可通过环境变量 CURIO_GOOGLE_BOOKS_API_KEY 配置）",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="curio",
        description="Curio（奇阅）：双语图书馆主题打标与安全分级推荐系统 CLI",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="书库 JSON 数据文件路径（默认: data/library.json）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="列出或按 IB/分级多维条件筛选馆藏图书")
    p_list.add_argument("--tag", help="按指定标签或中英别名过滤")
    _add_filter_arguments(p_list)
    p_list.set_defaults(func=cmd_list)

    p_tags = sub.add_parser("tags", help="查看全馆或分维度标签统计")
    p_tags.add_argument(
        "--by-dimension",
        action="store_true",
        help="按结构化维度分组统计",
    )
    p_tags.set_defaults(func=cmd_tags)

    p_readers = sub.add_parser("readers", help="查看已注册 K-12 学生与教师画像")
    p_readers.set_defaults(func=cmd_readers)

    p_schema = sub.add_parser("schema", help="导出受控主题词表与可选 IB 映射 JSON Schema")
    p_schema.add_argument("--output", type=Path, help="输出 JSON Schema 文件路径")
    p_schema.set_defaults(func=cmd_schema)

    p_add = sub.add_parser("add-book", help="录入新书并支持主题编目与自动打标")
    p_add.add_argument("--id", help="自定义图书 ID（默认自动递增）")
    p_add.add_argument("--title", required=True, help="书名")
    p_add.add_argument("--author", required=True, help="作者")
    p_add.add_argument("--isbn", help="ISBN 书号（支持带连字符的 ISBN-10/13）")
    p_add.add_argument("--description", default="", help="图书简介")
    p_add.add_argument("--year", type=int, help="出版年份")
    p_add.add_argument("--language", default="中文简体", help="语种版本（默认: 中文简体）")
    p_add.add_argument("--interest", help="心智适读学段，逗号分隔（如 G3-G5,G6-G8）")
    p_add.add_argument("--lexile", help="英文蓝思分级值（如 HL620L, AD460L, 880L）")
    p_add.add_argument("--advisory", default="全龄安全", help="内容敏感度护栏（默认: 全龄安全）")
    p_add.add_argument("--format", dest="book_format", default="纯文字小说", help="文献载体形态")
    p_add.add_argument("--pages", type=int, help="页数（自动推导篇幅负荷分档）")
    p_add.add_argument("--series", help="所属丛书系列名称")
    p_add.add_argument("--series-order", type=int, help="丛书内序号（如 1, 2）")
    p_add.add_argument("--sequential", action="store_true", help="标记该丛书为强剧情连贯")
    p_add.add_argument("--pyp-themes", help="PYP 超学科主题，逗号分隔")
    p_add.add_argument("--myp-contexts", help="MYP 全球背景，逗号分隔")
    p_add.add_argument("--dp-subjects", help="DP 对应学科，逗号分隔")
    p_add.add_argument("--micro-topics", help="细粒度开放探究母题，逗号分隔")
    p_add.add_argument("--tags", help="附加标签，逗号分隔（支持中英同义词自动归入对应维度）")
    p_add.add_argument("--auto-tag", action="store_true", help="自动推断主题标签与安全护栏提醒")
    p_add.add_argument(
        "--fetch-description",
        "--enrich",
        dest="fetch_description",
        action="store_true",
        default=True,
        help="默认已强制开启：通过线上图书数据库获取简介、页数与年份后再打标",
    )
    p_add.add_argument(
        "--strict-online",
        action="store_true",
        help="若线上图书数据库未查询到有效简介则报错中止",
    )
    _add_harness_arguments(p_add)
    p_add.set_defaults(func=cmd_add_book)

    p_tag = sub.add_parser("tag", help="手动编辑与校验图书标签")
    p_tag.add_argument("book_id", help="图书 ID")
    p_tag.add_argument("--add", help="追加标签，逗号分隔（自动路由至对应维度）")
    p_tag.add_argument("--remove", help="移除标签，逗号分隔")
    p_tag.add_argument("--set", dest="set_tags", help="覆盖通用标签列表，逗号分隔")
    p_tag.add_argument("--interest", help="更新心智适读学段，逗号分隔")
    p_tag.add_argument("--lexile", help="更新蓝思值")
    p_tag.add_argument("--advisory", help="更新内容敏感度护栏级别")
    p_tag.add_argument("--campus-tags", help="追加校本动态运营书单标签，逗号分隔")
    p_tag.set_defaults(func=cmd_tag)

    p_auto = sub.add_parser("auto-tag", help="自动为单本或全馆图书生成主题标签建议")
    p_auto.add_argument("--book", dest="book_id", help="指定图书 ID（不填则扫描全馆）")
    p_auto.add_argument("--max-tags", type=int, default=5, help="每本书最多建议标签数")
    p_auto.add_argument("--min-score", type=float, default=0.3, help="最低置信度阈值")
    p_auto.add_argument("--overwrite", action="store_true", help="覆盖原有标签而非增量追加")
    p_auto.add_argument("--apply", action="store_true", help="将建议写入书库文件")
    p_auto.add_argument(
        "--fetch-description",
        "--enrich",
        dest="fetch_description",
        action="store_true",
        default=True,
        help="默认已强制开启：访问线上图书数据库获取简介后再打标",
    )
    p_auto.add_argument(
        "--strict-online",
        action="store_true",
        help="若线上图书数据库未查询到有效简介则报错中止",
    )
    _add_harness_arguments(p_auto)
    p_auto.set_defaults(func=cmd_auto_tag)

    p_rate = sub.add_parser("rate", help="记录读者对图书的评分（1.0~5.0）")
    p_rate.add_argument("--user", required=True, help="读者/教师 ID")
    p_rate.add_argument("--book", required=True, help="图书 ID")
    p_rate.add_argument("--score", type=float, required=True, help="评分（1.0~5.0）")
    p_rate.set_defaults(func=cmd_rate)

    p_rec = sub.add_parser("recommend", help="生成安全分级图书推荐")
    p_rec.add_argument("--user", help="为指定读者生成个性化混合推荐")
    p_rec.add_argument("--book", help="基于指定书籍推荐相似或同系列递进图书")
    p_rec.add_argument("--tags", help="基于兴趣/IB课程/微主题标签推荐，逗号分隔")
    p_rec.add_argument("--top-k", type=int, default=5, help="返回推荐数量")
    _add_filter_arguments(p_rec)
    p_rec.set_defaults(func=cmd_recommend)

    p_demo = sub.add_parser("demo", help="运行完整的打标签、安全护栏与分角色推荐演示")
    p_demo.set_defaults(func=cmd_demo)

    p_excel = sub.add_parser(
        "tag-excel",
        aliases=["excel"],
        help="在线获取书籍简介，将中英文简介和标签分列写入 Excel（.xlsx）",
    )
    p_excel.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=None,
        help="参考书籍信息 Excel（.xlsx）文件路径（省略时自动读取 data/ 目录下的原始参考 Excel）",
    )
    p_excel.add_argument(
        "-o",
        "--output",
        type=Path,
        help="输出的 Excel 文件路径（默认在同目录生成 <原文件名>_tagged.xlsx）",
    )
    p_excel.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_EXCEL_WORKERS,
        help=f"同时处理的书目数（默认 {DEFAULT_EXCEL_WORKERS}，设为 1 则串行处理）",
    )
    p_excel.add_argument("--sheet", help="指定工作表名称或 1-based 序号（默认读取首个工作表）")
    p_excel.add_argument("--header-row", type=int, default=1, help="表头所在行号（默认: 1）")
    p_excel.add_argument("--tag-column", default="中文标签", help="中文标签列表头（默认: 中文标签）")
    p_excel.add_argument("--tag-column-en", default="英文标签", help="英文标签列表头（默认: 英文标签）")
    p_excel.add_argument("--grade-column", default="适合阅读年级", help="新增适合阅读年级列的表头名称（默认: 适合阅读年级）")
    p_excel.add_argument(
        "--tag-format",
        choices=("flat", "grouped", "junior"),
        default="flat",
        help="标签列展示格式：flat(逗号分隔) / grouped(按维度分组) / junior(低年级趣味图标)",
    )
    p_excel.add_argument("--separator", default=", ", help="flat/junior 模式下的标签分隔符（默认: ', '）")
    p_excel.add_argument("--max-tags", type=int, default=5, help="每本书最多输出标签数（默认: 5）")
    p_excel.add_argument("--min-score", type=float, default=0.25, help="自动打标最低置信度阈值（默认: 0.25）")
    p_excel.add_argument(
        "--no-corpus",
        action="store_true",
        default=True,
        help="默认已仅使用 Excel 表格本身与线上简介，不依赖本地书库 JSON",
    )
    p_excel.add_argument(
        "--always-append",
        action="store_true",
        help="即使原表已存在同名标签列，也强制在最右侧追加新列",
    )
    p_excel.add_argument(
        "--fetch-description",
        "--enrich",
        dest="fetch_description",
        action="store_true",
        default=True,
        help="默认已强制开启：访问线上图书数据库（Google Books / Open Library / Wikipedia）提取简介后再打标",
    )
    p_excel.add_argument(
        "--strict-online",
        action="store_true",
        help="严格模式：若任意书目未能在线上图书数据库查询到有效简介则报错中止",
    )
    p_excel.add_argument(
        "--write-description",
        action="store_true",
        help="除默认的中文简介和英文简介外，额外保存未经改写的原始简介",
    )
    p_excel.add_argument(
        "--description-column",
        default="内容简介",
        help="配合 --write-description 使用的原始简介列表头（默认: 内容简介）",
    )
    p_excel.add_argument(
        "--include-ib-mapping",
        action="store_true",
        help="可选：额外输出独立的 IB 课程映射列（按学段互斥，不混入关键词标签列）",
    )
    p_excel.add_argument(
        "--ib-column",
        default="IB课程映射",
        help="配合 --include-ib-mapping 使用的列名（默认: IB课程映射）",
    )
    p_excel.add_argument(
        "--audit-log",
        type=Path,
        help="可选：输出结构化 JSON 审计日志路径（记录每本书的线上工具调用、HTTP 状态码、错误与耗时）",
    )
    _add_harness_arguments(p_excel)
    p_excel.set_defaults(func=cmd_tag_excel)

    p_lookup = sub.add_parser(
        "lookup",
        help="根据 ISBN、书名与作者在线查询并提取书籍简介与基础元数据",
    )
    p_lookup.add_argument("--isbn", help="图书 ISBN（支持带连字符或编目备注）")
    p_lookup.add_argument("--title", default="", help="书名（支持 MARC 编目题名）")
    p_lookup.add_argument("--author", default="", help="作者（支持中英文编目著者格式）")
    p_lookup.add_argument(
        "--refresh",
        action="store_true",
        help="忽略本地缓存，强制重新向线上数据库发起查询",
    )
    p_lookup.add_argument(
        "--audit-log",
        type=Path,
        help="可选：输出本次查询的结构化 JSON 审计日志路径",
    )
    _add_harness_arguments(p_lookup)
    p_lookup.set_defaults(func=cmd_lookup)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_curio_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("tag-excel", "excel", "lookup"):
        return args.func(None, args)
    repo = LibraryRepository.load_or_create_sample(args.db, persist=False)
    return args.func(repo, args)


if __name__ == "__main__":
    raise SystemExit(main())
