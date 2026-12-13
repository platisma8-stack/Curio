"""IB K-12 多维图书推荐引擎：支持安全分级硬护栏、i+1语言进阶、丛书连贯续推、IB课程检索与沧海遗珠盘活。"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

from curio.models import (
    Book,
    Rating,
    ReaderProfile,
    Recommendation,
    RecommendationFilter,
)
from curio.tagging import BookTagger
from curio.taxonomy import (
    CONTENT_ADVISORY_SEVERITY,
    format_bilingual_tag,
    grade_to_band_index,
    max_allowed_advisory_severity,
    parse_lexile,
)
from curio.text_utils import (
    TfidfVectorizer,
    cosine_similarity,
    normalize_vector,
    tokenize_text,
)


class BookRecommender:
    """面向 IB K-12 图书馆的多策略安全推荐引擎。"""

    def __init__(
        self,
        books: Iterable[Book],
        ratings: Iterable[Rating] = (),
        readers: Iterable[ReaderProfile] = (),
        tagger: BookTagger | None = None,
    ) -> None:
        self.tagger = tagger or BookTagger()
        self.books: dict[str, Book] = {b.id: b for b in books}
        self.ratings: list[Rating] = list(ratings)
        self.readers: dict[str, ReaderProfile] = {r.user_id: r for r in readers}

        self._subject_vectorizer = TfidfVectorizer()
        self._ib_vectorizer = TfidfVectorizer()
        self._exp_vectorizer = TfidfVectorizer()
        self._author_vectorizer = TfidfVectorizer()
        self._text_vectorizer = TfidfVectorizer()

        self._book_vectors: dict[str, dict[str, float]] = {}
        self._user_ratings: dict[str, dict[str, float]] = defaultdict(dict)
        self._book_ratings: dict[str, list[float]] = defaultdict(list)

        self._build_index()

    def _build_index(self) -> None:
        """构建五域（题材母题 / IB课程 / 阅读体验 / 作者丛书 / 语义文本）TF-IDF 索引。"""
        subject_docs: dict[str, dict[str, float]] = {}
        ib_docs: dict[str, dict[str, float]] = {}
        exp_docs: dict[str, dict[str, float]] = {}
        author_docs: dict[str, dict[str, float]] = {}
        text_docs: dict[str, dict[str, float]] = {}

        for book_id, book in self.books.items():
            subject_docs[book_id] = self._subject_term_weights(book)
            ib_docs[book_id] = self._ib_term_weights(book)
            exp_docs[book_id] = self._experience_term_weights(book)
            author_docs[book_id] = self._author_term_weights(book)
            text_docs[book_id] = self._text_term_weights(
                book.title,
                book.description,
                book.subjects.micro_topics,
            )

        self._subject_vectorizer.fit(list(subject_docs.values()))
        self._ib_vectorizer.fit(list(ib_docs.values()))
        self._exp_vectorizer.fit(list(exp_docs.values()))
        self._author_vectorizer.fit(list(author_docs.values()))
        self._text_vectorizer.fit(list(text_docs.values()))

        self._book_vectors = {}
        for book_id in self.books:
            self._book_vectors[book_id] = self._combine_domain_vectors(
                (
                    (self._subject_vectorizer.transform_one(subject_docs[book_id]), 0.40),
                    (self._ib_vectorizer.transform_one(ib_docs[book_id]), 0.20),
                    (self._exp_vectorizer.transform_one(exp_docs[book_id]), 0.14),
                    (self._author_vectorizer.transform_one(author_docs[book_id]), 0.10),
                    (self._text_vectorizer.transform_one(text_docs[book_id]), 0.16),
                )
            )

        self._user_ratings.clear()
        self._book_ratings.clear()
        for r in self.ratings:
            if r.book_id in self.books:
                self._user_ratings[r.user_id][r.book_id] = r.score
                self._book_ratings[r.book_id].append(r.score)

    def _subject_term_weights(self, book: Book) -> dict[str, float]:
        weights: dict[str, float] = {}
        if book.subjects.fiction_type:
            weights[f"fic:{book.subjects.fiction_type.lower()}"] = 0.6
        for g in self.tagger.normalize_tags(book.subjects.genres):
            weights[f"sub:{g.lower()}"] = 1.6
        for m in self.tagger.normalize_tags(book.subjects.micro_topics):
            weights[f"sub:{m.lower()}"] = 1.4
        for t in self.tagger.normalize_tags(book.tags):
            key = f"sub:{t.lower()}"
            weights[key] = max(weights.get(key, 0.0), 1.1)
        return weights

    def _ib_term_weights(self, book: Book) -> dict[str, float]:
        weights: dict[str, float] = {}
        for item in (
            *book.ib.pyp_themes,
            *book.ib.pyp_concepts,
            *book.ib.myp_global_contexts,
            *book.ib.myp_projects,
            *book.ib.dp_subjects,
            *book.ib.tok_connections,
            *([book.ib.ee_depth] if book.ib.ee_depth else []),
            *book.ib.dp_lang_a,
            *book.ib.learner_profile,
            *book.ib.atl_skills,
            *book.ib.cultural_perspectives,
        ):
            norm = self.tagger.normalize_tag(item)
            if norm:
                weights[f"ib:{norm.lower()}"] = 1.2
        return weights

    def _experience_term_weights(self, book: Book) -> dict[str, float]:
        weights: dict[str, float] = {}
        if book.format_info.book_format:
            weights[f"exp:{book.format_info.book_format.lower()}"] = 1.0
        for item in (
            *book.experience.moods,
            *book.experience.pacing_styles,
            *book.experience.protagonist_types,
            *book.operations.scenarios,
        ):
            norm = self.tagger.normalize_tag(item)
            if norm:
                weights[f"exp:{norm.lower()}"] = 1.2
        return weights

    @staticmethod
    def _author_term_weights(book: Book) -> dict[str, float]:
        weights: dict[str, float] = {}
        cleaned_author = book.author.strip().lower()
        if cleaned_author:
            weights[f"author:{cleaned_author}"] = 1.0
        if book.format_info.series_name:
            weights[f"series:{book.format_info.series_name.strip().lower()}"] = 1.3
        return weights

    @staticmethod
    def _text_term_weights(
        title: str,
        description: str,
        micro_topics: Iterable[str] = (),
    ) -> dict[str, float]:
        weights: Counter[str] = Counter()
        for tok in tokenize_text(title):
            weights[f"txt:{tok}"] += 2.0
        for topic in micro_topics:
            for tok in tokenize_text(topic):
                weights[f"txt:{tok}"] += 1.5
        for tok in tokenize_text(description):
            weights[f"txt:{tok}"] += 1.0
        return dict(weights)

    @staticmethod
    def _combine_domain_vectors(
        weighted_vecs: Iterable[tuple[dict[str, float], float]],
    ) -> dict[str, float]:
        """按域权重融合各域单位向量并做整体 L2 归一化。"""
        combined: dict[str, float] = {}
        for vec, weight in weighted_vecs:
            if not vec or weight <= 0:
                continue
            scale = weight**0.5
            for k, v in vec.items():
                combined[k] = combined.get(k, 0.0) + v * scale
        return normalize_vector(combined)

    # ------------------------------------------------------------------
    # 硬护栏过滤、i+1 语言适配与丛书序列连贯逻辑
    # ------------------------------------------------------------------

    def passes_guardrails(
        self,
        book: Book,
        reader: ReaderProfile | None = None,
        filters: RecommendationFilter | None = None,
    ) -> bool:
        """检查候选图书是否通过 K-12 内容安全一票否决护栏、心智学段防错配及显式筛选条件。"""
        effective_grade = (
            filters.grade
            if (filters and filters.grade)
            else (reader.grade if reader else None)
        )
        effective_role = reader.role if reader else None

        # 1) 内容敏感度安全护栏（一票否决项）
        book_severity = CONTENT_ADVISORY_SEVERITY.get(
            book.readability.content_advisory, 0
        )
        allowed_severity = max_allowed_advisory_severity(
            grade_or_band=effective_grade,
            role=effective_role,
        )
        if filters and filters.max_advisory:
            explicit_max = CONTENT_ADVISORY_SEVERITY.get(filters.max_advisory, 2)
            allowed_severity = min(allowed_severity, explicit_max)
        if book_severity > allowed_severity:
            return False

        # 2) 心智适读学段防错配（避免低幼绘本推给中学生，或高阶学术/成人书推给小学生）
        if effective_grade:
            target_band = grade_to_band_index(effective_grade)
            if target_band is not None and book.readability.interest_levels:
                book_bands = [
                    b
                    for lvl in book.readability.interest_levels
                    if (b := grade_to_band_index(lvl)) is not None
                ]
                if book_bands:
                    if filters and filters.grade:
                        # 显式指定年级筛选时，要求直接命中对应学段
                        if target_band not in book_bands:
                            return False
                    elif effective_role != "teacher":
                        # 个性化学生推荐时允许相邻 1 个学段浮动，但严禁幼小与初高跨界错配
                        if min(abs(b - target_band) for b in book_bands) > 1:
                            return False
                        if target_band <= 2 and min(book_bands) >= 4:
                            return False
                        if target_band >= 3 and max(book_bands) <= 1:
                            return False

        if filters is None:
            return True

        # 3) 显式多维学术与场景过滤条件
        if filters.lexile_min is not None or filters.lexile_max is not None:
            lex = parse_lexile(book.readability.lexile)
            if lex is None:
                return False
            if filters.lexile_min is not None and lex.measure < filters.lexile_min:
                return False
            if filters.lexile_max is not None and lex.measure > filters.lexile_max:
                return False

        if filters.languages:
            norm_langs = {self.tagger.normalize_tag(x).lower() for x in filters.languages}
            if book.language.lower() not in norm_langs:
                return False

        if filters.book_formats:
            norm_fmts = {self.tagger.normalize_tag(x).lower() for x in filters.book_formats}
            if book.format_info.book_format.lower() not in norm_fmts:
                return False

        def _has_overlap(book_vals: Iterable[str], filter_vals: tuple[str, ...]) -> bool:
            if not filter_vals:
                return True
            wanted = {self.tagger.normalize_tag(v).lower() for v in filter_vals}
            actual = {self.tagger.normalize_tag(v).lower() for v in book_vals}
            return bool(wanted & actual)

        if not _has_overlap(book.ib.pyp_themes, filters.pyp_themes):
            return False
        if not _has_overlap(book.ib.pyp_concepts, filters.pyp_concepts):
            return False
        if not _has_overlap(book.ib.myp_global_contexts, filters.myp_contexts):
            return False
        if not _has_overlap(book.ib.dp_subjects, filters.dp_subjects):
            return False
        if filters.tok_only and not book.ib.tok_connections:
            return False
        if filters.ee_depth and book.ib.ee_depth != filters.ee_depth:
            return False
        if not _has_overlap(book.ib.learner_profile, filters.learner_profile):
            return False
        if not _has_overlap(book.experience.moods, filters.moods):
            return False
        if not _has_overlap(book.operations.scenarios, filters.scenarios):
            return False

        return True

    def _reading_fit_score(
        self,
        book: Book,
        reader: ReaderProfile | None,
    ) -> tuple[float, list[str]]:
        """评估图书语言难度（Lexile i+1 / Hi-Lo / EAL）与读者阅读能力的契合度（0~1）。"""
        if reader is None or reader.role == "teacher":
            return 0.75, []

        score = 0.70
        reasons: list[str] = []

        target_band = grade_to_band_index(reader.grade)
        if target_band is not None and book.readability.interest_levels:
            book_bands = {
                b
                for lvl in book.readability.interest_levels
                if (b := grade_to_band_index(lvl)) is not None
            }
            if target_band in book_bands:
                score += 0.12

        lex = parse_lexile(book.readability.lexile)
        if reader.lexile_level is not None and lex is not None:
            delta = lex.measure - reader.lexile_level
            if -120 <= delta <= 150:
                score += 0.18
                reasons.append(
                    f"契合英文 i+1 进阶区间（读者 {reader.lexile_level}L -> 图书 {lex.raw}）"
                )
            elif -300 <= delta < -120:
                score += 0.08
            elif delta < -300 and (
                lex.prefix in ("HL", "GN")
                or "Hi-Lo(高兴趣低难度)" in book.operations.scenarios
            ):
                score += 0.16
            elif delta > 260:
                score -= 0.25

        if reader.eal_learner:
            is_hilo = (
                "Hi-Lo(高兴趣低难度)" in book.operations.scenarios
                or "EAL分级阅读" in book.operations.scenarios
                or (lex is not None and lex.prefix in ("HL", "GN"))
                or book.language == "中英双语"
            )
            if is_hilo:
                score += 0.15
                reasons.append("适配 EAL 二语学习者（高兴趣低难度/视觉辅助支持）")

        if reader.preferred_languages:
            pref = {self.tagger.normalize_tag(x).lower() for x in reader.preferred_languages}
            if book.language.lower() in pref:
                score += 0.05

        return min(1.0, max(0.0, score)), reasons

    def _evaluate_series_continuity(
        self,
        book: Book,
        user_history: dict[str, float],
    ) -> tuple[bool, float, str | None]:
        """处理强剧情连贯丛书（Series Continuity）：防跳册剧透，并支持读完第 k 册自动续推第 k+1 册。"""
        fmt = book.format_info
        if not fmt.series_name or not fmt.series_sequential or fmt.series_order is None:
            return True, 0.0, None

        series_key = fmt.series_name.strip().lower()
        read_orders: list[int] = []
        liked_orders: list[int] = []

        for read_id, rating in user_history.items():
            read_book = self.books.get(read_id)
            if (
                read_book
                and read_book.format_info.series_name
                and read_book.format_info.series_name.strip().lower() == series_key
                and read_book.format_info.series_order is not None
            ):
                read_orders.append(read_book.format_info.series_order)
                if rating >= 3.5:
                    liked_orders.append(read_book.format_info.series_order)

        order = fmt.series_order
        if not read_orders:
            # 未读过该强连贯系列任何分册时，仅允许推荐第 1 册，屏蔽后续分册防止断档
            return (order == 1, 0.0, None)

        max_read = max(read_orders)
        if order == max_read + 1:
            if max_read in liked_orders:
                return (
                    True,
                    0.18,
                    f"系列连载续推：已读《{fmt.series_name}》第 {max_read} 册，推荐紧接第 {order} 册",
                )
            return True, 0.0, None

        if order > max_read + 1:
            return False, 0.0, None

        return True, -0.05, None

    @staticmethod
    def _hidden_gem_bonus(book: Book, discover_hidden_gems: bool) -> tuple[float, str | None]:
        """沧海遗珠机制：盘活馆藏优质但低借阅/零借阅书目，打破热门马太效应。"""
        is_gem = (
            "沧海遗珠" in book.operations.campus_tags
            or book.operations.borrow_count <= 1
        )
        if not is_gem:
            return 0.0, None
        bonus = 0.14 if discover_hidden_gems else 0.03
        reason = (
            f"沧海遗珠精选（当前仅借阅 {book.operations.borrow_count} 次的高品质馆藏）"
            if discover_hidden_gems or "沧海遗珠" in book.operations.campus_tags
            else None
        )
        return bonus, reason

    # ------------------------------------------------------------------
    # 三大核心推荐模式
    # ------------------------------------------------------------------

    def recommend_similar_books(
        self,
        book_id: str,
        top_k: int = 5,
        reader: ReaderProfile | None = None,
        filters: RecommendationFilter | None = None,
    ) -> list[Recommendation]:
        """以书推书：综合题材母题、IB探究维度、阅读体验与丛书递进关系推荐相似图书。"""
        if book_id not in self.books:
            raise KeyError(f"书籍不存在: {book_id}")

        target_book = self.books[book_id]
        target_vec = self._book_vectors[book_id]
        target_tags = set(self.tagger.normalize_tags(target_book.all_tags()))

        results: list[Recommendation] = []
        for candidate_id, candidate in self.books.items():
            if candidate_id == book_id:
                continue
            if not self.passes_guardrails(candidate, reader=reader, filters=filters):
                continue

            sim = cosine_similarity(target_vec, self._book_vectors[candidate_id])
            reasons: list[str] = []
            bonus = 0.0

            # 同系列强连贯处理：紧接下一册加权，跳跃分册降权
            t_fmt = target_book.format_info
            c_fmt = candidate.format_info
            if (
                t_fmt.series_name
                and c_fmt.series_name
                and t_fmt.series_name.strip().lower() == c_fmt.series_name.strip().lower()
                and t_fmt.series_sequential
                and t_fmt.series_order is not None
                and c_fmt.series_order is not None
            ):
                if c_fmt.series_order == t_fmt.series_order + 1:
                    bonus += 0.20
                    reasons.append(
                        f"同系列下一册：《{c_fmt.series_name}》第 {c_fmt.series_order} 册"
                    )
                elif c_fmt.series_order > t_fmt.series_order + 1:
                    bonus -= 0.25

            final_score = max(0.0, min(1.0, sim + bonus))
            if final_score <= 0.0:
                continue

            shared_tags = sorted(
                target_tags.intersection(
                    self.tagger.normalize_tags(candidate.all_tags())
                )
            )
            if shared_tags:
                reasons.append(
                    f"共同多维标签：{'、'.join(map(format_bilingual_tag, shared_tags[:4]))}"
                )
            if (
                candidate.author.strip()
                and candidate.author.strip().lower() == target_book.author.strip().lower()
            ):
                reasons.append(f"同一作者：{candidate.author}")
            if not reasons:
                reasons.append("探究主题与阅读体验相近")

            results.append(
                Recommendation(
                    book=candidate,
                    score=round(final_score, 4),
                    content_score=round(sim, 4),
                    reasons=tuple(reasons),
                )
            )

        results.sort(key=lambda rec: (-rec.score, rec.book.id))
        return results[:top_k]

    def recommend_by_tags(
        self,
        tags: Iterable[str],
        top_k: int = 5,
        exclude_book_ids: Iterable[str] = (),
        reader: ReaderProfile | None = None,
        filters: RecommendationFilter | None = None,
    ) -> list[Recommendation]:
        """按兴趣/课程/微主题标签推荐书籍（支持双语别名归一化、安全护栏与序列防断档）。"""
        normalized_query = self.tagger.normalize_tags(tags)
        if not normalized_query and filters is None:
            return []

        excluded = set(exclude_book_ids)
        query_book = Book(id="_query", title=" ".join(normalized_query), author="")
        for q_tag in normalized_query:
            self.tagger.route_tag_to_dimension(query_book, q_tag)
        query_book.tags = list(normalized_query)

        query_vec = self._combine_domain_vectors(
            (
                (
                    self._subject_vectorizer.transform_one(
                        self._subject_term_weights(query_book)
                    ),
                    0.42,
                ),
                (
                    self._ib_vectorizer.transform_one(self._ib_term_weights(query_book)),
                    0.26,
                ),
                (
                    self._exp_vectorizer.transform_one(
                        self._experience_term_weights(query_book)
                    ),
                    0.14,
                ),
                (
                    self._text_vectorizer.transform_one(
                        self._text_term_weights(
                            " ".join(normalized_query), "", normalized_query
                        )
                    ),
                    0.18,
                ),
            )
        )
        query_set = {t.lower(): t for t in normalized_query}
        user_history = self._user_ratings.get(reader.user_id, {}) if reader else {}

        results: list[Recommendation] = []
        for book_id, book in self.books.items():
            if book_id in excluded:
                continue
            if not self.passes_guardrails(book, reader=reader, filters=filters):
                continue

            allowed_seq, seq_bonus, seq_reason = self._evaluate_series_continuity(
                book, user_history
            )
            if not allowed_seq:
                continue

            book_all_tags = self.tagger.normalize_tags(
                book.all_tags(include_metadata_badges=True)
            )
            matched = [t for t in book_all_tags if t.lower() in query_set]
            vec_sim = cosine_similarity(query_vec, self._book_vectors[book_id]) if query_vec else 0.5
            tag_coverage = (len(matched) / len(query_set)) if query_set else 1.0

            combined = (0.62 * tag_coverage + 0.38 * vec_sim) if query_set else 0.70
            if query_set and combined <= 0.0:
                continue

            pop = self._popularity_score(book_id)
            fit_score, fit_reasons = self._reading_fit_score(book, reader)
            gem_bonus, gem_reason = self._hidden_gem_bonus(
                book, bool(filters and filters.discover_hidden_gems)
            )
            final_score = min(
                1.0,
                0.80 * combined + 0.10 * pop + 0.10 * fit_score + seq_bonus + gem_bonus,
            )

            reasons: list[str] = []
            if seq_reason:
                reasons.append(seq_reason)
            if matched:
                reasons.append(
                    f"命中标签：{'、'.join(map(format_bilingual_tag, matched))}"
                )
            elif filters:
                reasons.append("符合 IB 课程/分级筛选条件")
            else:
                reasons.append("简介与微主题语义相关")
            reasons.extend(fit_reasons[:1])
            if gem_reason:
                reasons.append(gem_reason)

            results.append(
                Recommendation(
                    book=book,
                    score=round(final_score, 4),
                    content_score=round(combined, 4),
                    popularity_score=round(pop, 4),
                    reading_fit_score=round(fit_score, 4),
                    reasons=tuple(reasons),
                )
            )

        results.sort(key=lambda rec: (-rec.score, rec.book.id))
        return results[:top_k]

    def recommend_for_user(
        self,
        user_id: str,
        top_k: int = 5,
        reader: ReaderProfile | None = None,
        filters: RecommendationFilter | None = None,
        content_weight: float = 0.50,
        collaborative_weight: float = 0.25,
        reading_fit_weight: float = 0.15,
        popularity_weight: float = 0.10,
    ) -> list[Recommendation]:
        """为读者生成个性化混合推荐（安全护栏 + 六维内容画像 + 协同过滤 + i+1分级 + 系列续推）。"""
        profile_obj = reader or self.readers.get(user_id)
        user_history = self._user_ratings.get(user_id, {})

        if not user_history:
            return self._cold_start_recommendations(
                top_k=top_k, reader=profile_obj, filters=filters
            )

        profile_vec, preferred_tags = self._build_user_profile(user_history)
        similar_users = self._find_similar_users(user_id)

        results: list[Recommendation] = []
        for book_id, book in self.books.items():
            if book_id in user_history:
                continue
            if not self.passes_guardrails(book, reader=profile_obj, filters=filters):
                continue

            allowed_seq, seq_bonus, seq_reason = self._evaluate_series_continuity(
                book, user_history
            )
            if not allowed_seq:
                continue

            content_score = max(
                0.0, cosine_similarity(profile_vec, self._book_vectors[book_id])
            )
            cf_score, supporting_users = self._collaborative_score(
                book_id, similar_users
            )
            pop_score = self._popularity_score(book_id)
            fit_score, fit_reasons = self._reading_fit_score(book, profile_obj)
            gem_bonus, gem_reason = self._hidden_gem_bonus(
                book, bool(filters and filters.discover_hidden_gems)
            )

            if similar_users:
                total_w = (
                    content_weight
                    + collaborative_weight
                    + reading_fit_weight
                    + popularity_weight
                )
                base_score = (
                    content_weight * content_score
                    + collaborative_weight * cf_score
                    + reading_fit_weight * fit_score
                    + popularity_weight * pop_score
                ) / total_w
            else:
                total_w = content_weight + reading_fit_weight + popularity_weight
                base_score = (
                    content_weight * content_score
                    + reading_fit_weight * fit_score
                    + popularity_weight * pop_score
                ) / total_w

            final_score = min(1.0, max(0.0, base_score + seq_bonus + gem_bonus))

            reasons = self._explain_user_recommendation(
                book=book,
                preferred_tags=preferred_tags,
                supporting_users=supporting_users,
                book_id=book_id,
                seq_reason=seq_reason,
                fit_reasons=fit_reasons,
                gem_reason=gem_reason,
            )

            results.append(
                Recommendation(
                    book=book,
                    score=round(final_score, 4),
                    content_score=round(content_score, 4),
                    collaborative_score=round(cf_score, 4),
                    popularity_score=round(pop_score, 4),
                    reading_fit_score=round(fit_score, 4),
                    reasons=tuple(reasons),
                )
            )

        results.sort(key=lambda rec: (-rec.score, rec.book.id))
        return results[:top_k]

    def _build_user_profile(
        self,
        user_history: dict[str, float],
    ) -> tuple[dict[str, float], Counter[str]]:
        """根据用户历史评分构建加权多维 TF-IDF 画像向量与偏好标签频次。"""
        profile: defaultdict[str, float] = defaultdict(float)
        preferred_tags: Counter[str] = Counter()

        for book_id, score in user_history.items():
            weight = score - 2.5
            for term, val in self._book_vectors[book_id].items():
                profile[term] += weight * val

            if score >= 4.0:
                for tag in self.tagger.normalize_tags(self.books[book_id].all_tags()):
                    preferred_tags[tag] += int(round(score))

        positive_profile = {k: v for k, v in profile.items() if v > 0.0}
        return normalize_vector(positive_profile), preferred_tags

    def _find_similar_users(
        self,
        user_id: str,
        top_n: int = 10,
    ) -> list[tuple[str, float]]:
        target_ratings = self._user_ratings.get(user_id, {})
        if not target_ratings:
            return []

        sims: list[tuple[str, float]] = []
        for other_id, other_ratings in self._user_ratings.items():
            if other_id == user_id:
                continue
            sim = cosine_similarity(target_ratings, other_ratings)
            if sim > 0.05:
                sims.append((other_id, sim))

        sims.sort(key=lambda item: -item[1])
        return sims[:top_n]

    def _collaborative_score(
        self,
        book_id: str,
        similar_users: list[tuple[str, float]],
    ) -> tuple[float, list[str]]:
        weighted_sum = 0.0
        sim_sum = 0.0
        supporters: list[tuple[float, str]] = []

        for other_id, sim in similar_users:
            rating = self._user_ratings[other_id].get(book_id)
            if rating is None:
                continue
            weighted_sum += sim * (rating / 5.0)
            sim_sum += sim
            if rating >= 4.0:
                supporters.append((sim * rating, other_id))

        if sim_sum == 0.0:
            return 0.0, []

        damping = sim_sum / (sim_sum + 0.35)
        score = (weighted_sum / sim_sum) * damping
        supporters.sort(reverse=True)
        return score, [uid for _, uid in supporters[:2]]

    def _popularity_score(self, book_id: str, prior_weight: float = 2.0) -> float:
        all_scores = [r.score for r in self.ratings if r.book_id in self.books]
        global_mean = sum(all_scores) / len(all_scores) if all_scores else 3.8

        book_scores = self._book_ratings.get(book_id, [])
        n = len(book_scores)
        if n == 0:
            return (global_mean * 0.72) / 5.0

        book_mean = sum(book_scores) / n
        bayesian = (n * book_mean + prior_weight * global_mean) / (n + prior_weight)
        return min(1.0, max(0.0, bayesian / 5.0))

    def _cold_start_recommendations(
        self,
        top_k: int,
        reader: ReaderProfile | None = None,
        filters: RecommendationFilter | None = None,
    ) -> list[Recommendation]:
        results: list[Recommendation] = []
        for book_id, book in self.books.items():
            if not self.passes_guardrails(book, reader=reader, filters=filters):
                continue
            allowed_seq, _, _ = self._evaluate_series_continuity(book, {})
            if not allowed_seq:
                continue

            pop = self._popularity_score(book_id)
            fit_score, fit_reasons = self._reading_fit_score(book, reader)
            gem_bonus, gem_reason = self._hidden_gem_bonus(
                book, bool(filters and filters.discover_hidden_gems)
            )
            final = min(1.0, 0.70 * pop + 0.30 * fit_score + gem_bonus)

            scores = self._book_ratings.get(book_id, [])
            reasons: list[str] = []
            if scores:
                avg = sum(scores) / len(scores)
                reasons.append(f"新用户冷启动：社区口碑 {avg:.1f} 分（{len(scores)} 人评价）")
            else:
                reasons.append("新用户冷启动：适龄馆藏精选推荐")
            reasons.extend(fit_reasons[:1])
            if gem_reason:
                reasons.append(gem_reason)

            results.append(
                Recommendation(
                    book=book,
                    score=round(final, 4),
                    popularity_score=round(pop, 4),
                    reading_fit_score=round(fit_score, 4),
                    reasons=tuple(reasons),
                )
            )
        results.sort(key=lambda rec: (-rec.score, rec.book.id))
        return results[:top_k]

    def _explain_user_recommendation(
        self,
        book: Book,
        preferred_tags: Counter[str],
        supporting_users: list[str],
        book_id: str,
        seq_reason: str | None = None,
        fit_reasons: list[str] | None = None,
        gem_reason: str | None = None,
    ) -> list[str]:
        reasons: list[str] = []
        if seq_reason:
            reasons.append(seq_reason)

        matched_tags = [
            tag
            for tag in self.tagger.normalize_tags(book.all_tags())
            if preferred_tags.get(tag, 0) > 0
        ]
        if matched_tags:
            matched_tags.sort(key=lambda t: -preferred_tags[t])
            reasons.append(
                f"匹配你偏好的多维标签：{'、'.join(map(format_bilingual_tag, matched_tags[:3]))}"
            )

        if fit_reasons:
            reasons.extend(fit_reasons[:1])

        if supporting_users:
            reasons.append(
                f"与你品味相近的读者（{'、'.join(supporting_users)}）高分推荐"
            )

        if gem_reason:
            reasons.append(gem_reason)

        scores = self._book_ratings.get(book_id, [])
        if scores:
            avg = sum(scores) / len(scores)
            if avg >= 4.3 and len(reasons) < 3:
                reasons.append(f"馆内口碑优良（均分 {avg:.1f}，{len(scores)} 人评价）")

        if not reasons:
            reasons.append("内容主题与你的阅读成长轨迹相近")
        return reasons
