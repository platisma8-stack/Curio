"""核心数据模型定义：图书主题标签、分级属性、可选 IB 课程映射与读者画像。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from curio.taxonomy import TAG_SYNONYMS, derive_length_bucket


@dataclass
class ReadabilityProfile:
    """读者适读与安全分级（硬过滤护栏）。"""

    interest_levels: list[str] = field(default_factory=list)
    lexile: str | None = None
    ar_level: float | None = None
    cefr: str | None = None
    zh_level: str | None = None
    content_advisory: str = "全龄安全"
    reading_grades: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "interest_levels": list(self.interest_levels),
            "lexile": self.lexile,
            "ar_level": self.ar_level,
            "cefr": self.cefr,
            "zh_level": self.zh_level,
            "content_advisory": self.content_advisory,
            "reading_grades": list(self.reading_grades),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ReadabilityProfile:
        if not data:
            return cls()
        return cls(
            interest_levels=[str(x) for x in data.get("interest_levels", [])],
            lexile=str(data["lexile"]) if data.get("lexile") else None,
            ar_level=float(data["ar_level"]) if data.get("ar_level") is not None else None,
            cefr=str(data["cefr"]) if data.get("cefr") else None,
            zh_level=str(data["zh_level"]) if data.get("zh_level") else None,
            content_advisory=str(data.get("content_advisory", "全龄安全")),
            reading_grades=[str(x) for x in data.get("reading_grades", [])],
        )


@dataclass
class IBCurriculumProfile:
    """可选 IB 课程映射（PYP / MYP / DP，按学段互斥，不混入关键词标签）。"""

    pyp_themes: list[str] = field(default_factory=list)
    pyp_concepts: list[str] = field(default_factory=list)
    myp_global_contexts: list[str] = field(default_factory=list)
    myp_projects: list[str] = field(default_factory=list)
    dp_subjects: list[str] = field(default_factory=list)
    tok_connections: list[str] = field(default_factory=list)
    ee_depth: str | None = None
    dp_lang_a: list[str] = field(default_factory=list)
    learner_profile: list[str] = field(default_factory=list)
    atl_skills: list[str] = field(default_factory=list)
    cultural_perspectives: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pyp_themes": list(self.pyp_themes),
            "pyp_concepts": list(self.pyp_concepts),
            "myp_global_contexts": list(self.myp_global_contexts),
            "myp_projects": list(self.myp_projects),
            "dp_subjects": list(self.dp_subjects),
            "tok_connections": list(self.tok_connections),
            "ee_depth": self.ee_depth,
            "dp_lang_a": list(self.dp_lang_a),
            "learner_profile": list(self.learner_profile),
            "atl_skills": list(self.atl_skills),
            "cultural_perspectives": list(self.cultural_perspectives),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> IBCurriculumProfile:
        if not data:
            return cls()
        return cls(
            pyp_themes=[str(x) for x in data.get("pyp_themes", [])],
            pyp_concepts=[str(x) for x in data.get("pyp_concepts", [])],
            myp_global_contexts=[str(x) for x in data.get("myp_global_contexts", [])],
            myp_projects=[str(x) for x in data.get("myp_projects", [])],
            dp_subjects=[str(x) for x in data.get("dp_subjects", [])],
            tok_connections=[str(x) for x in data.get("tok_connections", [])],
            ee_depth=str(data["ee_depth"]) if data.get("ee_depth") else None,
            dp_lang_a=[str(x) for x in data.get("dp_lang_a", [])],
            learner_profile=[str(x) for x in data.get("learner_profile", [])],
            atl_skills=[str(x) for x in data.get("atl_skills", [])],
            cultural_perspectives=[str(x) for x in data.get("cultural_perspectives", [])],
        )


@dataclass
class FormatEffortProfile:
    """文献形态、阅读负荷与丛书序列关系。"""

    edition_type: str = "原著"
    book_format: str = "纯文字小说"
    page_count: int | None = None
    length_bucket: str | None = None
    illustration_ratio: str = "纯文字"
    series_name: str | None = None
    series_order: int | None = None
    series_sequential: bool = False

    def __post_init__(self) -> None:
        if self.length_bucket is None and self.page_count is not None:
            self.length_bucket = derive_length_bucket(self.page_count)

    @property
    def is_series(self) -> bool:
        return bool(self.series_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_type": self.edition_type,
            "book_format": self.book_format,
            "page_count": self.page_count,
            "length_bucket": self.length_bucket,
            "illustration_ratio": self.illustration_ratio,
            "series_name": self.series_name,
            "series_order": self.series_order,
            "series_sequential": self.series_sequential,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> FormatEffortProfile:
        if not data:
            return cls()
        return cls(
            edition_type=str(data.get("edition_type", "原著")),
            book_format=str(data.get("book_format", "纯文字小说")),
            page_count=int(data["page_count"]) if data.get("page_count") is not None else None,
            length_bucket=str(data["length_bucket"]) if data.get("length_bucket") else None,
            illustration_ratio=str(data.get("illustration_ratio", "纯文字")),
            series_name=str(data["series_name"]) if data.get("series_name") else None,
            series_order=int(data["series_order"])
            if data.get("series_order") is not None
            else None,
            series_sequential=bool(data.get("series_sequential", False)),
        )


@dataclass
class SubjectTopicProfile:
    """核心主题（受控正交学科/体裁）与可复用开放主题词。"""

    fiction_type: str | None = None
    genres: list[str] = field(default_factory=list)
    micro_topics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fiction_type": self.fiction_type,
            "genres": list(self.genres),
            "micro_topics": list(self.micro_topics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SubjectTopicProfile:
        if not data:
            return cls()
        return cls(
            fiction_type=str(data["fiction_type"]) if data.get("fiction_type") else None,
            genres=[str(x) for x in data.get("genres", [])],
            micro_topics=[str(x) for x in data.get("micro_topics", [])],
        )


@dataclass
class ExperienceProfile:
    """阅读体验、情绪氛围、叙事节奏与主角特征。"""

    moods: list[str] = field(default_factory=list)
    pacing_styles: list[str] = field(default_factory=list)
    protagonist_types: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "moods": list(self.moods),
            "pacing_styles": list(self.pacing_styles),
            "protagonist_types": list(self.protagonist_types),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ExperienceProfile:
        if not data:
            return cls()
        return cls(
            moods=[str(x) for x in data.get("moods", [])],
            pacing_styles=[str(x) for x in data.get("pacing_styles", [])],
            protagonist_types=[str(x) for x in data.get("protagonist_types", [])],
        )


@dataclass
class SchoolOperationProfile:
    """校本功能场景、荣誉奖项与动态运营标签。"""

    scenarios: list[str] = field(default_factory=list)
    awards: list[str] = field(default_factory=list)
    campus_tags: list[str] = field(default_factory=list)
    borrow_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenarios": list(self.scenarios),
            "awards": list(self.awards),
            "campus_tags": list(self.campus_tags),
            "borrow_count": int(self.borrow_count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SchoolOperationProfile:
        if not data:
            return cls()
        return cls(
            scenarios=[str(x) for x in data.get("scenarios", [])],
            awards=[str(x) for x in data.get("awards", [])],
            campus_tags=[str(x) for x in data.get("campus_tags", [])],
            borrow_count=int(data.get("borrow_count", 0)),
        )


@dataclass
class Book:
    """图书馆藏书实体，兼容扁平标签列表与结构化主题/分级画像。"""

    id: str
    title: str
    author: str
    description: str = ""
    tags: list[str] = field(default_factory=list)
    year: int | None = None
    language: str = "中文简体"
    isbn: str | None = None
    readability: ReadabilityProfile = field(default_factory=ReadabilityProfile)
    ib: IBCurriculumProfile = field(default_factory=IBCurriculumProfile)
    format_info: FormatEffortProfile = field(default_factory=FormatEffortProfile)
    subjects: SubjectTopicProfile = field(default_factory=SubjectTopicProfile)
    experience: ExperienceProfile = field(default_factory=ExperienceProfile)
    operations: SchoolOperationProfile = field(default_factory=SchoolOperationProfile)

    def __post_init__(self) -> None:
        lang_norm = TAG_SYNONYMS.get(self.language.strip().lower())
        if lang_norm in ("中文简体", "中文繁体", "英文原版", "中英双语"):
            self.language = lang_norm

    def tags_by_dimension(self) -> dict[str, list[str]]:
        """按六大核心维度汇总当前图书的所有结构化标签。"""
        readability_tags = list(self.readability.interest_levels)
        if self.readability.lexile:
            readability_tags.append(f"Lexile:{self.readability.lexile}")
        if self.readability.cefr:
            readability_tags.append(f"CEFR:{self.readability.cefr}")
        if self.readability.zh_level:
            readability_tags.append(self.readability.zh_level)
        if self.readability.content_advisory:
            readability_tags.append(self.readability.content_advisory)

        ib_tags = [
            *self.ib.pyp_themes,
            *self.ib.pyp_concepts,
            *self.ib.myp_global_contexts,
            *self.ib.myp_projects,
            *self.ib.dp_subjects,
            *self.ib.tok_connections,
            *([self.ib.ee_depth] if self.ib.ee_depth else []),
            *self.ib.dp_lang_a,
            *self.ib.learner_profile,
            *self.ib.atl_skills,
            *self.ib.cultural_perspectives,
        ]

        format_tags = [self.language, self.format_info.book_format]
        if self.format_info.length_bucket:
            format_tags.append(self.format_info.length_bucket)
        if self.format_info.illustration_ratio:
            format_tags.append(self.format_info.illustration_ratio)
        if self.format_info.series_name:
            format_tags.append(f"系列:{self.format_info.series_name}")

        subject_tags = [
            *([self.subjects.fiction_type] if self.subjects.fiction_type else []),
            *self.subjects.genres,
            *self.subjects.micro_topics,
        ]

        exp_tags = [
            *self.experience.moods,
            *self.experience.pacing_styles,
            *self.experience.protagonist_types,
        ]

        op_tags = [
            *self.operations.scenarios,
            *self.operations.awards,
            *self.operations.campus_tags,
        ]

        return {
            "readability": readability_tags,
            "ib": ib_tags,
            "format_info": format_tags,
            "subjects": subject_tags,
            "experience": exp_tags,
            "operations": op_tags,
        }

    def keyword_tags(self) -> list[str]:
        """返回干净的关键词标签（仅包含受控核心学科/体裁与精选开放主题词，不混入分级或 IB 课程词）。"""
        candidates = [*self.subjects.genres, *self.subjects.micro_topics]
        if not candidates:
            candidates = list(self.tags)
        seen: set[str] = set()
        result: list[str] = []
        for item in candidates:
            cleaned = item.strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                result.append(cleaned)
        return result

    def ib_mapping_tags(self) -> list[str]:
        """返回独立的 IB 课程映射标签列表（去重，不含空泛 PYP 概念词）。"""
        candidates = [
            *self.ib.pyp_themes,
            *self.ib.myp_global_contexts,
            *self.ib.myp_projects,
            *self.ib.dp_subjects,
            *self.ib.tok_connections,
            *([self.ib.ee_depth] if self.ib.ee_depth else []),
            *self.ib.dp_lang_a,
        ]
        return list(dict.fromkeys(c.strip() for c in candidates if c.strip()))

    def all_tags(self, include_metadata_badges: bool = False) -> list[str]:
        """返回去重后的综合标签列表（供馆藏多维检索与推荐引擎使用）。"""
        candidates: list[str] = [
            *self.subjects.genres,
            *self.subjects.micro_topics,
            *self.ib.pyp_themes,
            *self.ib.pyp_concepts,
            *self.ib.myp_global_contexts,
            *self.ib.dp_subjects,
            *self.ib.tok_connections,
            *self.ib.learner_profile,
            *self.ib.cultural_perspectives,
            *self.experience.moods,
            *self.experience.pacing_styles,
            *self.experience.protagonist_types,
            *self.operations.scenarios,
            *self.operations.awards,
            *self.operations.campus_tags,
            *self.tags,
        ]
        if include_metadata_badges:
            candidates.extend(self.readability.interest_levels)
            candidates.append(self.readability.content_advisory)
            candidates.append(self.format_info.book_format)
            if self.subjects.fiction_type:
                candidates.append(self.subjects.fiction_type)

        seen: set[str] = set()
        result: list[str] = []
        for item in candidates:
            cleaned = item.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                result.append(cleaned)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "author": self.author,
            "description": self.description,
            "tags": list(self.tags),
            "year": self.year,
            "language": self.language,
            "isbn": self.isbn,
            "readability": self.readability.to_dict(),
            "ib": self.ib.to_dict(),
            "format_info": self.format_info.to_dict(),
            "subjects": self.subjects.to_dict(),
            "experience": self.experience.to_dict(),
            "operations": self.operations.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Book:
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            author=str(data["author"]),
            description=str(data.get("description", "")),
            tags=[str(t) for t in data.get("tags", [])],
            year=int(data["year"]) if data.get("year") is not None else None,
            language=str(data.get("language", "中文简体")),
            isbn=str(data["isbn"]) if data.get("isbn") else None,
            readability=ReadabilityProfile.from_dict(data.get("readability")),
            ib=IBCurriculumProfile.from_dict(data.get("ib")),
            format_info=FormatEffortProfile.from_dict(data.get("format_info")),
            subjects=SubjectTopicProfile.from_dict(data.get("subjects")),
            experience=ExperienceProfile.from_dict(data.get("experience")),
            operations=SchoolOperationProfile.from_dict(data.get("operations")),
        )


@dataclass
class ReaderProfile:
    """K-12 读者/教师账号画像，支撑学段护栏、i+1 语言难度匹配与角色视图切换。"""

    user_id: str
    name: str = ""
    role: str = "middle_student"  # primary_student | middle_student | dp_student | teacher
    grade: str | None = None
    lexile_level: int | None = None
    zh_level: str | None = None
    eal_learner: bool = False
    preferred_languages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "name": self.name,
            "role": self.role,
            "grade": self.grade,
            "lexile_level": self.lexile_level,
            "zh_level": self.zh_level,
            "eal_learner": self.eal_learner,
            "preferred_languages": list(self.preferred_languages),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReaderProfile:
        return cls(
            user_id=str(data["user_id"]),
            name=str(data.get("name", "")),
            role=str(data.get("role", "middle_student")),
            grade=str(data["grade"]) if data.get("grade") else None,
            lexile_level=int(data["lexile_level"])
            if data.get("lexile_level") is not None
            else None,
            zh_level=str(data["zh_level"]) if data.get("zh_level") else None,
            eal_learner=bool(data.get("eal_learner", False)),
            preferred_languages=[str(x) for x in data.get("preferred_languages", [])],
        )


@dataclass
class Rating:
    """用户对图书的评分记录（1.0 ~ 5.0）。"""

    user_id: str
    book_id: str
    score: float

    def __post_init__(self) -> None:
        if not (1.0 <= self.score <= 5.0):
            raise ValueError(f"评分必须在 1.0 到 5.0 之间，当前值: {self.score}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "book_id": self.book_id,
            "score": float(self.score),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Rating:
        return cls(
            user_id=str(data["user_id"]),
            book_id=str(data["book_id"]),
            score=float(data["score"]),
        )


@dataclass(frozen=True)
class RecommendationFilter:
    """多维筛选与安全护栏条件（供低年级快捷筛选及 DP/教师课程高级组合检索使用）。"""

    grade: str | None = None
    max_advisory: str | None = None
    lexile_min: int | None = None
    lexile_max: int | None = None
    languages: tuple[str, ...] = ()
    book_formats: tuple[str, ...] = ()
    pyp_themes: tuple[str, ...] = ()
    pyp_concepts: tuple[str, ...] = ()
    myp_contexts: tuple[str, ...] = ()
    dp_subjects: tuple[str, ...] = ()
    tok_only: bool = False
    ee_depth: str | None = None
    learner_profile: tuple[str, ...] = ()
    moods: tuple[str, ...] = ()
    scenarios: tuple[str, ...] = ()
    discover_hidden_gems: bool = False


@dataclass(frozen=True)
class TagSuggestion:
    """自动打标签引擎给出的多维候选标签、受控属性、置信度与人工复核标记。"""

    tag: str
    score: float
    matched_keywords: tuple[str, ...] = ()
    dimension: str = "subjects"
    subdimension: str = "genres"
    is_controlled: bool = True
    needs_review: bool = False


@dataclass(frozen=True)
class Recommendation:
    """单条图书推荐结果，包含多策略评分拆解与可解释推荐理由。"""

    book: Book
    score: float
    content_score: float = 0.0
    collaborative_score: float = 0.0
    popularity_score: float = 0.0
    reading_fit_score: float = 0.0
    reasons: tuple[str, ...] = ()
