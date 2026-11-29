"""Curio（奇阅）：面向 IB K-12 图书馆的多维图书打标签与分级推荐系统。"""

from curio.models import (
    Book,
    ExperienceProfile,
    FormatEffortProfile,
    IBCurriculumProfile,
    Rating,
    ReadabilityProfile,
    ReaderProfile,
    Recommendation,
    RecommendationFilter,
    SchoolOperationProfile,
    SubjectTopicProfile,
    TagSuggestion,
)
from curio.excel import (
    ExcelBookTagEntry,
    ExcelRow,
    ExcelSheetData,
    ExcelTaggingResult,
    create_xlsx,
    read_xlsx,
    tag_excel_books,
)
from curio.recommender import BookRecommender
from curio.storage import LibraryRepository
from curio.tagging import BookTagger
from curio.taxonomy import (
    CONTROLLED_VOCABULARIES,
    DIMENSION_LABELS,
    export_taxonomy_json_schema,
    format_academic_summary,
    format_junior_badges,
    parse_lexile,
)

__all__ = [
    "Book",
    "ReadabilityProfile",
    "IBCurriculumProfile",
    "FormatEffortProfile",
    "SubjectTopicProfile",
    "ExperienceProfile",
    "SchoolOperationProfile",
    "ReaderProfile",
    "Rating",
    "Recommendation",
    "RecommendationFilter",
    "TagSuggestion",
    "BookTagger",
    "BookRecommender",
    "LibraryRepository",
    "ExcelRow",
    "ExcelSheetData",
    "ExcelBookTagEntry",
    "ExcelTaggingResult",
    "read_xlsx",
    "create_xlsx",
    "tag_excel_books",
    "CONTROLLED_VOCABULARIES",
    "DIMENSION_LABELS",
    "export_taxonomy_json_schema",
    "format_academic_summary",
    "format_junior_badges",
    "parse_lexile",
]
