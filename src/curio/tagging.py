"""Curio 图书打标引擎：简洁正交主题词表、拆分与去重折叠、OutputGuardrail 与可选 IB 课程映射。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.tools import RunContext
from pydantic_ai_harness import GuardrailResult, OutputGuardrail

from curio.harness_enrichment import (
    build_model_settings,
    resolve_harness_model,
    resolve_reasoning_effort,
)
from curio.models import Book, TagSuggestion
from curio.taxonomy import (
    ALL_GENRES,
    CONTENT_ADVISORY_LEVELS,
    CONTENT_ADVISORY_SEVERITY,
    CONTROLLED_VOCABULARIES,
    FICTION_GENRES,
    MAX_BOOK_TAGS,
    NONFICTION_GENRES,
    READING_GRADES,
    SIMILAR_TAG_GROUPS,
    TAG_EN,
    TAG_SYNONYMS,
    VAGUE_BANNED_TAGS,
    derive_length_bucket,
    grade_to_band_index,
    parse_lexile,
    strip_bilingual_suffix,
)
from curio.text_utils import TfidfVectorizer, cosine_similarity, tokenize_text
from curio.usage import TokenUsage, extract_token_usage

# 关键词规则键：(dimension, subdimension, canonical_tag, is_controlled, needs_review)
RuleKey = tuple[str, str, str, bool, bool]

# 核心打标规则（安全护栏、载体形态、简洁原子受控学科/体裁与可复用主题词）
STRUCTURED_TAG_RULES: dict[RuleKey, tuple[str, ...]] = {
    # 安全分级护栏（强制标记人工复核）
    ("readability", "content_advisory", "高年级慎读", True, True): (
        "凶案", "杀害", "杀人", "战乱", "战争残酷", "霸凌", "心理创伤", "抑郁",
        "文化大革命", "政治动荡", "黑暗森林", "离奇死亡", "血腥",
    ),
    ("readability", "content_advisory", "轻度冲突", True, True): (
        "离世", "告别", "校园摩擦", "外貌差异", "转学", "孤儿", "偏见",
    ),
    # 载体形态
    ("format_info", "book_format", "图像小说/漫画", True, False): (
        "图像小说", "漫画", "graphic novel", "comic", "comics", "manga",
    ),
    # 虚构体裁（简洁原子受控词）
    ("subjects", "genres", "经典文学", True, False): (
        "魔幻现实主义", "活着", "百年孤独", "文学", "经典", "作品选", "散文", "literature", "classic",
    ),
    ("subjects", "genres", "奇幻", True, False): ("魔法", "巫师", "霍格沃茨", "奇幻", "fantasy", "magic", "wizard"),
    ("subjects", "genres", "科幻", True, False): (
        "科幻", "外星", "三体", "火星", "宇航员", "太空", "飞船", "银河帝国", "sci-fi", "science fiction",
    ),
    ("subjects", "genres", "反乌托邦", True, False): ("反乌托邦", "极权", "乌托邦", "dystopia", "dystopian", "brave new world"),
    ("subjects", "genres", "推理", True, False): ("推理", "密室", "凶案", "侦探", "嫌疑人", "mystery", "detective"),
    ("subjects", "genres", "悬疑", True, False): ("悬疑", "谜团", "suspense", "thriller"),
    ("subjects", "genres", "历史小说", True, False): ("历史小说", "historical fiction"),
    ("subjects", "genres", "校园", True, False): ("校园", "转学", "同学", "学校", "school"),
    ("subjects", "genres", "成长", True, False): ("青春期", "少年成长", "自我接纳", "coming-of-age"),
    ("subjects", "genres", "动物故事", True, False): ("小猪", "蜘蛛", "动物", "毛毛虫"),
    ("subjects", "genres", "神话", True, False): ("神话", "mythology"),
    ("subjects", "genres", "民间传说", True, False): ("民间传说", "folklore"),
    ("subjects", "genres", "幽默", True, False): ("搞笑", "幽默", "爆笑", "小屁孩", "humor", "funny"),
    # 非虚构学科/主题（简洁原子受控词）
    ("subjects", "genres", "哲学", True, False): ("哲学", "思辨", "philosophy"),
    ("subjects", "genres", "伦理", True, False): ("伦理", "伦理学", "道德", "电车难题", "ethics", "moral"),
    ("subjects", "genres", "心理学", True, False): ("心理学", "认知偏差", "直觉系统", "行为心理学", "情绪管理", "psychology", "cognitive"),
    ("subjects", "genres", "政治", True, False): ("政治", "政体", "民主", "议会", "politics", "political", "government", "democracy"),
    ("subjects", "genres", "社会", True, False): ("社会制度", "平权", "社会学", "society", "sociology"),
    ("subjects", "genres", "经济", True, False): ("经济学", "货币", "微观经济", "economics", "economy"),
    ("subjects", "genres", "商业", True, False): ("商业", "投资", "创业", "管理", "business", "finance"),
    ("subjects", "genres", "历史", True, False): (
        "历史", "明朝", "万历", "人类简史", "二战", "革命", "帝国", "文明", "history", "historical", "civilization",
    ),
    ("subjects", "genres", "传记", True, False): ("传记", "生平", "自传", "biography", "memoir"),
    ("subjects", "genres", "地理", True, False): ("地理", "地貌", "山水", "geography"),
    ("subjects", "genres", "地域文化", True, False): ("风物", "民俗", "地域文化", "非遗"),
    ("subjects", "genres", "数学", True, False): (
        "数学", "数学家", "几何", "代数", "微积分", "概率", "mathematics", "math", "maths", "mathematician",
    ),
    ("subjects", "genres", "物理", True, False): ("物理", "物理学", "力学", "电磁", "光学", "physics"),
    ("subjects", "genres", "化学", True, False): ("化学", "分子", "元素", "chemistry"),
    ("subjects", "genres", "天文", True, False): ("天文", "宇宙", "航天", "星球", "astronomy", "cosmos"),
    ("subjects", "genres", "生物", True, False): ("生物", "植物", "演化", "biology", "evolution"),
    ("subjects", "genres", "生态", True, False): ("生态", "海洋生态", "塑料污染", "环保", "气候", "ecology"),
    ("subjects", "genres", "计算机", True, False): (
        "编程", "代码", "python", "算法", "人工智能", "机器学习", "深度学习", "神经网络",
        "软件工程", "分布式", "数据库", "computer science", "artificial intelligence",
        "machine learning", "programming", "coding", "smarter machines",
    ),
    ("subjects", "genres", "工程", True, False): ("机械", "工程", "工程学", "机器人", "芯片", "engineering", "robotics"),
    ("subjects", "genres", "艺术", True, False): (
        "艺术", "美术", "绘画", "美学", "视觉艺术", "comic art", "art", "painting", "drawing", "illustration",
    ),
    ("subjects", "genres", "设计", True, False): ("设计", "建筑设计", "工业设计", "design"),
    ("subjects", "genres", "运动", True, False): ("田径", "运动", "体育", "sports"),
    ("subjects", "genres", "健康", True, False): ("健康", "医学", "营养", "fitness", "health"),
    ("subjects", "genres", "科普", True, False): ("科普", "百科", "图鉴", "encyclopedia"),
    # 精选可复用开放主题词（2~6字，不含“与”）
    ("subjects", "micro_topics", "Python", False, False): ("python", "pythonic", "装饰器", "迭代器"),
    ("subjects", "micro_topics", "人工智能", False, False): (
        "人工智能", "机器学习", "深度学习", "神经网络", "大模型",
        "artificial intelligence", "machine learning", "smarter machines",
    ),
    ("subjects", "micro_topics", "软件工程", False, False): ("软件工程", "重构", "单元测试", "敏捷"),
    ("subjects", "micro_topics", "分布式系统", False, False): ("分布式", "共识", "流处理", "存储引擎"),
    ("subjects", "micro_topics", "女性科学家", False, False): ("女性科学家", "非裔女数学家"),
    ("subjects", "micro_topics", "太空探索", False, False): ("火星求生", "载人航天", "太空探索"),
}

# 可选 IB 课程映射规则（仅在显式开启 include_ib=True 时启用，且强制按学段互斥，不含空泛 PYP 概念词）
IB_MAPPING_RULES: dict[RuleKey, tuple[str, ...]] = {
    ("ib", "pyp_themes", "我们是谁", True, False): ("自我", "友谊", "成长", "身份"),
    ("ib", "pyp_themes", "我们身处什么时空", True, False): ("恐龙", "历史", "古文明", "航天"),
    ("ib", "pyp_themes", "我们如何表达自己", True, False): ("绘本", "艺术", "戏剧", "诗歌"),
    ("ib", "pyp_themes", "世界如何运作", True, False): ("机械", "物理", "化学", "工程", "算法", "宇宙"),
    ("ib", "pyp_themes", "我们如何组织自己", True, False): ("社区", "制度", "货币", "经济学"),
    ("ib", "pyp_themes", "共享地球", True, False): ("生态", "海洋", "塑料", "污染", "气候", "环保"),
    ("ib", "myp_global_contexts", "身份认同与关系", True, False): ("身份认同", "友谊", "校园", "青少年"),
    ("ib", "myp_global_contexts", "时空定位", True, False): ("百年历史", "明朝", "革命", "帝国"),
    ("ib", "myp_global_contexts", "个人与文化表达", True, False): ("文学", "艺术", "漫画", "风物", "culture"),
    ("ib", "myp_global_contexts", "科学与技术创新", True, False): ("编程", "python", "人工智能", "工程", "technology"),
    ("ib", "myp_global_contexts", "全球化与可持续发展", True, False): ("生态", "塑料污染", "气候", "sustainability"),
    ("ib", "myp_global_contexts", "公平与发展", True, False): ("平权", "算法偏见", "霸凌", "政治", "politics", "democracy"),
    ("ib", "tok_connections", "TOK:知识与技术", True, False): ("人工智能", "算法偏见", "科技伦理", "artificial intelligence"),
    ("ib", "tok_connections", "TOK:知识与政治", True, False): ("政治", "民主", "politics", "government"),
    ("ib", "tok_connections", "TOK:知识与伦理", True, False): ("伦理", "伦理学", "道德", "ethics", "moral"),
    ("ib", "tok_connections", "TOK:数学", True, False): ("数学", "数学家", "mathematics"),
    ("ib", "tok_connections", "TOK:人文科学", True, False): ("认知偏差", "行为经济学", "心理学"),
    ("ib", "tok_connections", "TOK:历史", True, False): ("明朝", "史料", "百年历史"),
    ("ib", "tok_connections", "TOK:自然科学", True, False): ("物理学", "植物学", "演化"),
}


# 槽位路由表：(dimension, subdimension, vocab_key, is_scalar)
# genres 排在 dp_subjects 之后，保证共享学科名默认路由到 subjects.genres
_ROUTABLE_SLOTS: tuple[tuple[str, str, str, bool], ...] = (
    ("readability", "content_advisory", "content_advisory", True),
    ("readability", "interest_levels", "interest_levels", False),
    ("ib", "pyp_themes", "pyp_themes", False),
    ("ib", "pyp_concepts", "pyp_concepts", False),
    ("ib", "myp_global_contexts", "myp_global_contexts", False),
    ("ib", "myp_projects", "myp_projects", False),
    ("ib", "dp_subjects", "dp_subjects", False),
    ("ib", "tok_connections", "tok_connections", False),
    ("ib", "ee_depth", "ee_depth", True),
    ("ib", "dp_lang_a", "dp_lang_a", False),
    ("ib", "learner_profile", "learner_profile", False),
    ("ib", "atl_skills", "atl_skills", False),
    ("ib", "cultural_perspectives", "cultural_perspectives", False),
    ("format_info", "book_format", "book_format", True),
    ("subjects", "genres", "genres", False),
    ("subjects", "fiction_type", "fiction_type", True),
    ("experience", "moods", "moods", False),
    ("experience", "pacing_styles", "pacing_styles", False),
    ("experience", "protagonist_types", "protagonist_types", False),
    ("operations", "scenarios", "scenarios", False),
    ("operations", "awards", "awards", False),
)

_EXTRA_CONTROLLED_SLOTS: tuple[tuple[str, str, str, bool], ...] = (
    ("readability", "reading_grades", "reading_grades", False),
    ("readability", "cefr", "cefr", True),
    ("readability", "zh_level", "zh_level", True),
    ("format_info", "edition_type", "edition_type", True),
    ("format_info", "length_bucket", "length_bucket", True),
    ("format_info", "illustration_ratio", "illustration_ratio", True),
)

_GRADE_RANGE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:G|Grades?\s*)(\d{1,2})\s*[-–~至到]\s*(?:G|Grades?\s*)?(\d{1,2})(?![0-9])"
    r"|(\d{1,2})\s*[-–~至到]\s*(\d{1,2})\s*年级",
    re.IGNORECASE,
)
_SINGLE_GRADE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:G|Grade\s*)(\d{1,2})(?![0-9])|(\d{1,2})\s*年级",
    re.IGNORECASE,
)
_ZH_GRADE_MAP: dict[str, str] = {
    "六年级": "G6",
    "七年级": "G7",
    "初一": "G7",
    "八年级": "G8",
    "初二": "G8",
    "九年级": "G9",
    "初三": "G9",
    "十年级": "G10",
    "高一": "G10",
    "十一年级": "G11",
    "高二": "G11",
    "十二年级": "G12",
    "高三": "G12",
}
_SENIOR_GENRES: frozenset[str] = frozenset(
    {"反乌托邦", "哲学", "伦理", "心理学", "政治", "社会", "经济", "商业", "经典文学", "物理", "化学"}
)

_LIST_SLOTS: tuple[tuple[str, str], ...] = (
    *((dim, sub) for dim, sub, _, is_scalar in _ROUTABLE_SLOTS if not is_scalar),
    ("subjects", "micro_topics"),
    ("operations", "campus_tags"),
)

_TAG_ROUTING: dict[str, tuple[str, str, bool]] = {
    tag: (dim, sub, is_scalar)
    for dim, sub, vocab_key, is_scalar in _ROUTABLE_SLOTS
    for tag in CONTROLLED_VOCABULARIES[vocab_key]
}

TAGGABLE_CONTROLLED_TAGS: tuple[str, ...] = ALL_GENRES

_BANNED_TOPIC_PUNCT_RE = re.compile(r"[:：?？!！。；;，,、()（）]")
_BANNED_TOPIC_PATTERN_RE = re.compile(
    r"(吗|为什么|为何|如何|怎么办|是否|有必要|被迫|描写|片段|案例|选址|拥堵)"
)
_EN_BANNED_PUNCT_RE = re.compile(r"[:?!.;,]")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]{2,}")

# 非主题类的合法含“与”固定术语（如 IB 维度名称），不参与“与”拆分
_PRESERVED_COMPOUND_TAGS: frozenset[str] = frozenset(
    tag
    for key, vocab in CONTROLLED_VOCABULARIES.items()
    if key != "genres"
    for tag in vocab
    if "与" in tag
)


def tags_conflict(a: str, b: str) -> bool:
    """判断两个标签是否意思相似或带有相同字段（共享 >=2 连续汉字或相同英文词）。"""
    ba, bb = strip_bilingual_suffix(a), strip_bilingual_suffix(b)
    if not ba or not bb:
        return False
    if ba.lower() == bb.lower():
        return True
    if any(ba in group and bb in group for group in SIMILAR_TAG_GROUPS):
        return True
    a_bigrams = {
        run[i : i + 2]
        for run in _CJK_RUN_RE.findall(ba)
        for i in range(len(run) - 1)
    }
    if a_bigrams and any(bg in bb for bg in a_bigrams):
        return True
    a_words = set(_ASCII_WORD_RE.findall(ba.lower()))
    b_words = set(_ASCII_WORD_RE.findall(bb.lower()))
    return bool(a_words & b_words)


def validate_open_topic(zh: str, en: str = "") -> str | None:
    """校验开放主题词格式与语义边界；合法返回 None，违规则返回原因说明。"""
    zh_clean = " ".join(zh.strip().split())
    if not zh_clean:
        return "开放主题词不能为空"
    if "与" in zh_clean:
        return f"开放主题词 '{zh_clean}' 包含“与”，请拆分为简洁的独立标签"
    if _BANNED_TOPIC_PUNCT_RE.search(zh_clean):
        return f"开放主题词 '{zh_clean}' 禁止包含冒号、问号或其他标点"
    if _BANNED_TOPIC_PATTERN_RE.search(zh_clean):
        return f"开放主题词 '{zh_clean}' 属于问句、剧情细节或过度延展短语，不可作为标签"
    if zh_clean in VAGUE_BANNED_TAGS:
        return f"'{zh_clean}' 过于空泛抽象，不可作为关键词标签"

    if _CJK_CHAR_RE.search(zh_clean):
        if not (2 <= len(zh_clean) <= 6):
            return f"中文开放主题词 '{zh_clean}' 长度须为 2~6 字"
    else:
        if not (1 <= len(zh_clean.split()) <= 3 and len(zh_clean) <= 24):
            return f"英文开放主题词 '{zh_clean}' 须为 1~3 词短语"

    en_clean = " ".join(en.strip().split())
    if en_clean:
        if _EN_BANNED_PUNCT_RE.search(en_clean) or len(en_clean.split()) > 4:
            return f"开放主题词英文名 '{en_clean}' 须为 1~4 词名词短语且不含句子标点"
    return None


def _split_compound_tag(raw: str) -> list[str]:
    """将含“与”的拼接标签拆分为多个简洁独立标签。"""
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return []
    base = strip_bilingual_suffix(cleaned)
    if "与" in base and base not in _PRESERVED_COMPOUND_TAGS:
        return [part.strip() for part in base.split("与") if part.strip()]
    return [cleaned]


def fold_redundant_tags(
    tags: Iterable[str],
    *,
    synonyms: dict[str, str] | None = None,
    max_tags: int = MAX_BOOK_TAGS,
) -> list[str]:
    """拆分含“与”拼接词 + 同义归并 + 剔除空泛词 + 相似或同字段冲突仅留其一，并限制上限。"""
    syn = synonyms if synonyms is not None else TAG_SYNONYMS
    controlled_set = set(ALL_GENRES)
    result: list[str] = []
    result_meta: list[tuple[str, bool]] = []  # (base, is_controlled)

    for raw in tags:
        for piece in _split_compound_tag(raw):
            direct = syn.get(piece.lower())
            if direct:
                tag, base = direct, direct
            else:
                raw_base = strip_bilingual_suffix(piece)
                norm_base = syn.get(raw_base.lower(), raw_base)
                tag = norm_base if norm_base != raw_base or norm_base in TAG_EN else piece
                base = norm_base

            if not base or base in VAGUE_BANNED_TAGS:
                continue
            is_ctrl = base in controlled_set

            conflict_idx = next(
                (idx for idx, (prev_base, _) in enumerate(result_meta) if tags_conflict(prev_base, base)),
                None,
            )
            if conflict_idx is not None:
                prev_base, prev_ctrl = result_meta[conflict_idx]
                # 同义/同字段冲突时保留更核心（受控优先）或更简洁（更短）的 1 个
                if (is_ctrl and not prev_ctrl) or (is_ctrl == prev_ctrl and len(base) < len(prev_base)):
                    result[conflict_idx] = tag
                    result_meta[conflict_idx] = (base, is_ctrl)
                continue

            result.append(tag)
            result_meta.append((base, is_ctrl))

    return result[: min(max_tags, MAX_BOOK_TAGS)]


class ControlledTag(BaseModel):
    """核心受控学科/体裁标签（由简洁原子词表枚举强约束）及原文依据。"""

    tag: Literal[*TAGGABLE_CONTROLLED_TAGS]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(description="简介中直接支持该标签的原文片段")


class OpenTopic(BaseModel):
    """可跨书复用的简洁开放主题词（中英双语，宁缺毋滥，不含“与”）及原文依据。"""

    zh: str = Field(description="简洁名词性主题词中文名，2~6字，禁止“与”、标点与问句")
    en: str = Field(description="Concise English noun-phrase topic, 1-3 words")
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(description="简介中直接支持该主题的原文片段")

    @model_validator(mode="after")
    def _check_format(self) -> OpenTopic:
        err = validate_open_topic(self.zh, self.en)
        if err:
            raise ValueError(err)
        return self


class BookTagOutput(BaseModel):
    """LLM 结构化图书打标输出（简洁受控主题 + 可选 0~2 个开放主题 + 安全分级 + 拒答）。"""

    insufficient_context: bool = Field(
        default=False,
        description="若简介过短或仅为营销宣传语、缺乏实质内容则设为 true",
    )
    content_advisory: Literal[*CONTENT_ADVISORY_LEVELS] = Field(
        default="全龄安全",
        description="K-12 内容敏感度护栏分级（宁严勿松），独立输出不混入关键词标签",
    )
    advisory_evidence: str = Field(
        default="",
        description="非全龄安全时必须给出简介中的原文依据",
    )
    reading_grades: list[Literal[*READING_GRADES]] = Field(
        default_factory=list,
        description="根据简介判断的适合阅读年级（G6–G12，按从低到高排序）",
    )
    controlled_tags: list[ControlledTag] = Field(default_factory=list)
    micro_topics: list[OpenTopic] = Field(default_factory=list)


class BilingualBookTagOutput(BookTagOutput):
    """Excel 打标时，在同一次模型调用中根据原始简介生成双语摘要。"""

    description_zh: str = Field(default="", description="简体中文书籍简介；信息不足时留空")
    description_en: str = Field(
        default="", description="Equivalent English synopsis; empty if context is insufficient"
    )

    @model_validator(mode="after")
    def _check_descriptions(self) -> BilingualBookTagOutput:
        if self.insufficient_context:
            return self
        if not _CJK_CHAR_RE.search(self.description_zh):
            raise ValueError("description_zh 必须填写中文简介")
        if not re.search(r"[A-Za-z]", self.description_en) or _CJK_CHAR_RE.search(self.description_en):
            raise ValueError("description_en 必须填写英文简介，不要混入中文")
        for topic in self.micro_topics:
            if not re.search(r"[A-Za-z]", topic.en) or _CJK_CHAR_RE.search(topic.en):
                raise ValueError("每个开放主题词都必须提供英文名 en")
        return self


def _validate_tag_output(
    _ctx: RunContext[None],
    output: object,
) -> GuardrailResult:
    """OutputGuardrail：拦截超量（>5个）、语义相似或带有相同字段的冲突标签并触发重试。"""
    if not isinstance(output, BookTagOutput) or output.insufficient_context:
        return GuardrailResult.allow()

    if output.content_advisory != "全龄安全" and not output.advisory_evidence.strip():
        return GuardrailResult.retry(
            "content_advisory 非全龄安全时，必须填写简介中的原文依据 advisory_evidence。"
        )
    if len(output.controlled_tags) + len(output.micro_topics) > MAX_BOOK_TAGS:
        return GuardrailResult.retry(
            f"每本书最多输出 {MAX_BOOK_TAGS} 个标签（当前共 {len(output.controlled_tags) + len(output.micro_topics)} 个），请精简。"
        )
    if len(output.micro_topics) > 2:
        return GuardrailResult.retry(
            f"micro_topics 最多输出 2 个简洁主题词（当前 {len(output.micro_topics)} 个），受控词已准确时请留空。"
        )

    seen: list[str] = []
    for item in output.controlled_tags:
        for prev in seen:
            if tags_conflict(prev, item.tag):
                return GuardrailResult.retry(
                    f"受控标签 '{item.tag}' 与 '{prev}' 意思相似或带有相同字段，请仅保留其中 1 个。"
                )
        seen.append(item.tag)

    for item in output.micro_topics:
        norm = TAG_SYNONYMS.get(item.zh.strip().lower(), item.zh.strip())
        if norm in ALL_GENRES:
            return GuardrailResult.retry(
                f"开放主题词 '{item.zh}' 属于受控词表（对应 '{norm}'），请勿在 micro_topics 中重复输出。"
            )
        for prev in seen:
            if tags_conflict(prev, norm):
                return GuardrailResult.retry(
                    f"开放主题词 '{item.zh}' 与已选标签 '{prev}' 意思相似或带有相同字段，请仅保留最简洁的 1 个。"
                )
        seen.append(norm)

    return GuardrailResult.allow()


def _build_tagging_instructions() -> str:
    return (
        "你是 Curio（奇阅）图书馆的图书主题编目专家。请仅根据提供的书籍元数据与简介完成简洁、可复用的结构化打标：\n"
        f"1. 每本书总共最多输出 {MAX_BOOK_TAGS} 个标签（controlled_tags 与 micro_topics 合计不超过 {MAX_BOOK_TAGS} 个），标签尽量简洁（优先 2~4 字）。\n"
        "2. controlled_tags：从以下受控词表选 1~3 个最核心的学科或体裁，严禁造词。\n"
        "3. micro_topics：可选输出 0~2 个（宁缺毋滥）可跨书复用的简洁名词性主题词（中文 2~6 字，英文 1~3 词）；受控词已足够准确时直接返回 []。\n"
        "   - 禁止含“与”的拼接标签（如“政治与社会”“科学与技术”应拆分为独立标签）。\n"
        "   - 禁止意思相似（如“经济/商业”“推理/悬疑”“天文/宇宙”）或带有相同字段（如“数学”与“数学思维”、“政治”与“英国政治”、“人工智能”与“人工智能风险”）的标签并存，仅保留最简洁的 1 个。\n"
        "   - 禁止问句/标点长句（如“电车难题：少数人牺牲有必要吗”）、局部剧情举例（如“被迫迁徙”“咖啡店选址”“交通拥堵”）及空泛词（如“变化”“联系”“原因”“功能”“观点”）。\n"
        "4. 每个标签必须附带 0~1 的 confidence 与简介原文依据 evidence；若提示了“馆藏分类号参考”，仅作消歧参考，须以简介为准。\n"
        "5. 若简介过短或仅为营销宣传语、缺乏实质信息，设 insufficient_context=true 并留空标签列表与适合阅读年级。\n"
        "6. content_advisory 独立执行安全分级（全龄安全 / 轻度冲突 / 高年级慎读），非全龄安全必须填写 advisory_evidence。\n"
        "7. reading_grades 根据简介的主题深度、语言难度与内容敏感度判断适合阅读的年级（仅限 G6–G12，可多选，按从低到高排序，如 [\"G6\", \"G7\", \"G8\"]）。\n\n"
        f"受控词表：\n"
        f"- 虚构体裁：{'、'.join(FICTION_GENRES)}\n"
        f"- 非虚构学科：{'、'.join(NONFICTION_GENRES)}"
    )


def _build_book_prompt(book: Book, *, classification_hint: str | None = None) -> str:
    lines = [
        f"书名：{book.title}",
        f"作者：{book.author}",
        f"语种：{book.language}",
    ]
    if classification_hint:
        lines.append(f"馆藏分类号参考：{classification_hint}")
    if book.readability.lexile:
        lines.append(f"蓝思：{book.readability.lexile}")
    if book.format_info.page_count:
        lines.append(f"页数：{book.format_info.page_count}")
    if book.readability.interest_levels:
        lines.append(f"已知适读学段：{', '.join(book.readability.interest_levels)}")
    if book.subjects.fiction_type:
        lines.append(f"已知分类：{book.subjects.fiction_type}")
    lines.append(f"简介：{book.description}")
    return "\n".join(lines)


def create_book_tagging_agent(
    model: str | Model,
    *,
    reasoning_effort: str | None = None,
) -> tuple[Agent[None, BookTagOutput], str]:
    """创建基于 Pydantic AI 结构化输出与 OutputGuardrail 的图书打标 Agent。"""
    resolved_model, model_label, is_external_llm = resolve_harness_model(model)
    resolved_effort = (
        resolve_reasoning_effort(model, reasoning_effort) if is_external_llm else None
    )
    model_settings = build_model_settings(
        model_label,
        is_external_llm=is_external_llm,
        reasoning_effort=resolved_effort,
    )
    agent: Agent[None, BookTagOutput] = Agent(
        resolved_model,
        output_type=BookTagOutput,
        instructions=_build_tagging_instructions(),
        capabilities=[
            OutputGuardrail[None](
                _validate_tag_output,
                id="curio_tag_output_guardrail",
            )
        ],
        retries=3,
        model_settings=model_settings,
    )
    return agent, model_label


def _append_unique(target: list[str], value: str) -> None:
    if all(existing.lower() != value.lower() for existing in target):
        target.append(value)


def _ib_slot_allowed(book: Book, subdimension: str) -> bool:
    """按学段互斥过滤可选 IB 课程映射：中学/DP 书目严禁输出 PYP 标签，小学书目不输出 DP/TOK。"""
    bands = {
        b
        for lvl in book.readability.interest_levels
        if (b := grade_to_band_index(lvl)) is not None
    }
    if not bands:
        return True
    if subdimension in ("pyp_themes", "pyp_concepts"):
        return min(bands) <= 2
    if subdimension in ("myp_global_contexts", "myp_projects"):
        return any(3 <= b <= 4 for b in bands)
    if subdimension in ("dp_subjects", "tok_connections", "ee_depth", "dp_lang_a"):
        return max(bands) >= 4
    return True


class BookTagger:
    """图书主题打标、同义/相似归并、受控词表校验与可选 IB 课程映射引擎。"""

    def __init__(
        self,
        structured_rules: dict[RuleKey, tuple[str, ...]] | None = None,
        synonyms: dict[str, str] | None = None,
        *,
        model: str | Model | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.structured_rules: dict[RuleKey, tuple[str, ...]] = dict(
            structured_rules or STRUCTURED_TAG_RULES
        )
        self.synonyms: dict[str, str] = {
            k.strip().lower(): v for k, v in (synonyms or TAG_SYNONYMS).items()
        }
        self._agent: Agent[None, BookTagOutput] | None = None
        self.model_name: str | None = None
        self.last_usage: TokenUsage = TokenUsage()
        self.last_descriptions: tuple[str, str] = ("", "")
        if model is not None and (
            isinstance(model, Model) or resolve_harness_model(model)[2]
        ):
            self._agent, self.model_name = create_book_tagging_agent(
                model, reasoning_effort=reasoning_effort
            )

    @property
    def uses_llm(self) -> bool:
        return self._agent is not None

    def normalize_tag(self, raw_tag: str) -> str:
        """清洗并归一化单个标签（去空白 + 中英双语同义词映射）。"""
        cleaned = " ".join(raw_tag.strip().split())
        return self.synonyms.get(cleaned.lower(), cleaned) if cleaned else ""

    def normalize_tags(self, tags: Iterable[str]) -> list[str]:
        """批量归一化并去重（保持首次出现顺序）。"""
        seen: set[str] = set()
        result: list[str] = []
        for raw in tags:
            tag = self.normalize_tag(raw)
            if not tag:
                continue
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                result.append(tag)
        return result

    def fold_tags(self, tags: Iterable[str], *, max_tags: int = MAX_BOOK_TAGS) -> list[str]:
        """拆分含“与”标签并执行同义/相似/同字段折叠，最多保留 max_tags（<=5）个。"""
        return fold_redundant_tags(tags, synonyms=self.synonyms, max_tags=max_tags)

    def route_tag_to_dimension(self, book: Book, tag: str) -> tuple[str, str, bool]:
        """将单个规范标签路由并写入对应结构化槽位，返回 (dimension, subdimension, is_controlled)。"""
        norm = self.normalize_tag(tag)
        if not norm:
            return ("subjects", "micro_topics", False)

        slot = _TAG_ROUTING.get(norm)
        if slot is not None:
            dim, sub, is_scalar = slot
            container = getattr(book, dim)
            if is_scalar:
                setattr(container, sub, norm)
            else:
                _append_unique(getattr(container, sub), norm)
            if sub == "genres" and book.subjects.fiction_type is None:
                book.subjects.fiction_type = "虚构" if norm in FICTION_GENRES else "非虚构"
            return (dim, sub, True)

        if norm == "沧海遗珠" or "书单" in norm or "推荐" in norm:
            _append_unique(book.operations.campus_tags, norm)
            return ("operations", "campus_tags", False)

        _append_unique(book.subjects.micro_topics, norm)
        return ("subjects", "micro_topics", False)

    def add_tags(self, book: Book, tags: Iterable[str]) -> list[str]:
        """手动为书籍追加标签（自动拆分含“与”词、归一化并路由到对应结构化槽位）。"""
        expanded = [piece for raw in tags for piece in _split_compound_tag(raw)]
        normalized = self.normalize_tags(expanded)
        book.tags = self.normalize_tags([*book.tags, *normalized])
        for tag in normalized:
            self.route_tag_to_dimension(book, tag)
        return book.tags

    def remove_tags(self, book: Book, tags: Iterable[str]) -> list[str]:
        """从书籍移除指定标签（同时清理扁平标签与结构化列表中的对应项）。"""
        to_remove = {self.normalize_tag(t).lower() for t in tags if t.strip()}
        book.tags = [
            t for t in book.tags if self.normalize_tag(t).lower() not in to_remove
        ]
        for dim, sub in _LIST_SLOTS:
            list_field = getattr(getattr(book, dim), sub)
            list_field[:] = [
                x for x in list_field if self.normalize_tag(x).lower() not in to_remove
            ]
        return book.tags

    def set_tags(self, book: Book, tags: Iterable[str]) -> list[str]:
        """覆盖设置书籍的通用标签列表并同步到对应维度。"""
        expanded = [piece for raw in tags for piece in _split_compound_tag(raw)]
        book.tags = self.normalize_tags(expanded)
        for tag in book.tags:
            self.route_tag_to_dimension(book, tag)
        return book.tags

    def validate_book_controlled_tags(self, book: Book) -> list[str]:
        """校验书籍所有受控枚举字段是否严格落在受控词表内，返回违规描述列表。"""
        errors: list[str] = []
        if book.language not in CONTROLLED_VOCABULARIES["language"]:
            errors.append(f"language 取值不在受控词表内: '{book.language}'")
        if book.readability.lexile and parse_lexile(book.readability.lexile) is None:
            errors.append(f"lexile 格式无效: '{book.readability.lexile}'")

        for dim, sub, vocab_key, is_scalar in (*_ROUTABLE_SLOTS, *_EXTRA_CONTROLLED_SLOTS):
            allowed = CONTROLLED_VOCABULARIES[vocab_key]
            val = getattr(getattr(book, dim), sub)
            if is_scalar:
                if val is not None and val not in allowed:
                    errors.append(f"{vocab_key} 取值不在受控词表内: '{val}'")
            else:
                for item in val:
                    if item not in allowed:
                        errors.append(f"{vocab_key} 包含非受控词表项: '{item}'")
        return errors

    def _suggest_with_grades(
        self,
        book: Book,
        corpus: list[Book] | None = None,
        max_tags: int = MAX_BOOK_TAGS,
        min_score: float = 0.25,
        exclude_existing: bool = False,
        *,
        classification_hint: str | None = None,
        include_ib: bool = False,
        bilingual_descriptions: bool = False,
    ) -> tuple[list[TagSuggestion], list[str]]:
        self.last_usage = TokenUsage()
        self.last_descriptions = ("", "")
        raw: list[TagSuggestion] = self._lexile_suggestions(book)
        if self._agent is not None:
            llm_tags, reading_grades = self._llm_suggestions(
                book,
                min_score,
                classification_hint=classification_hint,
                bilingual_descriptions=bilingual_descriptions,
            )
            raw.extend(llm_tags)
        else:
            rule_tags = self._rule_and_knn_suggestions(book, corpus, include_ib=include_ib)
            raw.extend(rule_tags)
            reading_grades = self._infer_reading_grades(book.description, rule_tags)

        if include_ib and self._agent is not None:
            raw.extend(self._match_rules(book, IB_MAPPING_RULES, gate_ib=True))

        merged: dict[str, TagSuggestion] = {}
        for s in raw:
            prev = merged.get(s.tag)
            if prev is None:
                merged[s.tag] = s
            else:
                merged[s.tag] = TagSuggestion(
                    tag=s.tag,
                    score=round(min(1.0, max(prev.score, s.score)), 4),
                    matched_keywords=tuple(
                        dict.fromkeys((*prev.matched_keywords, *s.matched_keywords))
                    ),
                    dimension=prev.dimension,
                    subdimension=prev.subdimension,
                    is_controlled=prev.is_controlled,
                    needs_review=prev.needs_review or s.needs_review,
                )

        existing_keys = {
            t.lower() for t in book.all_tags(include_metadata_badges=True)
        }
        candidates = [
            s
            for s in merged.values()
            if s.score >= min_score
            and not (exclude_existing and s.tag.lower() in existing_keys)
        ]
        core = [s for s in candidates if s.dimension != "ib"]
        selected = self._select_suggestions(core, max_tags)
        if include_ib:
            ib_items = sorted(
                (s for s in candidates if s.dimension == "ib"),
                key=lambda s: (-s.score, s.subdimension, s.tag),
            )[:3]
            selected.extend(ib_items)
        return selected, reading_grades

    def suggest_tags(
        self,
        book: Book,
        corpus: list[Book] | None = None,
        max_tags: int = MAX_BOOK_TAGS,
        min_score: float = 0.25,
        exclude_existing: bool = False,
        *,
        classification_hint: str | None = None,
        include_ib: bool = False,
    ) -> list[TagSuggestion]:
        """为书籍自动推断候选标签：配置 LLM 时使用结构化输出，否则使用正交规则与近邻迁移。"""
        return self._suggest_with_grades(
            book=book,
            corpus=corpus,
            max_tags=max_tags,
            min_score=min_score,
            exclude_existing=exclude_existing,
            classification_hint=classification_hint,
            include_ib=include_ib,
        )[0]

    def apply_suggestions(
        self,
        book: Book,
        suggestions: Iterable[TagSuggestion],
        *,
        overwrite: bool = False,
    ) -> list[TagSuggestion]:
        """将候选标签写回 ``book`` 的结构化槽位与通用标签列表。"""
        suggestion_list = list(suggestions)
        if book.format_info.page_count and not book.format_info.length_bucket:
            book.format_info.length_bucket = derive_length_bucket(
                book.format_info.page_count
            )

        if overwrite:
            book.tags = []
            for dim, sub in _LIST_SLOTS:
                getattr(getattr(book, dim), sub).clear()

        summary_tags: list[str] = []
        for s in suggestion_list:
            if s.subdimension == "content_advisory":
                cur_sev = CONTENT_ADVISORY_SEVERITY.get(
                    book.readability.content_advisory, 0
                )
                new_sev = CONTENT_ADVISORY_SEVERITY.get(s.tag, 0)
                if overwrite or new_sev > cur_sev:
                    book.readability.content_advisory = s.tag
            else:
                self.route_tag_to_dimension(book, s.tag)
                if s.dimension == "subjects":
                    summary_tags.append(s.tag)

        if summary_tags:
            book.tags = self.fold_tags([*book.tags, *summary_tags])
        return suggestion_list

    def auto_tag_book(
        self,
        book: Book,
        corpus: list[Book] | None = None,
        max_tags: int = MAX_BOOK_TAGS,
        min_score: float = 0.25,
        overwrite: bool = False,
        *,
        classification_hint: str | None = None,
        include_ib: bool = False,
        bilingual_descriptions: bool = False,
    ) -> list[TagSuggestion]:
        """自动打标并写回年级；可选生成双语简介，保存在 last_descriptions，不改写原文。"""
        suggestions, reading_grades = self._suggest_with_grades(
            book=book,
            corpus=corpus,
            max_tags=max_tags,
            min_score=min_score,
            exclude_existing=not overwrite,
            classification_hint=classification_hint,
            include_ib=include_ib,
            bilingual_descriptions=bilingual_descriptions,
        )
        if reading_grades or overwrite:
            book.readability.reading_grades = reading_grades
        return self.apply_suggestions(book, suggestions, overwrite=overwrite)

    @staticmethod
    def _lexile_suggestions(book: Book) -> list[TagSuggestion]:
        lex = parse_lexile(book.readability.lexile)
        if not lex or not lex.prefix:
            return []
        ev = (f"蓝思前缀:{lex.raw}",)
        mapping: dict[str, tuple[tuple[str, str, str, float], ...]] = {
            "HL": (
                ("operations", "scenarios", "Hi-Lo(高兴趣低难度)", 1.0),
                ("operations", "scenarios", "EAL分级阅读", 0.90),
            ),
            "AD": (("operations", "scenarios", "大声朗读(Read-Aloud)", 1.0),),
            "GN": (("format_info", "book_format", "图像小说/漫画", 1.0),),
        }
        return [
            TagSuggestion(
                tag=tag,
                score=score,
                matched_keywords=ev,
                dimension=dim,
                subdimension=sub,
            )
            for dim, sub, tag, score in mapping.get(lex.prefix, ())
        ]

    def _llm_suggestions(
        self,
        book: Book,
        min_score: float,
        *,
        classification_hint: str | None = None,
        bilingual_descriptions: bool = False,
    ) -> tuple[list[TagSuggestion], list[str]]:
        assert self._agent is not None
        if not book.description.strip():
            self.last_usage = TokenUsage()
            return [], []

        prompt = _build_book_prompt(book, classification_hint=classification_hint)
        if bilingual_descriptions:
            prompt = (
                "请仅依据原始简介，用自然的简体中文（description_zh）和英文（description_en）"
                "各写一段内容一致的书籍简介（各 2~4 句）。不添加原文没有的情节、评价或事实，"
                "不加标题。信息不足时两项都留空。标签依据仍须引用原文。\n" + prompt
            )
        run_result = self._agent.run_sync(
            prompt, output_type=BilingualBookTagOutput if bilingual_descriptions else None
        )
        self.last_usage = extract_token_usage(run_result, model_name=self.model_name)
        output = run_result.output
        if output.insufficient_context:
            return [], []
        if isinstance(output, BilingualBookTagOutput):
            self.last_descriptions = (output.description_zh.strip(), output.description_en.strip())

        suggestions: list[TagSuggestion] = []
        if output.content_advisory != "全龄安全":
            ev = output.advisory_evidence.strip()
            suggestions.append(
                TagSuggestion(
                    tag=output.content_advisory,
                    score=1.0,
                    matched_keywords=(ev,) if ev else (),
                    dimension="readability",
                    subdimension="content_advisory",
                    is_controlled=True,
                    needs_review=True,
                )
            )

        for item in output.controlled_tags:
            ev = item.evidence.strip()
            if not ev or item.confidence < min_score:
                continue
            dim, sub, _ = _TAG_ROUTING[item.tag]
            suggestions.append(
                TagSuggestion(
                    tag=item.tag,
                    score=round(item.confidence, 4),
                    matched_keywords=(ev,),
                    dimension=dim,
                    subdimension=sub,
                    is_controlled=True,
                    needs_review=False,
                )
            )

        for item in output.micro_topics:
            ev = item.evidence.strip()
            zh = self.normalize_tag(item.zh)
            en = item.en.strip()
            if not zh or not ev or item.confidence < min_score:
                continue
            topic = zh if zh in TAG_EN or not en or en.lower() == zh.lower() else f"{zh}({en})"
            suggestions.append(
                TagSuggestion(
                    tag=topic,
                    score=round(item.confidence, 4),
                    matched_keywords=(ev,),
                    dimension="subjects",
                    subdimension="micro_topics",
                    is_controlled=False,
                    needs_review=False,
                )
            )

        reading_grades = [g for g in READING_GRADES if g in output.reading_grades]
        return suggestions, reading_grades

    @staticmethod
    def _infer_reading_grades(
        description: str, suggestions: list[TagSuggestion]
    ) -> list[str]:
        desc = description.strip()
        if not desc:
            return []

        grades: set[str] = set()
        for m in _GRADE_RANGE_RE.finditer(desc):
            lo, hi = (int(m.group(1)), int(m.group(2))) if m.group(1) else (int(m.group(3)), int(m.group(4)))
            grades.update(f"G{n}" for n in range(max(6, lo), min(12, hi) + 1))
        for m in _SINGLE_GRADE_RE.finditer(desc):
            n = int(m.group(1) or m.group(2))
            if 6 <= n <= 12:
                grades.add(f"G{n}")
        for token, grade in _ZH_GRADE_MAP.items():
            if token in desc:
                grades.add(grade)

        advisory_high = any(
            s.subdimension == "content_advisory" and s.tag == "高年级慎读"
            for s in suggestions
        )
        if not grades:
            if advisory_high or any(s.tag in _SENIOR_GENRES for s in suggestions):
                grades.update(("G9", "G10", "G11", "G12"))
            else:
                grades.update(("G6", "G7", "G8"))

        if advisory_high:
            grades -= {"G6", "G7", "G8"}
            if not grades:
                grades.update(("G9", "G10", "G11", "G12"))

        return [g for g in READING_GRADES if g in grades]

    def _match_rules(
        self,
        book: Book,
        rules: dict[RuleKey, tuple[str, ...]],
        *,
        gate_ib: bool = False,
    ) -> list[TagSuggestion]:
        title_lower = book.title.lower()
        desc_lower = book.description.lower()
        results: list[TagSuggestion] = []
        for (dim, sub, tag, is_ctrl, review), keywords in rules.items():
            if gate_ib and dim == "ib" and not _ib_slot_allowed(book, sub):
                continue
            pts = 0.0
            hits: list[str] = []
            for kw in keywords:
                kw_l = kw.lower()
                in_title = self._keyword_matches(kw_l, title_lower)
                in_desc = self._keyword_matches(kw_l, desc_lower)
                if in_title or in_desc:
                    hits.append(kw)
                    pts += (1.0 if in_title else 0.0) + (0.55 if in_desc else 0.0)
            if pts > 0.0:
                results.append(
                    TagSuggestion(
                        tag=tag,
                        score=round(min(1.0, pts / 1.4), 4),
                        matched_keywords=tuple(dict.fromkeys(hits)),
                        dimension=dim,
                        subdimension=sub,
                        is_controlled=is_ctrl,
                        needs_review=review,
                    )
                )
        return results

    def _rule_and_knn_suggestions(
        self,
        book: Book,
        corpus: list[Book] | None,
        *,
        include_ib: bool = False,
    ) -> list[TagSuggestion]:
        results = self._match_rules(book, self.structured_rules)
        if include_ib:
            results.extend(self._match_rules(book, IB_MAPPING_RULES, gate_ib=True))

        if corpus:
            labeled = [
                b for b in corpus if b.id != book.id and (b.tags or b.subjects.genres)
            ]
            if labeled:
                for (dim, sub, tag, is_ctrl), knn_score in self._knn_tag_scores(
                    book, labeled
                ).items():
                    results.append(
                        TagSuggestion(
                            tag=tag,
                            score=round(min(1.0, knn_score * 0.60), 4),
                            matched_keywords=("相似馆藏迁移",),
                            dimension=dim,
                            subdimension=sub,
                            is_controlled=is_ctrl,
                            needs_review=False,
                        )
                    )
        return results

    def _select_suggestions(
        self,
        suggestions: list[TagSuggestion],
        max_tags: int,
    ) -> list[TagSuggestion]:
        """按安全优先、主题简洁、相似/同字段冲突去重的原则筛选，主题标签上限 5 个。"""
        suggestions.sort(
            key=lambda s: (
                0 if s.subdimension == "content_advisory" else 1,
                0 if s.dimension == "subjects" else 1,
                -s.score,
                s.tag,
            )
        )
        subject_limit = min(max(max_tags, 1), MAX_BOOK_TAGS)
        subject_kept = set(
            self.fold_tags(
                (s.tag for s in suggestions if s.dimension == "subjects"),
                max_tags=subject_limit,
            )
        )
        selected: list[TagSuggestion] = []
        for s in suggestions:
            if s.dimension == "subjects" and s.tag not in subject_kept:
                continue
            selected.append(s)
            if len(selected) >= max_tags:
                break
        selected.sort(key=lambda s: (-s.score, s.dimension, s.tag))
        return selected

    @staticmethod
    def tag_statistics(books: Iterable[Book]) -> list[tuple[str, int]]:
        """统计全库综合标签频次，按频次降序排列。"""
        counter: Counter[str] = Counter()
        for book in books:
            for tag in book.all_tags(include_metadata_badges=False):
                counter[tag] += 1
        return sorted(counter.items(), key=lambda item: (-item[1], item[0]))

    @staticmethod
    def dimension_statistics(
        books: Iterable[Book],
    ) -> dict[str, list[tuple[str, int]]]:
        """按结构化维度分别统计标签覆盖情况。"""
        dim_counters: dict[str, Counter[str]] = {
            "subjects": Counter(),
            "readability": Counter(),
            "format_info": Counter(),
            "experience": Counter(),
            "operations": Counter(),
            "ib": Counter(),
        }
        for book in books:
            for dim, tags in book.tags_by_dimension().items():
                for tag in set(tags):
                    dim_counters[dim][tag] += 1
        return {
            dim: sorted(cnt.items(), key=lambda x: (-x[1], x[0]))
            for dim, cnt in dim_counters.items()
        }

    def _knn_tag_scores(
        self,
        target: Book,
        labeled_books: list[Book],
        top_k: int = 4,
    ) -> dict[tuple[str, str, str, bool], float]:
        """通过文本 TF-IDF 余弦相似度，从最相近的已标注书籍迁移主题标签权重。"""
        docs = [self._text_term_weights(b) for b in labeled_books]
        target_doc = self._text_term_weights(target)
        vectorizer = TfidfVectorizer().fit([*docs, target_doc])
        target_vec = vectorizer.transform_one(target_doc)

        neighbors: list[tuple[float, Book]] = []
        for book, doc in zip(labeled_books, docs, strict=True):
            sim = cosine_similarity(target_vec, vectorizer.transform_one(doc))
            if sim > 0.08:
                neighbors.append((sim, book))

        neighbors.sort(key=lambda pair: -pair[0])
        top_neighbors = neighbors[:top_k]
        if not top_neighbors:
            return {}

        total_sim = sum(sim for sim, _ in top_neighbors)
        tag_weights: dict[tuple[str, str, str, bool], float] = {}

        for sim, neighbor in top_neighbors:
            share = sim / total_sim
            entries: list[tuple[str, str, str, bool]] = [
                *(("subjects", "genres", g, True) for g in neighbor.subjects.genres),
                *(
                    ("subjects", "micro_topics", m, False)
                    for m in neighbor.subjects.micro_topics
                    if validate_open_topic(strip_bilingual_suffix(m)) is None
                ),
            ]
            for key in set(entries):
                tag_weights[key] = tag_weights.get(key, 0.0) + share

        return tag_weights

    @staticmethod
    def _keyword_matches(kw_lower: str, text_lower: str) -> bool:
        if not text_lower:
            return False
        if kw_lower.isascii():
            return re.search(rf"(?<![a-z0-9]){re.escape(kw_lower)}(?![a-z0-9])", text_lower) is not None
        return kw_lower in text_lower

    @staticmethod
    def _text_term_weights(book: Book) -> dict[str, float]:
        weights: Counter[str] = Counter()
        for tok in tokenize_text(book.title):
            weights[tok] += 2.0
        for tok in tokenize_text(book.author):
            weights[f"author:{tok}"] += 1.5
        for tok in tokenize_text(book.description):
            weights[tok] += 1.0
        return dict(weights)
