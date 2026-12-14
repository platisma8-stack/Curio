"""Curio 图书标签体系：简洁正交中英双语主题词表、同义/相似归并、分级工具与可选 IB 课程映射。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from curio.models import Book

MAX_BOOK_TAGS = 5

# ============================================================================
# 核心受控主题/体裁词表（简洁原子词，不含“与”拼接词：规范标签 -> 英文译名）
# ============================================================================

_FICTION_GENRE_EN: dict[str, str] = {
    "经典文学": "Classic Literature",
    "奇幻": "Fantasy",
    "科幻": "Sci-Fi",
    "反乌托邦": "Dystopian",
    "推理": "Mystery",
    "悬疑": "Suspense",
    "历史小说": "Historical Fiction",
    "校园": "School Life",
    "成长": "Coming-of-Age",
    "动物故事": "Animal Fiction",
    "神话": "Mythology",
    "民间传说": "Folklore",
    "幽默": "Humor",
}

_NONFICTION_GENRE_EN: dict[str, str] = {
    "哲学": "Philosophy",
    "伦理": "Ethics",
    "心理学": "Psychology",
    "政治": "Politics",
    "社会": "Society",
    "经济": "Economics",
    "商业": "Business",
    "历史": "History",
    "传记": "Biography",
    "地理": "Geography",
    "地域文化": "Regional Culture",
    "数学": "Mathematics",
    "物理": "Physics",
    "化学": "Chemistry",
    "天文": "Astronomy",
    "生物": "Biology",
    "生态": "Ecology",
    "计算机": "Computer Science",
    "工程": "Engineering",
    "艺术": "Art",
    "设计": "Design",
    "运动": "Sports",
    "健康": "Health",
    "科普": "Popular Science",
}

# 语义相似互斥组：同一本书命中同组多个标签时，仅保留其中最先/最凝练的 1 个
SIMILAR_TAG_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"经济", "商业", "管理", "金融", "经管"}),
    frozenset({"天文", "宇宙", "航天"}),
    frozenset({"推理", "悬疑", "悬疑烧脑"}),
    frozenset({"幽默", "搞笑", "轻松爆笑"}),
    frozenset({"艺术", "美学", "视觉艺术"}),
    frozenset({"哲学", "思辨", "深沉思辨"}),
    frozenset({"奇幻", "魔法"}),
    frozenset({"科幻", "太空歌剧"}),
    frozenset({"漫画", "图像小说", "图像小说/漫画"}),
)

# 完整词表（单一真相来源）：核心主题词表 + 适读/形态/体验/运营属性 + 可选 IB 课程映射
# 英文译名为空串表示该标签自身已是通用代码（KG/G1-G2/CEFR）或已含双语括号。
_CONTROLLED_VOCAB_EN: dict[str, dict[str, str]] = {
    # 适读与安全分级
    "interest_levels": {
        lvl: "" for lvl in ("KG", "G1-G2", "G3-G5", "G6-G8", "G9-G10", "G11-G12")
    },
    "reading_grades": {
        grade: "" for grade in ("G6", "G7", "G8", "G9", "G10", "G11", "G12")
    },
    "cefr": {lvl: "" for lvl in ("Pre-A1", "A1", "A2", "B1", "B2", "C1", "C2")},
    "zh_level": {
        "注音读物": "Pinyin Reader",
        "桥梁书": "Early Chapter Book",
        "青少版": "Young Reader Edition",
        "通用普及": "General Readership",
        "成人原著": "Adult Original",
    },
    "content_advisory": {
        "全龄安全": "All Ages",
        "轻度冲突": "Mild Conflict",
        "高年级慎读": "Mature",
    },
    # 可选 IB 课程映射（独立维度，不混入通用关键词标签）
    "pyp_themes": {
        "我们是谁": "Who We Are",
        "我们身处什么时空": "Where We Are in Place and Time",
        "我们如何表达自己": "How We Express Ourselves",
        "世界如何运作": "How the World Works",
        "我们如何组织自己": "How We Organize Ourselves",
        "共享地球": "Sharing the Planet",
    },
    "pyp_concepts": {
        "形式": "Form",
        "功能": "Function",
        "原因": "Causation",
        "变化": "Change",
        "联系": "Connection",
        "观点": "Perspective",
        "责任": "Responsibility",
    },
    "myp_global_contexts": {
        "身份认同与关系": "Identities and Relationships",
        "时空定位": "Orientation in Space and Time",
        "个人与文化表达": "Personal and Cultural Expression",
        "科学与技术创新": "Scientific and Technical Innovation",
        "全球化与可持续发展": "Globalization and Sustainability",
        "公平与发展": "Fairness and Development",
    },
    "myp_projects": {
        "IDU跨学科单元": "Interdisciplinary Unit",
        "个人设计(Personal Project)": "",
        "社区设计(Community Project)": "",
    },
    "dp_subjects": {
        "语言文学": "Language & Literature",
        "语言习得": "Language Acquisition",
        "历史": "History",
        "经济": "Economics",
        "心理学": "Psychology",
        "哲学": "Philosophy",
        "生物": "Biology",
        "物理": "Physics",
        "化学": "Chemistry",
        "计算机": "Computer Science",
        "环境系统": "Environmental Systems",
        "数学": "Mathematics",
        "艺术": "Art",
        "戏剧": "Drama",
    },
    "tok_connections": {
        "TOK:自然科学": "Natural Sciences",
        "TOK:人文科学": "Human Sciences",
        "TOK:历史": "History",
        "TOK:艺术": "The Arts",
        "TOK:数学": "Mathematics",
        "TOK:知识与技术": "Knowledge & Technology",
        "TOK:知识与语言": "Knowledge & Language",
        "TOK:知识与政治": "Knowledge & Politics",
        "TOK:知识与伦理": "Knowledge & Ethics",
        "TOK:知识与原住民社会": "Knowledge & Indigenous Societies",
    },
    "ee_depth": {
        "学科科普入门": "Introductory",
        "学术综述": "Literature Review",
        "一手史料/研究数据": "Primary Sources & Data",
        "研究方法论": "Research Methodology",
    },
    "dp_lang_a": {
        "PRL规定作家": "PRL Author",
        "翻译作品": "Works in Translation",
        "长篇小说": "Novel",
        "戏剧": "Drama",
        "诗歌": "Poetry",
        "散文": "Prose",
    },
    "learner_profile": {
        "探究者": "Inquirers",
        "知识渊博": "Knowledgeable",
        "勤于思考": "Thinkers",
        "善于交流": "Communicators",
        "坚持原则": "Principled",
        "胸襟开阔": "Open-Minded",
        "懂得关爱": "Caring",
        "敢于尝试": "Risk-Takers",
        "全面发展": "Balanced",
        "及时反思": "Reflective",
    },
    "atl_skills": {
        "研究技能": "Research Skills",
        "思考技能": "Thinking Skills",
        "沟通技能": "Communication Skills",
        "社交协作": "Social Skills",
        "自我管理": "Self-Management",
    },
    "cultural_perspectives": {
        "中华传统文化": "Traditional Chinese Culture",
        "中国现当代视角": "Modern Chinese Perspective",
        "欧美文化视角": "Western Perspective",
        "拉美文化视角": "Latin American Perspective",
        "非洲文化视角": "African Perspective",
        "亚太与东亚视角": "Asia-Pacific & East Asian Perspective",
        "中东与南亚视角": "Middle Eastern & South Asian Perspective",
        "原住民文化": "Indigenous Culture",
        "全球多元视野": "Global Perspective",
    },
    # 文献形态与阅读负荷
    "language": {
        "中文简体": "Simplified Chinese",
        "中文繁体": "Traditional Chinese",
        "英文原版": "English",
        "中英双语": "Bilingual ZH-EN",
        "多语种/小语种": "Multilingual",
    },
    "edition_type": {
        "原著": "Original",
        "译本": "Translated",
        "双语对照": "Bilingual Edition",
        "青少改编版": "Young Reader Adaptation",
    },
    "book_format": {
        "无字绘本": "Wordless Picture Book",
        "图画书": "Picture Book",
        "自然拼读解码书": "Decodable Reader",
        "桥梁书": "Early Chapter Book",
        "图像小说/漫画": "Graphic Novel / Comics",
        "纯文字小说": "Text Novel",
        "科普百科图鉴": "Illustrated Encyclopedia",
        "学术与社科专著": "Academic Monograph",
        "诗歌/戏剧集": "Poetry & Drama",
        "立体/互动书": "Interactive Book",
        "期刊": "Periodical",
    },
    "length_bucket": {
        "短篇(<50页)": "Short",
        "中篇(50-200页)": "Medium",
        "长篇(200-400页)": "Long",
        "大部头(400页+)": "Epic",
    },
    "illustration_ratio": {
        "全图/重图": "Heavily Illustrated",
        "半图半文": "Illustrated",
        "纯文字": "Text-Only",
    },
    # 核心主题与体裁
    "fiction_type": {
        "虚构": "Fiction",
        "非虚构": "Non-Fiction",
    },
    "genres": {**_FICTION_GENRE_EN, **_NONFICTION_GENRE_EN},
    # 阅读体验
    "moods": {
        "轻松爆笑": "Funny & Lighthearted",
        "温暖治愈": "Heartwarming",
        "紧张刺激": "Thrilling",
        "热血燃向": "Inspiring",
        "脑洞奇特": "Imaginative",
        "深沉思辨": "Thought-Provoking",
        "感人催泪": "Emotional",
        "悬疑烧脑": "Mind-Bending",
    },
    "pacing_styles": {
        "快节奏强情节": "Plot-Driven",
        "细腻慢热重人物": "Character-Driven",
        "日记/书信体": "Diary / Epistolary",
        "多视角叙事": "Multi-Perspective",
        "非线性叙事": "Non-Linear",
        "视觉图像叙事": "Visual Storytelling",
        "逻辑推演与论证": "Analytical",
    },
    "protagonist_types": {
        "同龄儿童/青少年主角": "Young Protagonist",
        "动物拟人主角": "Animal Protagonist",
        "逆境成长型主角": "Resilient Protagonist",
        "团队群像": "Ensemble Cast",
        "女性榜样主角": "Female Role Model",
        "探索者/科学家视角": "Explorer / Scientist",
    },
    # 校本场景与荣誉奖项
    "scenarios": {
        "大声朗读(Read-Aloud)": "",
        "SEL社交情感支持": "SEL Support",
        "Hi-Lo(高兴趣低难度)": "",
        "UOI探究核心书目": "UOI Core Reading",
        "班主任晨会共读": "Morning Read-Aloud",
        "EAL分级阅读": "EAL Graded Reading",
    },
    "awards": {
        "纽伯瑞奖(Newbery)": "",
        "凯迪克奖(Caldecott)": "",
        "卡内基奖(Carnegie)": "",
        "雨果奖(Hugo)": "",
        "文津图书奖": "Wenjin Book Award",
        "丰子恺图画书奖": "Feng Zikai Picture Book Award",
        "Battle of the Books": "",
        "IB经典书单": "IB Classic List",
    },
}

# 常用可复用开放主题词的英文译名
_COMMON_OPEN_TAG_EN: dict[str, str] = {
    "人工智能": "Artificial Intelligence",
    "电车难题": "Trolley Problem",
    "道德哲学": "Moral Philosophy",
    "漫画": "Comics",
    "软件工程": "Software Engineering",
    "分布式系统": "Distributed Systems",
    "系统架构": "System Architecture",
    "数据库": "Database",
    "海洋生态": "Marine Ecology",
    "环境保护": "Environmental Protection",
    "女性科学家": "Women in Science",
    "太空探索": "Space Exploration",
    "沧海遗珠": "Hidden Gem",
}

CONTROLLED_VOCABULARIES: dict[str, tuple[str, ...]] = {
    key: tuple(vocab) for key, vocab in _CONTROLLED_VOCAB_EN.items()
}

INTEREST_LEVELS: tuple[str, ...] = CONTROLLED_VOCABULARIES["interest_levels"]
READING_GRADES: tuple[str, ...] = CONTROLLED_VOCABULARIES["reading_grades"]
INTEREST_BAND_INDEX: dict[str, int] = {
    level: idx for idx, level in enumerate(INTEREST_LEVELS)
}
CONTENT_ADVISORY_LEVELS: tuple[str, ...] = CONTROLLED_VOCABULARIES["content_advisory"]
CONTENT_ADVISORY_SEVERITY: dict[str, int] = {
    level: idx for idx, level in enumerate(CONTENT_ADVISORY_LEVELS)
}
FICTION_GENRES: tuple[str, ...] = tuple(_FICTION_GENRE_EN)
NONFICTION_GENRES: tuple[str, ...] = tuple(_NONFICTION_GENRE_EN)
ALL_GENRES: tuple[str, ...] = CONTROLLED_VOCABULARIES["genres"]

# 空泛抽象词（不可作为关键词标签输出）
VAGUE_BANNED_TAGS: frozenset[str] = frozenset(CONTROLLED_VOCABULARIES["pyp_concepts"])

TAG_EN: dict[str, str] = {
    **{
        zh: en
        for vocab in _CONTROLLED_VOCAB_EN.values()
        for zh, en in vocab.items()
        if en
    },
    **_COMMON_OPEN_TAG_EN,
}

_BILINGUAL_SUFFIX_RE = re.compile(r"\s*\([A-Za-z0-9 &/'\-.,]+\)$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_SHARED_TAGS = frozenset((*INTEREST_LEVELS, *READING_GRADES, *CONTROLLED_VOCABULARIES["cefr"], "Python"))


def format_bilingual_tag(tag: str) -> str:
    """将单个标签格式化为中英双语展示形式（如 '哲学(Philosophy)'）。"""
    en = TAG_EN.get(tag)
    return f"{tag}({en})" if en else tag


def split_tag_languages(tag: str) -> tuple[str, str]:
    """按单个标签拆分中英文；通用代码共用，未翻译的词只放入对应语种。"""
    tag = tag.strip()
    if tag in TAG_EN:
        return tag, TAG_EN[tag]
    if tag in _SHARED_TAGS:
        return tag, tag
    # 开放主题、徽章及词表中自带翻译的标签，也包括 Hi-Lo(高兴趣低难度)。
    match = re.fullmatch(r"(.+?)\s*[(（](.+)[)）]", tag)
    if match:
        left, right = (part.strip() for part in match.groups())
        left_zh, right_zh = bool(_CJK_RE.search(left)), bool(_CJK_RE.search(right))
        if left_zh != right_zh:
            return (left, right) if left_zh else (right, left)
    return (tag, "") if _CJK_RE.search(tag) else ("", tag)


def strip_bilingual_suffix(tag: str) -> str:
    """提取标签的基础名称，去掉展示用英文括号后缀。"""
    cleaned = tag.strip()
    if cleaned in TAG_EN or cleaned in ALL_GENRES:
        return cleaned
    return _BILINGUAL_SUFFIX_RE.sub("", cleaned).strip()


GRADE_TO_INTEREST_LEVEL: dict[str, str] = {
    "k": "KG",
    "kg": "KG",
    "幼儿": "KG",
    "幼儿园": "KG",
    "幼儿/kg": "KG",
    "ey": "KG",
    "g1": "G1-G2",
    "g2": "G1-G2",
    "g1-g2": "G1-G2",
    "1年级": "G1-G2",
    "2年级": "G1-G2",
    "g3": "G3-G5",
    "g4": "G3-G5",
    "g5": "G3-G5",
    "g3-g5": "G3-G5",
    "pyp": "G3-G5",
    "g6": "G6-G8",
    "g7": "G6-G8",
    "g8": "G6-G8",
    "g6-g8": "G6-G8",
    "myp": "G6-G8",
    "g9": "G9-G10",
    "g10": "G9-G10",
    "g9-g10": "G9-G10",
    "g11": "G11-G12",
    "g12": "G11-G12",
    "g11-g12": "G11-G12",
    "dp": "G11-G12",
    "dp1": "G11-G12",
    "dp2": "G11-G12",
    "cp": "G11-G12",
}

DIMENSION_LABELS: dict[str, str] = {
    "subjects": "核心主题与体裁",
    "readability": "适读与安全分级",
    "format_info": "文献形态与阅读负荷",
    "experience": "阅读体验",
    "operations": "校本场景与运营",
    "ib": "IB 课程映射（可选）",
}

# 缩写、俗称与旧词 -> 简洁规范词映射（其余英文译名与双语形式由 _CONTROLLED_VOCAB_EN 自动生成）
_EXTRA_SYNONYMS: dict[str, str] = {
    "zh": "中文简体",
    "zh-cn": "中文简体",
    "chinese": "中文简体",
    "zh-tw": "中文繁体",
    "zh-hk": "中文繁体",
    "en": "英文原版",
    "bilingual": "中英双语",
    "双语": "中英双语",
    "幼儿/kg": "KG",
    "幼儿园": "KG",
    "safe": "全龄安全",
    "all-ages": "全龄安全",
    "mild": "轻度冲突",
    "high-sensitivity": "高年级慎读",
    "how we organise ourselves": "我们如何组织自己",
    "idu": "IDU跨学科单元",
    "personal project": "个人设计(Personal Project)",
    "community project": "社区设计(Community Project)",
    "tok": "TOK:人文科学",
    "prl": "PRL规定作家",
    "翻译文学": "翻译作品",
    "inquirer": "探究者",
    "courageous": "敢于尝试",
    "绘本": "图画书",
    "decodable": "自然拼读解码书",
    "early chapter": "桥梁书",
    "graphic novel": "图像小说/漫画",
    "comic": "图像小说/漫画",
    "manga": "图像小说/漫画",
    "图像小说": "图像小说/漫画",
    "nonfiction": "非虚构",
    # 虚构体裁归并
    "文学经典": "经典文学",
    "现实与经典文学": "经典文学",
    "literary & classic fiction": "经典文学",
    "literature": "经典文学",
    "文学": "经典文学",
    "奇幻小说": "奇幻",
    "奇幻魔法": "奇幻",
    "魔法": "奇幻",
    "scifi": "科幻",
    "science fiction": "科幻",
    "科幻小说": "科幻",
    "硬科幻": "科幻",
    "硬核科幻": "科幻",
    "太空歌剧": "科幻",
    "space opera": "科幻",
    "dystopia": "反乌托邦",
    "推理悬疑": "推理",
    "detective": "推理",
    "侦探": "推理",
    "推理小说": "推理",
    "动物小说": "动物故事",
    "幽默故事": "幽默",
    "幽默搞笑": "幽默",
    "搞笑": "幽默",
    # 非虚构学科归并
    "哲学思辨": "哲学",
    "哲学伦理": "哲学",
    "伦理学": "伦理",
    "心理": "心理学",
    "心理与社交": "心理学",
    "psychology & social": "心理学",
    "政治学": "政治",
    "社会学": "社会",
    "经济学": "经济",
    "经管": "经济",
    "管理": "商业",
    "management": "商业",
    "finance": "商业",
    "商业与管理": "商业",
    "经济与商业": "经济",
    "历史人文": "历史",
    "history & humanities": "历史",
    "人物传记": "传记",
    "天文学": "天文",
    "宇宙": "天文",
    "天文地理": "地理",
    "生物学": "生物",
    "生命科学": "生物",
    "life sciences": "生物",
    "science": "科普",
    "科普百科": "科普",
    "计算机科学": "计算机",
    "编程": "计算机",
    "程序设计": "计算机",
    "coding": "计算机",
    "programming": "计算机",
    "工程技术": "工程",
    "工程与编程": "工程",
    "艺术审美": "艺术",
    "视觉艺术": "艺术",
    "美术": "艺术",
    "art & aesthetics": "艺术",
    "visual arts": "艺术",
    "运动健康": "运动",
    # 常用开放主题归并
    "python": "Python",
    "py": "Python",
    "ai": "人工智能",
    "ml": "人工智能",
    "machine learning": "人工智能",
    "deep learning": "人工智能",
    "机器学习": "人工智能",
    "深度学习": "人工智能",
    "软件开发": "软件工程",
    "架构": "系统架构",
    "classic": "IB经典书单",
    "经典": "IB经典书单",
    "self-help": "自我管理",
    "自我成长": "自我管理",
    "个人成长": "自我管理",
    "治愈": "温暖治愈",
    "read-aloud": "大声朗读(Read-Aloud)",
    "read aloud": "大声朗读(Read-Aloud)",
    "大声朗读": "大声朗读(Read-Aloud)",
    "sel": "SEL社交情感支持",
    "社交情感": "SEL社交情感支持",
    "hi-lo": "Hi-Lo(高兴趣低难度)",
    "hilo": "Hi-Lo(高兴趣低难度)",
    "eal": "EAL分级阅读",
    "newbery": "纽伯瑞奖(Newbery)",
    "纽伯瑞": "纽伯瑞奖(Newbery)",
    "caldecott": "凯迪克奖(Caldecott)",
    "凯迪克": "凯迪克奖(Caldecott)",
    "carnegie": "卡内基奖(Carnegie)",
    "hugo": "雨果奖(Hugo)",
    "雨果奖": "雨果奖(Hugo)",
}

# 中英文双语同义词 -> 规范标签名（自动涵盖英文译名与完整双语展示名，支持回环归一化）
TAG_SYNONYMS: dict[str, str] = {
    **{
        (f"tok:{en.lower()}" if vocab_key == "tok_connections" else en.lower()): zh
        for vocab_key, vocab in _CONTROLLED_VOCAB_EN.items()
        for zh, en in vocab.items()
        if en
    },
    **{en.lower(): zh for zh, en in _COMMON_OPEN_TAG_EN.items()},
    **{format_bilingual_tag(zh).lower(): zh for zh in TAG_EN},
    **{lvl.lower(): lvl for lvl in INTEREST_LEVELS},
    **_EXTRA_SYNONYMS,
}

_LEXILE_RE = re.compile(r"^\s*(AD|HL|GN|BR|NP)?\s*(\d+)?\s*(L)?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class LexileInfo:
    """解析后的英文蓝思（Lexile）分级信息，保留前缀与数值难度。"""

    raw: str
    prefix: str
    measure: int


def parse_lexile(raw: str | None) -> LexileInfo | None:
    """解析蓝思值字符串（如 'HL680L', 'AD460L', 'GN320L', 'BR100L', '880L'）。"""
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip().upper()
    match = _LEXILE_RE.match(cleaned)
    if not match:
        return None
    prefix = (match.group(1) or "").upper()
    digits = match.group(2)
    if not digits and prefix != "BR":
        return None
    num = int(digits) if digits else 0
    measure = -num if prefix == "BR" and num > 0 else num
    canonical_num = f"{num}L" if digits else ""
    canonical = f"{prefix}{canonical_num}" or "BR0L"
    return LexileInfo(raw=canonical, prefix=prefix, measure=measure)


def derive_length_bucket(page_count: int | None) -> str | None:
    """根据页数自动推导阅读负荷篇幅分档。"""
    if page_count is None or page_count <= 0:
        return None
    if page_count < 50:
        return "短篇(<50页)"
    if page_count <= 200:
        return "中篇(50-200页)"
    if page_count <= 400:
        return "长篇(200-400页)"
    return "大部头(400页+)"


def normalize_interest_level(raw: str) -> str | None:
    """将年级或学段输入映射为标准心智适读学段（KG ~ G11-G12）。"""
    cleaned = raw.strip()
    if cleaned in INTEREST_BAND_INDEX:
        return cleaned
    return GRADE_TO_INTEREST_LEVEL.get(cleaned.lower())


def grade_to_band_index(grade_or_band: str | None) -> int | None:
    """获取年级或适读学段对应的有序层级（0=KG ... 5=G11-G12）。"""
    if not grade_or_band:
        return None
    canonical = normalize_interest_level(grade_or_band)
    return INTEREST_BAND_INDEX[canonical] if canonical is not None else None


def max_allowed_advisory_severity(
    grade_or_band: str | None = None,
    role: str | None = None,
) -> int:
    """计算指定读者账号允许接触的最高内容敏感度等级（安全护栏一票否决）。"""
    if role == "teacher":
        return 2
    band = grade_to_band_index(grade_or_band)
    if band is not None:
        if band == 0:
            return 0
        if band <= 3:
            return 1
        return 2
    if role in ("primary_student", "middle_student"):
        return 1
    return 2


# 低年级趣味图标映射（中英双语徽章）
_JUNIOR_BADGE_MAPPING: dict[str, str] = {
    "轻松爆笑": "😂 爆笑开心(Laugh Out Loud)",
    "幽默": "😂 爆笑开心(Laugh Out Loud)",
    "奇幻": "✨ 魔法奇幻(Magic & Fantasy)",
    "科幻": "🚀 太空科创(Space & Sci-Fi)",
    "天文": "🌍 宇宙探索(Space & Astronomy)",
    "地理": "🗺️ 地理风物(Geography)",
    "推理": "🕵️ 解谜小侦探(Mystery Detective)",
    "悬疑": "🕵️ 解谜小侦探(Mystery Detective)",
    "悬疑烧脑": "🕵️ 解谜小侦探(Mystery Detective)",
    "动物故事": "🐾 动物伙伴(Animal Friends)",
    "动物拟人主角": "🐾 动物伙伴(Animal Friends)",
    "图像小说/漫画": "🎨 趣味漫画(Fun Comics)",
    "图画书": "🖼️ 精美绘本(Picture Book)",
    "无字绘本": "🖼️ 创意无字书(Wordless Book)",
    "科普百科图鉴": "💡 好奇大百科(Curious Facts)",
    "科普": "💡 好奇大百科(Curious Facts)",
    "计算机": "🤖 编程与科技(Coding & Tech)",
    "工程": "⚙️ 创客与工程(Maker & Engineering)",
    "生物": "🔬 生命奥秘(Biology)",
    "生态": "🌱 生态自然(Ecology)",
    "温暖治愈": "💖 温暖治愈(Heartwarming)",
    "热血燃向": "🔥 热血成长(Inspiring)",
    "紧张刺激": "🧭 刺激历险(Thrilling Adventure)",
    "快节奏强情节": "⚡ 一口气读完(Page-Turner)",
    "历史": "🏛️ 穿越历史(Time Travel History)",
    "历史小说": "🏛️ 穿越历史(Time Travel History)",
    "传记": "🌟 榜样故事(Inspiring Lives)",
    "共享地球": "🌱 地球小卫士(Planet Guardian)",
    "懂得关爱": "🤝 友善关爱(Caring)",
    "探究者": "🔍 小小探究家(Young Inquirer)",
    "敢于尝试": "🦁 勇敢尝试(Brave Explorer)",
}


def format_junior_badges(book: Book, max_badges: int = 5) -> list[str]:
    """生成面向低年级学生的中英双语趣味图标徽章列表。"""
    badges: list[str] = []
    candidates = [
        book.format_info.book_format,
        *book.experience.moods,
        *book.subjects.genres,
        *book.experience.protagonist_types,
        *book.experience.pacing_styles,
        *book.ib.pyp_themes,
        *book.ib.learner_profile,
    ]
    for item in candidates:
        badge = _JUNIOR_BADGE_MAPPING.get(item)
        if badge and badge not in badges:
            badges.append(badge)
        if len(badges) >= max_badges:
            break
    if book.operations.awards and len(badges) < max_badges:
        badges.append("🏆 大奖好书(Award Winner)")
    if not badges:
        badges.append("📚 奇阅精选(Curio Pick)")
    return badges


def format_academic_summary(book: Book) -> str:
    """生成面向高年级学生与教师的分级与课程映射专业摘要（标签中英双语）。"""
    parts: list[str] = []
    levels = "/".join(book.readability.interest_levels) or "全学段"
    diff_items = [
        x
        for x in (
            book.readability.lexile,
            f"CEFR:{book.readability.cefr}" if book.readability.cefr else None,
            format_bilingual_tag(book.readability.zh_level) if book.readability.zh_level else None,
        )
        if x
    ]
    diff_str = " · ".join(diff_items) if diff_items else format_bilingual_tag(book.language)
    parts.append(
        f"分级[{levels} | {diff_str} | {format_bilingual_tag(book.readability.content_advisory)}]"
    )

    ib_fields = (
        ("PYP", book.ib.pyp_themes),
        ("概念", book.ib.pyp_concepts),
        ("MYP", book.ib.myp_global_contexts),
        ("DP", book.ib.dp_subjects),
        ("", book.ib.tok_connections),
        ("EE", [book.ib.ee_depth] if book.ib.ee_depth else []),
        ("LangA", book.ib.dp_lang_a),
    )
    ib_items = [
        f"{f'{prefix}:' if prefix else ''}{'/'.join(map(format_bilingual_tag, vals))}"
        for prefix, vals in ib_fields
        if vals
    ]
    if ib_items:
        parts.append("IB[" + " | ".join(ib_items) + "]")

    if book.format_info.series_name:
        seq_flag = "强连贯" if book.format_info.series_sequential else "独立分册"
        order_str = f"#{book.format_info.series_order}" if book.format_info.series_order else ""
        parts.append(f"系列[{book.format_info.series_name}{order_str}·{seq_flag}]")

    return " ；".join(parts)


def export_taxonomy_json_schema() -> dict[str, Any]:
    """导出受控主题词表、分级属性与可选 IB 映射的 JSON Schema。"""

    def _arr(key: str) -> dict[str, Any]:
        return {
            "type": "array",
            "items": {"type": "string", "enum": list(CONTROLLED_VOCABULARIES[key])},
        }

    def _opt(key: str) -> dict[str, Any]:
        return {"type": ["string", "null"], "enum": [*CONTROLLED_VOCABULARIES[key], None]}

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "CurioBookTagSchema",
        "description": "Curio 图书馆简洁正交主题受控词表、分级属性与可选 IB 课程映射 Schema",
        "type": "object",
        "properties": {
            "subjects": {
                "type": "object",
                "description": "核心主题（受控正交学科/体裁）与可复用开放主题词（每书最多5个标签）",
                "properties": {
                    "fiction_type": _opt("fiction_type"),
                    "genres": _arr("genres"),
                    "micro_topics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选 0~2 个可跨书复用的简洁名词性主题词（不含“与”）",
                    },
                },
            },
            "readability": {
                "type": "object",
                "description": "适读与安全分级",
                "properties": {
                    "interest_levels": _arr("interest_levels"),
                    "reading_grades": _arr("reading_grades"),
                    "lexile": {
                        "type": ["string", "null"],
                        "pattern": "^(AD|HL|GN|BR|NP)?[0-9]+L$",
                    },
                    "ar_level": {"type": ["number", "null"], "minimum": 0, "maximum": 15},
                    "cefr": _opt("cefr"),
                    "zh_level": _opt("zh_level"),
                    "content_advisory": {
                        "type": "string",
                        "enum": list(CONTENT_ADVISORY_LEVELS),
                    },
                },
                "required": ["interest_levels", "content_advisory"],
            },
            "format_info": {
                "type": "object",
                "description": "文献形态与阅读负荷",
                "properties": {
                    "edition_type": {
                        "type": "string",
                        "enum": list(CONTROLLED_VOCABULARIES["edition_type"]),
                    },
                    "book_format": {
                        "type": "string",
                        "enum": list(CONTROLLED_VOCABULARIES["book_format"]),
                    },
                    "page_count": {"type": ["integer", "null"], "minimum": 1},
                    "length_bucket": _opt("length_bucket"),
                    "illustration_ratio": {
                        "type": "string",
                        "enum": list(CONTROLLED_VOCABULARIES["illustration_ratio"]),
                    },
                    "series_name": {"type": ["string", "null"]},
                    "series_order": {"type": ["integer", "null"], "minimum": 1},
                    "series_sequential": {"type": "boolean"},
                },
            },
            "experience": {
                "type": "object",
                "description": "阅读体验与情绪基调",
                "properties": {
                    "moods": _arr("moods"),
                    "pacing_styles": _arr("pacing_styles"),
                    "protagonist_types": _arr("protagonist_types"),
                },
            },
            "operations": {
                "type": "object",
                "description": "校本场景与运营属性",
                "properties": {
                    "scenarios": _arr("scenarios"),
                    "awards": _arr("awards"),
                    "campus_tags": {"type": "array", "items": {"type": "string"}},
                    "borrow_count": {"type": "integer", "minimum": 0},
                },
            },
            "ib": {
                "type": "object",
                "description": "可选 IB 课程映射（按学段互斥，不混入关键词标签）",
                "properties": {
                    "pyp_themes": _arr("pyp_themes"),
                    "pyp_concepts": _arr("pyp_concepts"),
                    "myp_global_contexts": _arr("myp_global_contexts"),
                    "myp_projects": _arr("myp_projects"),
                    "dp_subjects": _arr("dp_subjects"),
                    "tok_connections": _arr("tok_connections"),
                    "ee_depth": _opt("ee_depth"),
                    "dp_lang_a": _arr("dp_lang_a"),
                    "learner_profile": _arr("learner_profile"),
                    "atl_skills": _arr("atl_skills"),
                    "cultural_perspectives": _arr("cultural_perspectives"),
                },
            },
        },
        "required": ["subjects", "readability", "format_info"],
    }
