"""IB K-12 图书馆六维标签体系、中英双语受控词表、同义词映射、角色视图与 JSON Schema 定义。

围绕 IB（PYP / MYP / DP / CP）K-12 双语图书馆场景，将图书标签拆解为六大核心维度：
1. 读者适读与安全分级（心智适读学段、语言难度分级、内容敏感度护栏）
2. IB 课程与育人框架映射（PYP 主题与概念、MYP 全球背景、DP 学科与 TOK/EE/PRL、十大学习者目标、ATL、多元文化）
3. 文献形态与阅读负荷（语种版本、载体装帧、篇幅与图文比、丛书序列关系）
4. 内容题材与细粒度母题（虚构/非虚构、二级标准体裁 + 开放细粒度探究微主题）
5. 阅读体验与情绪基调（情绪氛围、叙事节奏与风格、主角特征）
6. 校本场景与动态运营标签（功能场景、奖项荣誉背书、校本动态书单与沧海遗珠）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from curio.models import Book

# ============================================================================
# 六维受控词表（单一真相来源）：vocab_key -> {规范标签: 英文译名}
# 英文译名为空串表示该标签自身已是通用代码（KG/G1-G2/CEFR）或已含双语括号。
# ============================================================================

_FICTION_GENRE_EN: dict[str, str] = {
    "奇幻魔法": "Fantasy",
    "硬核科幻": "Sci-Fi",
    "太空歌剧": "Space Opera",
    "推理悬疑": "Mystery & Suspense",
    "历史小说": "Historical Fiction",
    "校园与成长": "Coming-of-Age",
    "动物小说": "Animal Fiction",
    "神话与民间传说": "Mythology & Folklore",
    "幽默搞笑": "Humor",
    "反乌托邦": "Dystopian",
    "现实与经典文学": "Literary & Classic Fiction",
}

_NONFICTION_GENRE_EN: dict[str, str] = {
    "天文地理": "Astronomy & Geography",
    "生命科学": "Life Sciences",
    "工程与编程": "Engineering & Coding",
    "历史人文": "History & Humanities",
    "人物传记": "Biography",
    "艺术审美": "Art & Aesthetics",
    "心理与社交": "Psychology & Social",
    "商业与管理": "Business & Management",
    "哲学思辨": "Philosophy",
    "运动健康": "Sports & Health",
}

_CONTROLLED_VOCAB_EN: dict[str, dict[str, str]] = {
    # 一、读者适读与安全分级（硬过滤护栏）
    "interest_levels": {
        lvl: "" for lvl in ("KG", "G1-G2", "G3-G5", "G6-G8", "G9-G10", "G11-G12")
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
    # 二、IB 课程与育人框架映射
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
        "语言与文学": "Language & Literature",
        "语言习得": "Language Acquisition",
        "历史": "History",
        "经济与商业": "Economics & Business",
        "心理学": "Psychology",
        "哲学": "Philosophy",
        "生物": "Biology",
        "物理": "Physics",
        "化学": "Chemistry",
        "计算机科学": "Computer Science",
        "环境系统与社会": "Environmental Systems & Societies",
        "数学": "Mathematics",
        "视觉艺术": "Visual Arts",
        "戏剧与电影": "Theatre & Film",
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
        "散文与非虚构": "Prose & Non-Fiction",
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
    # 三、文献形态与阅读负荷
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
    # 四、内容题材与细粒度母题
    "fiction_type": {
        "虚构": "Fiction",
        "非虚构": "Non-Fiction",
    },
    "genres": {**_FICTION_GENRE_EN, **_NONFICTION_GENRE_EN},
    # 五、阅读体验与情绪基调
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
    # 六、校本场景与动态运营标签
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

# 离线规则与常用开放标签的英文译名
_COMMON_OPEN_TAG_EN: dict[str, str] = {
    "人工智能": "Artificial Intelligence",
    "人工智能伦理": "AI Ethics",
    "软件工程": "Software Engineering",
    "分布式系统": "Distributed Systems",
    "架构": "System Architecture",
    "数据库": "Database",
    "海洋生态与塑料污染": "Marine Ecology & Plastic Pollution",
    "女性科学家": "Women in Science",
    "转学与新环境适应": "New School Adjustment",
    "火星探索与太空求生": "Mars Exploration & Survival",
    "沧海遗珠": "Hidden Gem",
}

CONTROLLED_VOCABULARIES: dict[str, tuple[str, ...]] = {
    key: tuple(vocab) for key, vocab in _CONTROLLED_VOCAB_EN.items()
}

INTEREST_LEVELS: tuple[str, ...] = CONTROLLED_VOCABULARIES["interest_levels"]
INTEREST_BAND_INDEX: dict[str, int] = {
    level: idx for idx, level in enumerate(INTEREST_LEVELS)
}
CONTENT_ADVISORY_LEVELS: tuple[str, ...] = CONTROLLED_VOCABULARIES["content_advisory"]
CONTENT_ADVISORY_SEVERITY: dict[str, int] = {
    level: idx for idx, level in enumerate(CONTENT_ADVISORY_LEVELS)
}
FICTION_GENRES: tuple[str, ...] = tuple(_FICTION_GENRE_EN)
ALL_GENRES: tuple[str, ...] = CONTROLLED_VOCABULARIES["genres"]

TAG_EN: dict[str, str] = {
    **{
        zh: en
        for vocab in _CONTROLLED_VOCAB_EN.values()
        for zh, en in vocab.items()
        if en
    },
    **_COMMON_OPEN_TAG_EN,
}


def format_bilingual_tag(tag: str) -> str:
    """将单个标签格式化为中英双语展示形式（如 '哲学思辨(Philosophy)'）。"""
    en = TAG_EN.get(tag)
    return f"{tag}({en})" if en else tag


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
    "readability": "一、读者适读与安全分级",
    "ib": "二、IB 课程与育人框架映射",
    "format_info": "三、文献形态与阅读负荷",
    "subjects": "四、内容题材与细粒度母题",
    "experience": "五、阅读体验与情绪基调",
    "operations": "六、校本场景与动态运营标签",
}

# 缩写、俗称与多义英文词的显式映射（其余英文译名与双语形式由 _CONTROLLED_VOCAB_EN 自动生成）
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
    "comics": "图像小说/漫画",
    "manga": "图像小说/漫画",
    "漫画": "图像小说/漫画",
    "图像小说": "图像小说/漫画",
    "nonfiction": "非虚构",
    "奇幻": "奇幻魔法",
    "魔法": "奇幻魔法",
    "scifi": "硬核科幻",
    "science fiction": "硬核科幻",
    "科幻": "硬核科幻",
    "科幻小说": "硬核科幻",
    "硬科幻": "硬核科幻",
    "mystery": "推理悬疑",
    "detective": "推理悬疑",
    "侦探": "推理悬疑",
    "推理": "推理悬疑",
    "推理小说": "推理悬疑",
    "悬疑": "推理悬疑",
    "dystopia": "反乌托邦",
    "校园": "校园与成长",
    "成长": "校园与成长",
    "幽默": "幽默搞笑",
    "搞笑": "幽默搞笑",
    "coding": "工程与编程",
    "programming": "工程与编程",
    "编程": "工程与编程",
    "程序设计": "工程与编程",
    "python": "Python",
    "py": "Python",
    "ai": "人工智能",
    "ml": "人工智能",
    "machine learning": "人工智能",
    "deep learning": "人工智能",
    "机器学习": "人工智能",
    "深度学习": "人工智能",
    "软件开发": "软件工程",
    "psychology": "心理与社交",
    "心理学": "心理与社交",
    "history": "历史人文",
    "历史": "历史人文",
    "传记": "人物传记",
    "business": "商业与管理",
    "finance": "商业与管理",
    "商业": "商业与管理",
    "literature": "现实与经典文学",
    "文学": "现实与经典文学",
    "classic": "IB经典书单",
    "经典": "IB经典书单",
    "philosophy": "哲学思辨",
    "哲学": "哲学思辨",
    "science": "生命科学",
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
    has_l = bool(match.group(3))
    if not digits and prefix != "BR":
        return None
    if not prefix and not has_l and not digits:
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
    "幽默搞笑": "😂 爆笑开心(Laugh Out Loud)",
    "奇幻魔法": "✨ 魔法奇幻(Magic & Fantasy)",
    "硬核科幻": "🚀 太空科创(Space & Sci-Fi)",
    "太空歌剧": "🚀 星际探险(Galactic Adventure)",
    "天文地理": "🌍 宇宙地理(Space & Earth)",
    "推理悬疑": "🕵️ 解谜小侦探(Mystery Detective)",
    "悬疑烧脑": "🕵️ 解谜小侦探(Mystery Detective)",
    "动物小说": "🐾 动物伙伴(Animal Friends)",
    "动物拟人主角": "🐾 动物伙伴(Animal Friends)",
    "图像小说/漫画": "🎨 趣味漫画(Fun Comics)",
    "图画书": "🖼️ 精美绘本(Picture Book)",
    "无字绘本": "🖼️ 创意无字书(Wordless Book)",
    "科普百科图鉴": "💡 好奇大百科(Curious Facts)",
    "工程与编程": "🤖 创客与编程(Maker & Coding)",
    "生命科学": "🔬 生命奥秘(Life Science)",
    "温暖治愈": "💖 温暖治愈(Heartwarming)",
    "热血燃向": "🔥 热血成长(Inspiring)",
    "紧张刺激": "🧭 刺激历险(Thrilling Adventure)",
    "快节奏强情节": "⚡ 一口气读完(Page-Turner)",
    "历史人文": "🏛️ 穿越历史(Time Travel History)",
    "历史小说": "🏛️ 穿越历史(Time Travel History)",
    "人物传记": "🌟 榜样故事(Inspiring Lives)",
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
    """生成面向 DP 学生与教师的多维课程与分级专业摘要（标签中英双语）。"""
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
    """导出完整的六维受控词表 + 开放标签 JSON Schema，供大模型批量冷启动打标与 LMS 对接使用。"""

    def _arr(key: str) -> dict[str, Any]:
        return {
            "type": "array",
            "items": {"type": "string", "enum": list(CONTROLLED_VOCABULARIES[key])},
        }

    def _opt(key: str) -> dict[str, Any]:
        return {"type": ["string", "null"], "enum": [*CONTROLLED_VOCABULARIES[key], None]}

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "CurioIBK12BookTagSchema",
        "description": "IB K-12 图书馆六维图书标签建模与 AI 自动打标受控词表 Schema",
        "type": "object",
        "properties": {
            "readability": {
                "type": "object",
                "description": "维度一：读者适读与安全分级（硬过滤护栏）",
                "properties": {
                    "interest_levels": _arr("interest_levels"),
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
                        "description": "安全一票否决项，建议人工复核",
                    },
                },
                "required": ["interest_levels", "content_advisory"],
            },
            "ib": {
                "type": "object",
                "description": "维度二：IB 课程与育人框架映射",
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
            "format_info": {
                "type": "object",
                "description": "维度三：文献形态与阅读负荷（含系列连贯属性）",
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
            "subjects": {
                "type": "object",
                "description": "维度四：内容题材（受控二级体裁）与细粒度母题（开放微主题）",
                "properties": {
                    "fiction_type": _opt("fiction_type"),
                    "genres": _arr("genres"),
                    "micro_topics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "开放标签：具体探究微主题，配合语义向量检索",
                    },
                },
            },
            "experience": {
                "type": "object",
                "description": "维度五：阅读体验与情绪基调",
                "properties": {
                    "moods": _arr("moods"),
                    "pacing_styles": _arr("pacing_styles"),
                    "protagonist_types": _arr("protagonist_types"),
                },
            },
            "operations": {
                "type": "object",
                "description": "维度六：校本场景与动态运营标签",
                "properties": {
                    "scenarios": _arr("scenarios"),
                    "awards": _arr("awards"),
                    "campus_tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "校本动态书单与运营标签，建议人工复核绑定",
                    },
                    "borrow_count": {"type": "integer", "minimum": 0},
                },
            },
        },
        "required": ["readability", "ib", "format_info", "subjects", "experience", "operations"],
    }
