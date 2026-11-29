"""IB K-12 图书馆六维标签体系、受控词表、同义词映射、角色视图与 JSON Schema 定义。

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
# 一、读者适读与安全分级（硬过滤护栏）
# ============================================================================

INTEREST_LEVELS: tuple[str, ...] = (
    "KG",
    "G1-G2",
    "G3-G5",
    "G6-G8",
    "G9-G10",
    "G11-G12",
)

INTEREST_BAND_INDEX: dict[str, int] = {
    level: idx for idx, level in enumerate(INTEREST_LEVELS)
}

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

LEXILE_PREFIX_MEANINGS: dict[str, str] = {
    "AD": "Adult Directed（亲子/教师共读）",
    "HL": "High-Low（高心智兴趣、低语言难度）",
    "GN": "Graphic Novel（漫画/图像小说）",
    "BR": "Beginning Reader（初阶解码读物）",
    "NP": "Non-Prose（诗歌/戏剧/非散文）",
}

CEFR_LEVELS: tuple[str, ...] = (
    "Pre-A1",
    "A1",
    "A2",
    "B1",
    "B2",
    "C1",
    "C2",
)

ZH_READING_LEVELS: tuple[str, ...] = (
    "注音读物",
    "桥梁书",
    "青少版",
    "通用普及",
    "成人原著",
)

CONTENT_ADVISORY_LEVELS: tuple[str, ...] = (
    "全龄安全",
    "轻度冲突",
    "高年级慎读",
)

CONTENT_ADVISORY_SEVERITY: dict[str, int] = {
    "全龄安全": 0,
    "轻度冲突": 1,
    "高年级慎读": 2,
}

# ============================================================================
# 二、IB 课程与育人框架映射
# ============================================================================

PYP_TRANSDISCIPLINARY_THEMES: tuple[str, ...] = (
    "我们是谁",
    "我们身处什么时空",
    "我们如何表达自己",
    "世界如何运作",
    "我们如何组织自己",
    "共享地球",
)

PYP_SPECIFIED_CONCEPTS: tuple[str, ...] = (
    "形式",
    "功能",
    "原因",
    "变化",
    "联系",
    "观点",
    "责任",
)

MYP_GLOBAL_CONTEXTS: tuple[str, ...] = (
    "身份认同与关系",
    "时空定位",
    "个人与文化表达",
    "科学与技术创新",
    "全球化与可持续发展",
    "公平与发展",
)

MYP_PROJECT_SUPPORTS: tuple[str, ...] = (
    "IDU跨学科单元",
    "个人设计(Personal Project)",
    "社区设计(Community Project)",
)

DP_SUBJECTS: tuple[str, ...] = (
    "语言与文学",
    "语言习得",
    "历史",
    "经济与商业",
    "心理学",
    "哲学",
    "生物",
    "物理",
    "化学",
    "计算机科学",
    "环境系统与社会",
    "数学",
    "视觉艺术",
    "戏剧与电影",
)

TOK_CONNECTIONS: tuple[str, ...] = (
    "TOK:自然科学",
    "TOK:人文科学",
    "TOK:历史",
    "TOK:艺术",
    "TOK:数学",
    "TOK:知识与技术",
    "TOK:知识与语言",
    "TOK:知识与政治",
    "TOK:知识与伦理",
    "TOK:知识与原住民社会",
)

EE_DEPTH_LEVELS: tuple[str, ...] = (
    "学科科普入门",
    "学术综述",
    "一手史料/研究数据",
    "研究方法论",
)

DP_LANG_A_ATTRIBUTES: tuple[str, ...] = (
    "PRL规定作家",
    "翻译作品",
    "长篇小说",
    "戏剧",
    "诗歌",
    "散文与非虚构",
)

IB_LEARNER_PROFILE: tuple[str, ...] = (
    "探究者",
    "知识渊博",
    "勤于思考",
    "善于交流",
    "坚持原则",
    "胸襟开阔",
    "懂得关爱",
    "敢于尝试",
    "全面发展",
    "及时反思",
)

ATL_SKILLS: tuple[str, ...] = (
    "研究技能",
    "思考技能",
    "沟通技能",
    "社交协作",
    "自我管理",
)

CULTURAL_PERSPECTIVES: tuple[str, ...] = (
    "中华传统文化",
    "中国现当代视角",
    "欧美文化视角",
    "拉美文化视角",
    "非洲文化视角",
    "亚太与东亚视角",
    "中东与南亚视角",
    "原住民文化",
    "全球多元视野",
)

# ============================================================================
# 三、文献形态与阅读负荷
# ============================================================================

BOOK_LANGUAGES: tuple[str, ...] = (
    "中文简体",
    "中文繁体",
    "英文原版",
    "中英双语",
    "多语种/小语种",
)

EDITION_TYPES: tuple[str, ...] = (
    "原著",
    "译本",
    "双语对照",
    "青少改编版",
)

BOOK_FORMATS: tuple[str, ...] = (
    "无字绘本",
    "图画书",
    "自然拼读解码书",
    "桥梁书",
    "图像小说/漫画",
    "纯文字小说",
    "科普百科图鉴",
    "学术与社科专著",
    "诗歌/戏剧集",
    "立体/互动书",
    "期刊",
)

LENGTH_BUCKETS: tuple[str, ...] = (
    "短篇(<50页)",
    "中篇(50-200页)",
    "长篇(200-400页)",
    "大部头(400页+)",
)

ILLUSTRATION_RATIOS: tuple[str, ...] = (
    "全图/重图",
    "半图半文",
    "纯文字",
)

# ============================================================================
# 四、内容题材与细粒度母题（二级标准体裁受控 + 微主题开放）
# ============================================================================

FICTION_TYPES: tuple[str, ...] = ("虚构", "非虚构")

FICTION_GENRES: tuple[str, ...] = (
    "奇幻魔法",
    "硬核科幻",
    "太空歌剧",
    "推理悬疑",
    "历史小说",
    "校园与成长",
    "动物小说",
    "神话与民间传说",
    "幽默搞笑",
    "反乌托邦",
    "现实与经典文学",
)

NONFICTION_GENRES: tuple[str, ...] = (
    "天文地理",
    "生命科学",
    "工程与编程",
    "历史人文",
    "人物传记",
    "艺术审美",
    "心理与社交",
    "商业与管理",
    "哲学思辨",
    "运动健康",
)

ALL_GENRES: tuple[str, ...] = FICTION_GENRES + NONFICTION_GENRES

# ============================================================================
# 五、阅读体验与情绪基调
# ============================================================================

MOODS: tuple[str, ...] = (
    "轻松爆笑",
    "温暖治愈",
    "紧张刺激",
    "热血燃向",
    "脑洞奇特",
    "深沉思辨",
    "感人催泪",
    "悬疑烧脑",
)

PACING_STYLES: tuple[str, ...] = (
    "快节奏强情节",
    "细腻慢热重人物",
    "日记/书信体",
    "多视角叙事",
    "非线性叙事",
    "视觉图像叙事",
    "逻辑推演与论证",
)

PROTAGONIST_TYPES: tuple[str, ...] = (
    "同龄儿童/青少年主角",
    "动物拟人主角",
    "逆境成长型主角",
    "团队群像",
    "女性榜样主角",
    "探索者/科学家视角",
)

# ============================================================================
# 六、校本场景与动态运营标签（场景/奖项受控 + 校本运营开放）
# ============================================================================

SCENARIO_TAGS: tuple[str, ...] = (
    "大声朗读(Read-Aloud)",
    "SEL社交情感支持",
    "Hi-Lo(高兴趣低难度)",
    "UOI探究核心书目",
    "班主任晨会共读",
    "EAL分级阅读",
)

AWARD_TAGS: tuple[str, ...] = (
    "纽伯瑞奖(Newbery)",
    "凯迪克奖(Caldecott)",
    "卡内基奖(Carnegie)",
    "雨果奖(Hugo)",
    "文津图书奖",
    "丰子恺图画书奖",
    "Battle of the Books",
    "IB经典书单",
)

READER_ROLES: tuple[str, ...] = (
    "primary_student",
    "middle_student",
    "dp_student",
    "teacher",
)

# 六大维度元数据定义（用于统计、校验与展示）
DIMENSION_LABELS: dict[str, str] = {
    "readability": "一、读者适读与安全分级",
    "ib": "二、IB 课程与育人框架映射",
    "format_info": "三、文献形态与阅读负荷",
    "subjects": "四、内容题材与细粒度母题",
    "experience": "五、阅读体验与情绪基调",
    "operations": "六、校本场景与动态运营标签",
}

CONTROLLED_VOCABULARIES: dict[str, tuple[str, ...]] = {
    "interest_levels": INTEREST_LEVELS,
    "cefr": CEFR_LEVELS,
    "zh_level": ZH_READING_LEVELS,
    "content_advisory": CONTENT_ADVISORY_LEVELS,
    "pyp_themes": PYP_TRANSDISCIPLINARY_THEMES,
    "pyp_concepts": PYP_SPECIFIED_CONCEPTS,
    "myp_global_contexts": MYP_GLOBAL_CONTEXTS,
    "myp_projects": MYP_PROJECT_SUPPORTS,
    "dp_subjects": DP_SUBJECTS,
    "tok_connections": TOK_CONNECTIONS,
    "ee_depth": EE_DEPTH_LEVELS,
    "dp_lang_a": DP_LANG_A_ATTRIBUTES,
    "learner_profile": IB_LEARNER_PROFILE,
    "atl_skills": ATL_SKILLS,
    "cultural_perspectives": CULTURAL_PERSPECTIVES,
    "language": BOOK_LANGUAGES,
    "edition_type": EDITION_TYPES,
    "book_format": BOOK_FORMATS,
    "length_bucket": LENGTH_BUCKETS,
    "illustration_ratio": ILLUSTRATION_RATIOS,
    "fiction_type": FICTION_TYPES,
    "genres": ALL_GENRES,
    "moods": MOODS,
    "pacing_styles": PACING_STYLES,
    "protagonist_types": PROTAGONIST_TYPES,
    "scenarios": SCENARIO_TAGS,
    "awards": AWARD_TAGS,
}

# 中英文双语同义词 -> 规范标签名
TAG_SYNONYMS: dict[str, str] = {
    # 语种与分级
    "zh": "中文简体",
    "zh-cn": "中文简体",
    "chinese": "中文简体",
    "zh-tw": "中文繁体",
    "zh-hk": "中文繁体",
    "en": "英文原版",
    "english": "英文原版",
    "bilingual": "中英双语",
    "双语": "中英双语",
    "幼儿/kg": "KG",
    "幼儿园": "KG",
    "safe": "全龄安全",
    "all-ages": "全龄安全",
    "mild": "轻度冲突",
    "mature": "高年级慎读",
    "high-sensitivity": "高年级慎读",
    # PYP 超学科主题与概念
    "who we are": "我们是谁",
    "where we are in place and time": "我们身处什么时空",
    "how we express ourselves": "我们如何表达自己",
    "how the world works": "世界如何运作",
    "how we organize ourselves": "我们如何组织自己",
    "how we organise ourselves": "我们如何组织自己",
    "sharing the planet": "共享地球",
    "form": "形式",
    "function": "功能",
    "causation": "原因",
    "change": "变化",
    "connection": "联系",
    "perspective": "观点",
    "responsibility": "责任",
    # MYP 全球背景
    "identities and relationships": "身份认同与关系",
    "orientation in space and time": "时空定位",
    "personal and cultural expression": "个人与文化表达",
    "scientific and technical innovation": "科学与技术创新",
    "globalization and sustainability": "全球化与可持续发展",
    "fairness and development": "公平与发展",
    "idu": "IDU跨学科单元",
    "personal project": "个人设计(Personal Project)",
    # DP / 学习者培养目标 / ATL
    "tok": "TOK:人文科学",
    "prl": "PRL规定作家",
    "works in translation": "翻译作品",
    "翻译文学": "翻译作品",
    "inquirers": "探究者",
    "inquirer": "探究者",
    "knowledgeable": "知识渊博",
    "thinkers": "勤于思考",
    "communicators": "善于交流",
    "principled": "坚持原则",
    "open-minded": "胸襟开阔",
    "caring": "懂得关爱",
    "risk-takers": "敢于尝试",
    "courageous": "敢于尝试",
    "balanced": "全面发展",
    "reflective": "及时反思",
    # 文献形态
    "picture book": "图画书",
    "绘本": "图画书",
    "wordless picture book": "无字绘本",
    "decodable": "自然拼读解码书",
    "early chapter": "桥梁书",
    "graphic novel": "图像小说/漫画",
    "comic": "图像小说/漫画",
    "comics": "图像小说/漫画",
    "manga": "图像小说/漫画",
    "漫画": "图像小说/漫画",
    "图像小说": "图像小说/漫画",
    # 题材与微主题常见同义词
    "fiction": "虚构",
    "non-fiction": "非虚构",
    "nonfiction": "非虚构",
    "fantasy": "奇幻魔法",
    "奇幻": "奇幻魔法",
    "魔法": "奇幻魔法",
    "sci-fi": "硬核科幻",
    "scifi": "硬核科幻",
    "science fiction": "硬核科幻",
    "科幻": "硬核科幻",
    "科幻小说": "硬核科幻",
    "硬科幻": "硬核科幻",
    "space opera": "太空歌剧",
    "mystery": "推理悬疑",
    "detective": "推理悬疑",
    "侦探": "推理悬疑",
    "推理": "推理悬疑",
    "推理小说": "推理悬疑",
    "悬疑": "推理悬疑",
    "dystopia": "反乌托邦",
    "dystopian": "反乌托邦",
    "coming-of-age": "校园与成长",
    "校园": "校园与成长",
    "成长": "校园与成长",
    "humor": "幽默搞笑",
    "幽默": "幽默搞笑",
    "搞笑": "幽默搞笑",
    "coding": "工程与编程",
    "programming": "工程与编程",
    "编程": "工程与编程",
    "程序设计": "工程与编程",
    "python": "Python编程",
    "py": "Python编程",
    "ai": "人工智能",
    "ml": "人工智能",
    "machine learning": "人工智能",
    "deep learning": "人工智能",
    "机器学习": "人工智能",
    "深度学习": "人工智能",
    "psychology": "心理与社交",
    "心理学": "心理与社交",
    "history": "历史人文",
    "历史": "历史人文",
    "biography": "人物传记",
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
    # 阅读体验
    "plot-driven": "快节奏强情节",
    "character-driven": "细腻慢热重人物",
    "治愈": "温暖治愈",
    # 校本场景与奖项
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
    "hidden gem": "沧海遗珠",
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
    if canonical is None:
        return None
    return INTEREST_BAND_INDEX[canonical]


def max_allowed_advisory_severity(
    grade_or_band: str | None = None,
    role: str | None = None,
) -> int:
    """计算指定读者账号允许接触的最高内容敏感度等级（安全护栏一票否决）。

    - 教师/馆员 (teacher)：允许查看全馆级别 (2: 高年级慎读)
    - 幼儿园 (KG)：仅允许 全龄安全 (0)
    - 小学至初中低中年级 (G1-G8)：允许 全龄安全 / 轻度冲突 (1)，硬屏蔽 高年级慎读 (2)
    - 高中/预科高年级 (G9-G12)：允许全部级别 (2)
    """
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


# 低年级趣味图标映射（区分角色视图：把底层专业标签转为小学生易懂的趣味徽章）
_JUNIOR_BADGE_MAPPING: dict[str, str] = {
    "轻松爆笑": "😂 爆笑开心",
    "幽默搞笑": "😂 爆笑开心",
    "奇幻魔法": "✨ 魔法奇幻",
    "硬核科幻": "🚀 太空科创",
    "太空歌剧": "🚀 星际探险",
    "天文地理": "🌍 宇宙地理",
    "推理悬疑": "🕵️ 解谜小侦探",
    "悬疑烧脑": "🕵️ 解谜小侦探",
    "动物小说": "🐾 动物伙伴",
    "动物拟人主角": "🐾 动物伙伴",
    "图像小说/漫画": "🎨 趣味漫画",
    "图画书": "🖼️ 精美绘本",
    "无字绘本": "🖼️ 创意无字书",
    "科普百科图鉴": "💡 好奇大百科",
    "工程与编程": "🤖 创客与编程",
    "生命科学": "🔬 生命奥秘",
    "温暖治愈": "💖 温暖治愈",
    "热血燃向": "🔥 热血成长",
    "紧张刺激": "🧭 刺激历险",
    "快节奏强情节": "⚡ 一口气读完",
    "历史人文": "🏛️ 穿越历史",
    "历史小说": "🏛️ 穿越历史",
    "人物传记": "🌟 榜样故事",
    "共享地球": "🌱 地球小卫士",
    "懂得关爱": "🤝 友善关爱",
    "探究者": "🔍 小小探究家",
    "敢于尝试": "🦁 勇敢尝试",
}


def format_junior_badges(book: Book, max_badges: int = 5) -> list[str]:
    """生成面向低年级学生的趣味图标徽章列表。"""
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
        badges.append("🏆 大奖好书")
    if not badges:
        badges.append("📚 奇阅精选")
    return badges


def format_academic_summary(book: Book) -> str:
    """生成面向 DP 学生与教师的多维课程与分级专业摘要。"""
    parts: list[str] = []
    levels = "/".join(book.readability.interest_levels) or "全学段"
    diff_items = [
        x
        for x in (
            book.readability.lexile,
            f"CEFR:{book.readability.cefr}" if book.readability.cefr else None,
            book.readability.zh_level,
        )
        if x
    ]
    diff_str = " · ".join(diff_items) if diff_items else book.language
    parts.append(f"分级[{levels} | {diff_str} | {book.readability.content_advisory}]")

    ib_items: list[str] = []
    if book.ib.pyp_themes:
        ib_items.append(f"PYP:{'/'.join(book.ib.pyp_themes)}")
    if book.ib.pyp_concepts:
        ib_items.append(f"概念:{'/'.join(book.ib.pyp_concepts)}")
    if book.ib.myp_global_contexts:
        ib_items.append(f"MYP:{'/'.join(book.ib.myp_global_contexts)}")
    if book.ib.dp_subjects:
        ib_items.append(f"DP:{'/'.join(book.ib.dp_subjects)}")
    if book.ib.tok_connections:
        ib_items.append(f"{'/'.join(book.ib.tok_connections)}")
    if book.ib.ee_depth:
        ib_items.append(f"EE:{book.ib.ee_depth}")
    if book.ib.dp_lang_a:
        ib_items.append(f"LangA:{'/'.join(book.ib.dp_lang_a)}")
    if ib_items:
        parts.append("IB[" + " | ".join(ib_items) + "]")

    if book.format_info.series_name:
        seq_flag = "强连贯" if book.format_info.series_sequential else "独立分册"
        order_str = f"#{book.format_info.series_order}" if book.format_info.series_order else ""
        parts.append(f"系列[{book.format_info.series_name}{order_str}·{seq_flag}]")

    return " ；".join(parts)


def export_taxonomy_json_schema() -> dict[str, Any]:
    """导出完整的六维受控词表 + 开放标签 JSON Schema，供大模型批量冷启动打标与 LMS 对接使用。"""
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
                    "interest_levels": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(INTEREST_LEVELS)},
                    },
                    "lexile": {
                        "type": ["string", "null"],
                        "pattern": "^(AD|HL|GN|BR|NP)?[0-9]+L$",
                    },
                    "ar_level": {"type": ["number", "null"], "minimum": 0, "maximum": 15},
                    "cefr": {"type": ["string", "null"], "enum": [*CEFR_LEVELS, None]},
                    "zh_level": {
                        "type": ["string", "null"],
                        "enum": [*ZH_READING_LEVELS, None],
                    },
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
                    "pyp_themes": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(PYP_TRANSDISCIPLINARY_THEMES)},
                    },
                    "pyp_concepts": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(PYP_SPECIFIED_CONCEPTS)},
                    },
                    "myp_global_contexts": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(MYP_GLOBAL_CONTEXTS)},
                    },
                    "myp_projects": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(MYP_PROJECT_SUPPORTS)},
                    },
                    "dp_subjects": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(DP_SUBJECTS)},
                    },
                    "tok_connections": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(TOK_CONNECTIONS)},
                    },
                    "ee_depth": {
                        "type": ["string", "null"],
                        "enum": [*EE_DEPTH_LEVELS, None],
                    },
                    "dp_lang_a": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(DP_LANG_A_ATTRIBUTES)},
                    },
                    "learner_profile": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(IB_LEARNER_PROFILE)},
                    },
                    "atl_skills": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(ATL_SKILLS)},
                    },
                    "cultural_perspectives": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(CULTURAL_PERSPECTIVES)},
                    },
                },
            },
            "format_info": {
                "type": "object",
                "description": "维度三：文献形态与阅读负荷（含系列连贯属性）",
                "properties": {
                    "edition_type": {"type": "string", "enum": list(EDITION_TYPES)},
                    "book_format": {"type": "string", "enum": list(BOOK_FORMATS)},
                    "page_count": {"type": ["integer", "null"], "minimum": 1},
                    "length_bucket": {
                        "type": ["string", "null"],
                        "enum": [*LENGTH_BUCKETS, None],
                    },
                    "illustration_ratio": {
                        "type": "string",
                        "enum": list(ILLUSTRATION_RATIOS),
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
                    "fiction_type": {
                        "type": ["string", "null"],
                        "enum": [*FICTION_TYPES, None],
                    },
                    "genres": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(ALL_GENRES)},
                    },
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
                    "moods": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(MOODS)},
                    },
                    "pacing_styles": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(PACING_STYLES)},
                    },
                    "protagonist_types": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(PROTAGONIST_TYPES)},
                    },
                },
            },
            "operations": {
                "type": "object",
                "description": "维度六：校本场景与动态运营标签",
                "properties": {
                    "scenarios": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(SCENARIO_TAGS)},
                    },
                    "awards": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(AWARD_TAGS)},
                    },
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
