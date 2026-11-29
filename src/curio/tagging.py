"""IB K-12 多维图书打标签引擎：受控词表校验、双语同义词归一化、六维规则推断与近邻标签迁移。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import re

from curio.models import Book, TagSuggestion
from curio.taxonomy import (
    ALL_GENRES,
    ATL_SKILLS,
    AWARD_TAGS,
    BOOK_FORMATS,
    CONTENT_ADVISORY_LEVELS,
    CONTENT_ADVISORY_SEVERITY,
    CONTROLLED_VOCABULARIES,
    CULTURAL_PERSPECTIVES,
    DP_LANG_A_ATTRIBUTES,
    DP_SUBJECTS,
    EE_DEPTH_LEVELS,
    FICTION_GENRES,
    IB_LEARNER_PROFILE,
    INTEREST_LEVELS,
    MOODS,
    MYP_GLOBAL_CONTEXTS,
    MYP_PROJECT_SUPPORTS,
    NONFICTION_GENRES,
    PACING_STYLES,
    PROTAGONIST_TYPES,
    PYP_SPECIFIED_CONCEPTS,
    PYP_TRANSDISCIPLINARY_THEMES,
    SCENARIO_TAGS,
    TAG_SYNONYMS,
    TOK_CONNECTIONS,
    derive_length_bucket,
    normalize_interest_level,
    parse_lexile,
)
from curio.text_utils import TfidfVectorizer, cosine_similarity, tokenize_text

# 兼容旧版导出名称，合并细粒度常用别名
DEFAULT_TAG_SYNONYMS: dict[str, str] = {
    **TAG_SYNONYMS,
    "python": "Python",
    "py": "Python",
    "software engineering": "软件工程",
    "软件开发": "软件工程",
    "distributed systems": "分布式系统",
    "database": "数据库",
    "architecture": "架构",
    "self-help": "自我管理",
    "自我成长": "自我管理",
    "个人成长": "自我管理",
}

# 多维关键词词典：(dimension, subdimension, canonical_tag, is_controlled, needs_review) -> 触发词元组
RuleKey = tuple[str, str, str, bool, bool]

STRUCTURED_TAG_RULES: dict[RuleKey, tuple[str, ...]] = {
    # --- 维度一：适读与内容敏感度护栏（安全项强制标记人工复核） ---
    ("readability", "content_advisory", "高年级慎读", True, True): (
        "凶案",
        "杀害",
        "杀人",
        "战乱",
        "战争残酷",
        "霸凌",
        "心理创伤",
        "抑郁",
        "文化大革命",
        "政治动荡",
        "黑暗森林",
        "离奇死亡",
        "暴风雪山庄",
        "血腥",
    ),
    ("readability", "content_advisory", "轻度冲突", True, True): (
        "离世",
        "告别",
        "校园摩擦",
        "外貌差异",
        "转学",
        "沙尘暴",
        "独自遗留",
        "孤儿",
        "偏见",
    ),
    ("readability", "interest_levels", "KG", True, False): (
        "绘本",
        "毛毛虫",
        "睡前",
        "儿歌",
        "无字书",
        "幼儿园",
        "低幼",
    ),
    ("readability", "interest_levels", "G1-G2", True, False): (
        "注音",
        "桥梁书",
        "神奇树屋",
        "童话",
        "自然拼读",
    ),
    ("readability", "interest_levels", "G3-G5", True, False): (
        "纽伯瑞",
        "小学",
        "魔法石",
        "小屁孩日记",
        "海洋生态",
        "好奇百科",
    ),
    ("readability", "interest_levels", "G6-G8", True, False): (
        "初中",
        "青春期",
        "图像小说",
        "少年成长",
        "火星求生",
        "田径队",
    ),
    ("readability", "interest_levels", "G9-G10", True, False): (
        "高中",
        "反乌托邦",
        "外星文明",
        "帝国制度",
        "政治阴谋",
    ),
    ("readability", "interest_levels", "G11-G12", True, False): (
        "认识论",
        "拓展论文",
        "行为经济学",
        "魔幻现实主义",
        "诺贝尔",
        "认知偏差",
        "分布式系统",
    ),
    # --- 维度二：IB 课程与育人框架 ---
    ("ib", "pyp_themes", "我们是谁", True, False): (
        "自我",
        "友谊",
        "成长",
        "接纳",
        "心理",
        "习惯",
        "身份",
        "生命韧性",
    ),
    ("ib", "pyp_themes", "我们身处什么时空", True, False): (
        "恐龙",
        "历史",
        "古文明",
        "迁徙",
        "航天",
        "朝代",
        "时代",
        "公元",
    ),
    ("ib", "pyp_themes", "我们如何表达自己", True, False): (
        "绘本",
        "艺术",
        "戏剧",
        "诗歌",
        "幽默",
        "创作",
        "日记",
        "表达",
    ),
    ("ib", "pyp_themes", "世界如何运作", True, False): (
        "机械",
        "物理",
        "植物学",
        "化学",
        "工程",
        "编程",
        "神经网络",
        "算法",
        "演化",
        "宇宙",
        "毛毛虫",
    ),
    ("ib", "pyp_themes", "我们如何组织自己", True, False): (
        "社区",
        "分享",
        "合作",
        "制度",
        "货币",
        "管理",
        "团队",
        "经济学",
    ),
    ("ib", "pyp_themes", "共享地球", True, False): (
        "生态",
        "海洋",
        "塑料",
        "污染",
        "气候",
        "环保",
        "自然",
        "地球",
        "沙漠星球",
    ),
    ("ib", "pyp_concepts", "功能", True, False): ("原理", "机制", "运作", "架构", "工程"),
    ("ib", "pyp_concepts", "原因", True, False): ("原因", "根源", "因果", "引发"),
    ("ib", "pyp_concepts", "变化", True, False): ("蜕变", "演化", "革命", "变迁", "兴衰", "成长"),
    ("ib", "pyp_concepts", "联系", True, False): ("共生", "友谊", "生态", "联结", "网络"),
    ("ib", "pyp_concepts", "观点", True, False): ("多视角", "偏见", "不同视角", "文化冲突"),
    ("ib", "pyp_concepts", "责任", True, False): ("责任", "伦理", "环保", "守护", "正义"),
    ("ib", "myp_global_contexts", "身份认同与关系", True, False): (
        "身份认同",
        "同伴",
        "友谊",
        "外貌差异",
        "转学",
        "青少年",
        "人际",
    ),
    ("ib", "myp_global_contexts", "时空定位", True, False): (
        "百年历史",
        "明朝",
        "人类简史",
        "革命",
        "帝国",
        "时代洪流",
    ),
    ("ib", "myp_global_contexts", "个人与文化表达", True, False): (
        "魔幻现实主义",
        "图像小说",
        "文化表达",
        "文学",
        "拉丁美洲",
        "伊朗",
        "作品选",
        "风物",
        "comic",
        "comics",
        "art",
        "literature",
        "poetry",
        "culture",
    ),
    ("ib", "myp_global_contexts", "科学与技术创新", True, False): (
        "编程",
        "python",
        "人工智能",
        "机器学习",
        "深度学习",
        "神经网络",
        "分布式",
        "工程学",
        "火星",
        "科学知识",
        "artificial intelligence",
        "machine learning",
        "machines",
        "technology",
        "robotics",
        "innovation",
    ),
    ("ib", "myp_global_contexts", "全球化与可持续发展", True, False): (
        "生态",
        "塑料污染",
        "可持续发展",
        "气候",
        "全球",
        "海洋",
        "sustainability",
        "climate",
        "globalization",
        "environment",
    ),
    ("ib", "myp_global_contexts", "公平与发展", True, False): (
        "平权",
        "算法偏见",
        "公平",
        "霸凌",
        "女性科学家",
        "社会制度",
        "政治",
        "politics",
        "political",
        "democracy",
        "government",
        "justice",
        "equality",
    ),
    ("ib", "dp_subjects", "计算机科学", True, False): (
        "python",
        "编程",
        "算法",
        "神经网络",
        "深度学习",
        "分布式",
        "数据库",
        "软件工程",
        "artificial intelligence",
        "machine learning",
        "computer science",
        "coding",
        "programming",
    ),
    ("ib", "dp_subjects", "数学", True, False): (
        "数学",
        "数学家",
        "几何",
        "代数",
        "微积分",
        "概率",
        "mathematics",
        "math",
        "maths",
        "mathematician",
        "geometry",
        "algebra",
        "calculus",
    ),
    ("ib", "dp_subjects", "哲学", True, False): (
        "哲学",
        "伦理",
        "伦理学",
        "道德困境",
        "philosophy",
        "ethics",
        "philosophical",
    ),
    ("ib", "dp_subjects", "视觉艺术", True, False): (
        "视觉艺术",
        "美术",
        "绘画",
        "漫画艺术",
        "comic art",
        "visual art",
        "fine art",
        "illustration",
    ),
    ("ib", "dp_subjects", "历史", True, False): (
        "明朝",
        "万历",
        "人类简史",
        "二战",
        "革命",
        "帝国制度",
        "history",
        "historical",
        "empire",
    ),
    ("ib", "dp_subjects", "心理学", True, False): (
        "心理学",
        "认知偏差",
        "直觉系统",
        "行为心理学",
        "psychology",
        "cognitive",
    ),
    ("ib", "dp_subjects", "经济与商业", True, False): (
        "经济学",
        "商业",
        "投资",
        "货币",
        "基金",
        "economics",
        "economy",
        "business",
        "finance",
    ),
    ("ib", "dp_subjects", "语言与文学", True, False): (
        "魔幻现实主义",
        "长篇小说",
        "文学",
        "家族",
        "时代洪流",
        "作品选",
        "散文",
        "literature",
        "poetry",
        "drama",
    ),
    ("ib", "dp_subjects", "环境系统与社会", True, False): (
        "海洋生态",
        "塑料污染",
        "生态法则",
        "气候",
        "ecology",
        "ecosystem",
        "climate",
    ),
    ("ib", "tok_connections", "TOK:知识与技术", True, False): (
        "人工智能",
        "大模型",
        "神经网络",
        "算法偏见",
        "科技伦理",
        "artificial intelligence",
        "machine learning",
        "technology",
    ),
    ("ib", "tok_connections", "TOK:知识与政治", True, False): (
        "政治",
        "政体",
        "民主",
        "politics",
        "political",
        "government",
        "democracy",
    ),
    ("ib", "tok_connections", "TOK:知识与伦理", True, False): (
        "伦理",
        "伦理学",
        "道德",
        "ethics",
        "ethical",
        "moral",
    ),
    ("ib", "tok_connections", "TOK:数学", True, False): (
        "数学",
        "数学家",
        "定理",
        "mathematics",
        "mathematician",
    ),
    ("ib", "tok_connections", "TOK:人文科学", True, False): (
        "认知偏差",
        "行为经济学",
        "心理史学",
        "智人",
    ),
    ("ib", "tok_connections", "TOK:历史", True, False): ("明朝", "历史切口", "史料", "百年历史"),
    ("ib", "tok_connections", "TOK:自然科学", True, False): ("物理学", "植物学", "宇宙博弈", "演化"),
    ("ib", "cultural_perspectives", "中华传统文化", True, False): (
        "风物",
        "民俗",
        "非遗",
        "传统文化",
        "国学",
        "古诗",
        "明朝",
        "中华",
    ),
    ("ib", "cultural_perspectives", "欧美文化视角", True, False): (
        "british",
        "britain",
        "american",
        "european",
        "europe",
        "london",
        "英国",
        "美国",
        "欧洲",
    ),
    ("ib", "learner_profile", "探究者", True, False): ("探索", "好奇", "奥秘", "追查", "探究", "研究"),
    ("ib", "learner_profile", "勤于思考", True, False): ("逻辑", "思考", "认知", "决策", "智斗", "算法"),
    ("ib", "learner_profile", "懂得关爱", True, False): ("善意", "温暖", "分享", "生命", "关爱", "互助"),
    ("ib", "learner_profile", "胸襟开阔", True, False): ("多元文化", "接纳", "跨文化", "包容"),
    ("ib", "learner_profile", "敢于尝试", True, False): ("历险", "求生", "冒险", "创业", "挑战"),
    ("ib", "learner_profile", "坚持原则", True, False): ("伦理", "平权", "正义", "极度求真", "原则", "ethics"),
    ("ib", "learner_profile", "及时反思", True, False): ("习惯", "自省", "反思", "复利"),
    # --- 维度三：文献形态 ---
    ("format_info", "book_format", "图像小说/漫画", True, False): (
        "图像小说",
        "漫画",
        "graphic novel",
        "comic",
        "comics",
        "manga",
    ),
    # --- 维度四：二级标准体裁（受控）+ 细粒度探究微主题（开放） ---
    ("subjects", "genres", "奇幻魔法", True, False): (
        "魔法",
        "巫师",
        "霍格沃茨",
        "奇幻",
        "魔咒",
        "fantasy",
        "magic",
        "wizard",
    ),
    ("subjects", "genres", "硬核科幻", True, False): (
        "科幻",
        "外星",
        "三体",
        "火星",
        "宇航员",
        "光年",
        "太空",
        "飞船",
        "sci-fi",
        "science fiction",
    ),
    ("subjects", "genres", "反乌托邦", True, False): (
        "反乌托邦",
        "极权",
        "乌托邦",
        "dystopia",
        "dystopian",
        "brave new world",
    ),
    ("subjects", "genres", "太空歌剧", True, False): ("银河帝国", "基地", "沙丘", "星际航行", "星际文明"),
    ("subjects", "genres", "推理悬疑", True, False): (
        "推理",
        "悬疑",
        "密室",
        "凶案",
        "刑警",
        "真相",
        "嫌疑人",
        "侦探",
        "mystery",
        "detective",
    ),
    ("subjects", "genres", "校园与成长", True, False): ("校园", "转学", "同学", "学校", "青春", "班级"),
    ("subjects", "genres", "动物小说", True, False): ("小猪", "蜘蛛", "动物", "毛毛虫"),
    ("subjects", "genres", "幽默搞笑", True, False): ("搞笑", "幽默", "爆笑", "小屁孩", "风趣", "humor", "funny"),
    ("subjects", "genres", "现实与经典文学", True, False): (
        "魔幻现实主义",
        "时代洪流",
        "活着",
        "百年孤独",
        "文学",
        "经典",
        "作品选",
        "literature",
        "classic",
    ),
    ("subjects", "genres", "工程与编程", True, False): (
        "编程",
        "代码",
        "python",
        "软件工程",
        "重构",
        "分布式",
        "数据库",
        "机械",
        "工程",
        "engineering",
        "programming",
        "coding",
        "computer",
        "machines",
        "robotics",
    ),
    ("subjects", "genres", "生命科学", True, False): (
        "生物",
        "植物",
        "海洋生态",
        "演化",
        "毛毛虫",
        "昆虫",
        "biology",
        "ecology",
        "evolution",
    ),
    ("subjects", "genres", "天文地理", True, False): (
        "宇宙",
        "航天",
        "星球",
        "恐龙谷",
        "地理",
        "风物",
        "astronomy",
        "geography",
    ),
    ("subjects", "genres", "历史人文", True, False): (
        "历史",
        "明朝",
        "智人",
        "万历",
        "革命",
        "文明",
        "政治",
        "history",
        "politics",
        "political",
        "civilization",
    ),
    ("subjects", "genres", "人物传记", True, False): (
        "传记",
        "生平",
        "人生轨迹",
        "女性科学家",
        "biography",
        "memoir",
    ),
    ("subjects", "genres", "艺术审美", True, False): (
        "艺术",
        "美术",
        "绘画",
        "美学",
        "comic art",
        "art",
        "painting",
        "drawing",
    ),
    ("subjects", "genres", "哲学思辨", True, False): (
        "哲学",
        "伦理",
        "伦理学",
        "思辨",
        "道德",
        "philosophy",
        "ethics",
        "moral",
    ),
    ("subjects", "genres", "心理与社交", True, False): (
        "心理学",
        "认知偏差",
        "行为心理学",
        "情绪",
        "习惯",
        "psychology",
    ),
    ("subjects", "genres", "商业与管理", True, False): (
        "商业",
        "投资",
        "创业",
        "管理",
        "基金",
        "经济学",
        "economics",
        "economy",
        "business",
        "finance",
    ),
    # 开放细粒度微主题（非受控，支撑精准课题检索与语义召回）
    ("subjects", "micro_topics", "Python", False, False): (
        "python",
        "pythonic",
        "装饰器",
        "迭代器",
        "生成器",
    ),
    ("subjects", "micro_topics", "人工智能", False, False): (
        "人工智能",
        "机器学习",
        "深度学习",
        "神经网络",
        "感知机",
        "反向传播",
        "卷积",
        "大模型",
        "transformer",
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "neural network",
        "smarter machines",
    ),
    ("subjects", "micro_topics", "人工智能伦理", False, False): ("算法偏见", "科技伦理", "人工智能伦理", "ai伦理"),
    ("subjects", "micro_topics", "软件工程", False, False): (
        "软件工程",
        "可维护",
        "重构",
        "单元测试",
        "敏捷",
        "整洁",
    ),
    ("subjects", "micro_topics", "分布式系统", False, False): (
        "分布式",
        "复制",
        "分区",
        "共识",
        "流处理",
        "存储引擎",
    ),
    ("subjects", "micro_topics", "架构", False, False): ("架构", "系统设计", "高并发", "微服务"),
    ("subjects", "micro_topics", "海洋生态与塑料污染", False, False): ("海洋生态", "塑料污染", "塑料瓶", "微塑料"),
    ("subjects", "micro_topics", "女性科学家", False, False): ("女性科学家", "非裔女数学家", "隐藏人物"),
    ("subjects", "micro_topics", "转学与新环境适应", False, False): ("转学", "新学校", "新环境适应"),
    ("subjects", "micro_topics", "火星探索与太空求生", False, False): ("火星", "种土豆", "宇航员"),
    # --- 维度五：阅读体验与情绪基调 ---
    ("experience", "moods", "轻松爆笑", True, False): ("爆笑", "搞笑", "幽默", "风趣", "滑稽"),
    ("experience", "moods", "温暖治愈", True, False): ("温暖", "治愈", "善意", "温情", "分享"),
    ("experience", "moods", "紧张刺激", True, False): ("历险", "求生", "危机", "惊险", "密室"),
    ("experience", "moods", "深沉思辨", True, False): ("剖析", "认知偏差", "博弈", "制度停滞", "哲学", "宿命"),
    ("experience", "moods", "感人催泪", True, False): ("催泪", "离世", "坚韧地活着", "生命赞歌"),
    ("experience", "moods", "悬疑烧脑", True, False): ("逻辑盲点", "巅峰智斗", "悬疑", "谜团"),
    ("experience", "pacing_styles", "快节奏强情节", True, False): ("历险", "闯关", "求生", "追查", "危机"),
    ("experience", "pacing_styles", "日记/书信体", True, False): ("日记", "书信", "手记"),
    ("experience", "pacing_styles", "多视角叙事", True, False): ("多视角", "不同人物视角"),
    ("experience", "pacing_styles", "视觉图像叙事", True, False): ("漫画", "图像小说", "绘本", "图解"),
    ("experience", "pacing_styles", "逻辑推演与论证", True, False): ("剖析", "原理", "系统讲解", "实证", "规律"),
    # --- 维度六：校本场景与荣誉奖项 ---
    ("operations", "scenarios", "SEL社交情感支持", True, False): (
        "情绪管理",
        "同伴接纳",
        "外貌差异",
        "创伤疗愈",
        "霸凌",
        "心理支持",
        "社交情感",
    ),
    ("operations", "scenarios", "大声朗读(Read-Aloud)", True, False): ("共读", "大声朗读", "绘本", "晨会故事"),
    ("operations", "scenarios", "Hi-Lo(高兴趣低难度)", True, False): ("高兴趣低难度", "hi-lo", "易读英文"),
    ("operations", "scenarios", "UOI探究核心书目", True, False): ("探究单元", "跨学科探究", "图解百科", "uoi"),
}


class BookTagger:
    """IB K-12 书籍多维标签管理、受控词表校验与自动冷启动打标引擎。"""

    def __init__(
        self,
        structured_rules: dict[RuleKey, tuple[str, ...]] | None = None,
        synonyms: dict[str, str] | None = None,
    ) -> None:
        self.structured_rules: dict[RuleKey, tuple[str, ...]] = dict(
            structured_rules or STRUCTURED_TAG_RULES
        )
        self.synonyms: dict[str, str] = {
            k.strip().lower(): v for k, v in (synonyms or DEFAULT_TAG_SYNONYMS).items()
        }

    def normalize_tag(self, raw_tag: str) -> str:
        """清洗并归一化单个标签（去空白 + 中英双语同义词映射）。"""
        cleaned = " ".join(raw_tag.strip().split())
        if not cleaned:
            return ""
        interest = normalize_interest_level(cleaned)
        if interest is not None and cleaned.upper() in ("KG", "G1-G2", "G3-G5", "G6-G8", "G9-G10", "G11-G12"):
            return interest
        return self.synonyms.get(cleaned.lower(), cleaned)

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

    def route_tag_to_dimension(self, book: Book, tag: str) -> tuple[str, str, bool]:
        """将单个规范标签路由并同步写入对应的六维结构化槽位，返回 (dimension, subdimension, is_controlled)。"""
        norm = self.normalize_tag(tag)
        if not norm:
            return ("subjects", "micro_topics", False)

        def _append_unique(target: list[str], value: str) -> None:
            if all(existing.lower() != value.lower() for existing in target):
                target.append(value)

        if norm in CONTENT_ADVISORY_LEVELS:
            book.readability.content_advisory = norm
            return ("readability", "content_advisory", True)
        if norm in INTEREST_LEVELS:
            _append_unique(book.readability.interest_levels, norm)
            return ("readability", "interest_levels", True)
        if norm in PYP_TRANSDISCIPLINARY_THEMES:
            _append_unique(book.ib.pyp_themes, norm)
            return ("ib", "pyp_themes", True)
        if norm in PYP_SPECIFIED_CONCEPTS:
            _append_unique(book.ib.pyp_concepts, norm)
            return ("ib", "pyp_concepts", True)
        if norm in MYP_GLOBAL_CONTEXTS:
            _append_unique(book.ib.myp_global_contexts, norm)
            return ("ib", "myp_global_contexts", True)
        if norm in MYP_PROJECT_SUPPORTS:
            _append_unique(book.ib.myp_projects, norm)
            return ("ib", "myp_projects", True)
        if norm in DP_SUBJECTS:
            _append_unique(book.ib.dp_subjects, norm)
            return ("ib", "dp_subjects", True)
        if norm in TOK_CONNECTIONS:
            _append_unique(book.ib.tok_connections, norm)
            return ("ib", "tok_connections", True)
        if norm in EE_DEPTH_LEVELS:
            book.ib.ee_depth = norm
            return ("ib", "ee_depth", True)
        if norm in DP_LANG_A_ATTRIBUTES:
            _append_unique(book.ib.dp_lang_a, norm)
            return ("ib", "dp_lang_a", True)
        if norm in IB_LEARNER_PROFILE:
            _append_unique(book.ib.learner_profile, norm)
            return ("ib", "learner_profile", True)
        if norm in ATL_SKILLS:
            _append_unique(book.ib.atl_skills, norm)
            return ("ib", "atl_skills", True)
        if norm in CULTURAL_PERSPECTIVES:
            _append_unique(book.ib.cultural_perspectives, norm)
            return ("ib", "cultural_perspectives", True)
        if norm in BOOK_FORMATS:
            book.format_info.book_format = norm
            return ("format_info", "book_format", True)
        if norm in ALL_GENRES:
            _append_unique(book.subjects.genres, norm)
            if book.subjects.fiction_type is None:
                book.subjects.fiction_type = (
                    "虚构" if norm in FICTION_GENRES else "非虚构"
                )
            return ("subjects", "genres", True)
        if norm in ("虚构", "非虚构"):
            book.subjects.fiction_type = norm
            return ("subjects", "fiction_type", True)
        if norm in MOODS:
            _append_unique(book.experience.moods, norm)
            return ("experience", "moods", True)
        if norm in PACING_STYLES:
            _append_unique(book.experience.pacing_styles, norm)
            return ("experience", "pacing_styles", True)
        if norm in PROTAGONIST_TYPES:
            _append_unique(book.experience.protagonist_types, norm)
            return ("experience", "protagonist_types", True)
        if norm in SCENARIO_TAGS:
            _append_unique(book.operations.scenarios, norm)
            return ("operations", "scenarios", True)
        if norm in AWARD_TAGS:
            _append_unique(book.operations.awards, norm)
            return ("operations", "awards", True)
        if norm == "沧海遗珠" or "书单" in norm or "推荐" in norm:
            _append_unique(book.operations.campus_tags, norm)
            return ("operations", "campus_tags", False)

        _append_unique(book.subjects.micro_topics, norm)
        return ("subjects", "micro_topics", False)

    def add_tags(self, book: Book, tags: Iterable[str]) -> list[str]:
        """手动为书籍追加标签（自动归一化、去重并路由到六维结构化槽位）。"""
        normalized = self.normalize_tags(tags)
        book.tags = self.normalize_tags([*book.tags, *normalized])
        for tag in normalized:
            self.route_tag_to_dimension(book, tag)
        return book.tags

    def remove_tags(self, book: Book, tags: Iterable[str]) -> list[str]:
        """从书籍移除指定标签（同时清理扁平标签与六维结构化列表中的对应项）。"""
        to_remove = {self.normalize_tag(t).lower() for t in tags if t.strip()}
        book.tags = [
            t for t in book.tags if self.normalize_tag(t).lower() not in to_remove
        ]
        for list_field in (
            book.readability.interest_levels,
            book.ib.pyp_themes,
            book.ib.pyp_concepts,
            book.ib.myp_global_contexts,
            book.ib.myp_projects,
            book.ib.dp_subjects,
            book.ib.tok_connections,
            book.ib.dp_lang_a,
            book.ib.learner_profile,
            book.ib.atl_skills,
            book.ib.cultural_perspectives,
            book.subjects.genres,
            book.subjects.micro_topics,
            book.experience.moods,
            book.experience.pacing_styles,
            book.experience.protagonist_types,
            book.operations.scenarios,
            book.operations.awards,
            book.operations.campus_tags,
        ):
            list_field[:] = [
                x for x in list_field if self.normalize_tag(x).lower() not in to_remove
            ]
        return book.tags

    def set_tags(self, book: Book, tags: Iterable[str]) -> list[str]:
        """覆盖设置书籍的通用标签列表并同步到对应维度。"""
        book.tags = self.normalize_tags(tags)
        for tag in book.tags:
            self.route_tag_to_dimension(book, tag)
        return book.tags

    def validate_book_controlled_tags(self, book: Book) -> list[str]:
        """校验书籍所有受控枚举字段是否严格落在受控词表内，返回违规描述列表。"""
        errors: list[str] = []

        def _check_many(field_name: str, values: Iterable[str]) -> None:
            allowed = set(CONTROLLED_VOCABULARIES[field_name])
            for v in values:
                if v not in allowed:
                    errors.append(f"{field_name} 包含非受控词表项: '{v}'")

        def _check_one(field_name: str, value: str | None) -> None:
            if value is None:
                return
            if value not in CONTROLLED_VOCABULARIES[field_name]:
                errors.append(f"{field_name} 取值不在受控词表内: '{value}'")

        _check_many("interest_levels", book.readability.interest_levels)
        _check_one("cefr", book.readability.cefr)
        _check_one("zh_level", book.readability.zh_level)
        _check_one("content_advisory", book.readability.content_advisory)
        if book.readability.lexile and parse_lexile(book.readability.lexile) is None:
            errors.append(f"lexile 格式无效: '{book.readability.lexile}'")

        _check_many("pyp_themes", book.ib.pyp_themes)
        _check_many("pyp_concepts", book.ib.pyp_concepts)
        _check_many("myp_global_contexts", book.ib.myp_global_contexts)
        _check_many("myp_projects", book.ib.myp_projects)
        _check_many("dp_subjects", book.ib.dp_subjects)
        _check_many("tok_connections", book.ib.tok_connections)
        _check_one("ee_depth", book.ib.ee_depth)
        _check_many("dp_lang_a", book.ib.dp_lang_a)
        _check_many("learner_profile", book.ib.learner_profile)
        _check_many("atl_skills", book.ib.atl_skills)
        _check_many("cultural_perspectives", book.ib.cultural_perspectives)

        _check_one("language", book.language)
        _check_one("edition_type", book.format_info.edition_type)
        _check_one("book_format", book.format_info.book_format)
        _check_one("length_bucket", book.format_info.length_bucket)
        _check_one("illustration_ratio", book.format_info.illustration_ratio)

        _check_one("fiction_type", book.subjects.fiction_type)
        _check_many("genres", book.subjects.genres)
        _check_many("moods", book.experience.moods)
        _check_many("pacing_styles", book.experience.pacing_styles)
        _check_many("protagonist_types", book.experience.protagonist_types)
        _check_many("scenarios", book.operations.scenarios)
        _check_many("awards", book.operations.awards)

        return errors

    def suggest_tags(
        self,
        book: Book,
        corpus: list[Book] | None = None,
        max_tags: int = 8,
        min_score: float = 0.25,
        exclude_existing: bool = False,
    ) -> list[TagSuggestion]:
        """为书籍自动推断多维候选标签（冷启动规则 + 外部元数据信号 + 语料近邻迁移）。"""
        title_lower = book.title.lower()
        desc_lower = book.description.lower()

        scored: dict[str, tuple[float, str, str, bool, bool, list[str]]] = {}

        def _accumulate(
            dimension: str,
            subdimension: str,
            tag: str,
            delta: float,
            is_controlled: bool,
            needs_review: bool,
            evidence: Iterable[str],
        ) -> None:
            prev = scored.get(tag)
            if prev is None:
                scored[tag] = (
                    min(1.0, delta),
                    dimension,
                    subdimension,
                    is_controlled,
                    needs_review,
                    list(evidence),
                )
            else:
                old_score, dim, sub, ctrl, rev, hits = prev
                scored[tag] = (
                    min(1.0, old_score + delta),
                    dim,
                    sub,
                    ctrl,
                    rev or needs_review,
                    [*hits, *evidence],
                )

        # 1) 外部元数据硬信号推断（蓝思前缀、页数、零借阅沧海遗珠）
        lex_info = parse_lexile(book.readability.lexile)
        if lex_info:
            if lex_info.prefix == "HL":
                _accumulate(
                    "operations",
                    "scenarios",
                    "Hi-Lo(高兴趣低难度)",
                    1.0,
                    True,
                    False,
                    [f"蓝思前缀:{lex_info.raw}"],
                )
                _accumulate(
                    "operations",
                    "scenarios",
                    "EAL分级阅读",
                    0.90,
                    True,
                    False,
                    [f"蓝思前缀:{lex_info.raw}"],
                )
            elif lex_info.prefix == "AD":
                _accumulate(
                    "operations",
                    "scenarios",
                    "大声朗读(Read-Aloud)",
                    1.0,
                    True,
                    False,
                    [f"蓝思前缀:{lex_info.raw}"],
                )
            elif lex_info.prefix == "GN":
                _accumulate(
                    "format_info",
                    "book_format",
                    "图像小说/漫画",
                    1.0,
                    True,
                    False,
                    [f"蓝思前缀:{lex_info.raw}"],
                )

        # 2) 六维关键词规则打分（纯 ASCII 关键词使用词边界匹配，避免子串误报）
        for (dim, sub, tag, is_ctrl, review), keywords in self.structured_rules.items():
            raw_pts = 0.0
            hits: list[str] = []
            for kw in keywords:
                kw_l = kw.lower()
                in_title = self._keyword_matches(kw_l, title_lower)
                in_desc = self._keyword_matches(kw_l, desc_lower)
                if in_title or in_desc:
                    hits.append(kw)
                    if in_title:
                        raw_pts += 1.0
                    if in_desc:
                        raw_pts += 0.55
            if raw_pts > 0.0:
                conf = min(1.0, raw_pts / 1.4)
                _accumulate(dim, sub, tag, conf, is_ctrl, review, hits)

        # 3) 语料库多维近邻标签迁移（kNN Tag Propagation）
        if corpus:
            labeled_others = [
                b for b in corpus if b.id != book.id and (b.tags or b.subjects.genres)
            ]
            if labeled_others:
                knn_scores = self._knn_tag_scores(book, labeled_others)
                for (dim, sub, tag, is_ctrl), knn_score in knn_scores.items():
                    if dim == "readability" and sub == "content_advisory":
                        continue
                    _accumulate(
                        dim,
                        sub,
                        tag,
                        knn_score * 0.60,
                        is_ctrl,
                        False,
                        ["相似馆藏迁移"],
                    )

        existing_keys = {
            t.lower() for t in book.all_tags(include_metadata_badges=True)
        }
        suggestions: list[TagSuggestion] = []
        for tag, (score, dim, sub, is_ctrl, review, hits) in scored.items():
            if score < min_score:
                continue
            if exclude_existing and tag.lower() in existing_keys:
                continue
            suggestions.append(
                TagSuggestion(
                    tag=tag,
                    score=round(min(1.0, score), 4),
                    matched_keywords=tuple(dict.fromkeys(hits)),
                    dimension=dim,
                    subdimension=sub,
                    is_controlled=is_ctrl,
                    needs_review=review,
                )
            )

        suggestions.sort(
            key=lambda s: (
                0 if s.subdimension == "content_advisory" else 1,
                -s.score,
                s.dimension,
                s.tag,
            )
        )

        # 多维均衡截断：优先保障安全护栏与各活跃维度的代表性首推标签不因单一维度扎堆而被挤出
        selected: list[TagSuggestion] = []
        selected_tags: set[str] = set()

        for s in suggestions:
            if s.subdimension == "content_advisory" and len(selected) < max_tags:
                selected.append(s)
                selected_tags.add(s.tag)

        seen_dims: set[str] = {s.dimension for s in selected}
        for s in suggestions:
            if len(selected) >= max_tags:
                break
            if s.tag in selected_tags:
                continue
            if s.dimension not in seen_dims:
                selected.append(s)
                selected_tags.add(s.tag)
                seen_dims.add(s.dimension)

        for s in suggestions:
            if len(selected) >= max_tags:
                break
            if s.tag not in selected_tags:
                selected.append(s)
                selected_tags.add(s.tag)

        selected.sort(key=lambda s: (-s.score, s.dimension, s.tag))
        return selected

    def auto_tag_book(
        self,
        book: Book,
        corpus: list[Book] | None = None,
        max_tags: int = 8,
        min_score: float = 0.25,
        overwrite: bool = False,
    ) -> list[TagSuggestion]:
        """自动推断多维标签并写回 `book` 的六维槽位与通用标签列表。"""
        if book.format_info.page_count and not book.format_info.length_bucket:
            book.format_info.length_bucket = derive_length_bucket(
                book.format_info.page_count
            )

        suggestions = self.suggest_tags(
            book=book,
            corpus=corpus,
            max_tags=max_tags,
            min_score=min_score,
            exclude_existing=not overwrite,
        )

        if overwrite:
            book.tags = []
            book.subjects.genres = []
            book.subjects.micro_topics = []
            book.ib.pyp_themes = []
            book.ib.pyp_concepts = []
            book.ib.myp_global_contexts = []
            book.ib.dp_subjects = []
            book.ib.tok_connections = []
            book.ib.learner_profile = []
            book.experience.moods = []
            book.experience.pacing_styles = []
            book.operations.scenarios = []

        summary_tags: list[str] = []
        for s in suggestions:
            if s.subdimension == "content_advisory":
                cur_sev = CONTENT_ADVISORY_SEVERITY.get(
                    book.readability.content_advisory, 0
                )
                new_sev = CONTENT_ADVISORY_SEVERITY.get(s.tag, 0)
                if overwrite or new_sev > cur_sev:
                    book.readability.content_advisory = s.tag
            else:
                self.route_tag_to_dimension(book, s.tag)
                if s.dimension in ("subjects", "ib", "experience", "operations"):
                    summary_tags.append(s.tag)

        if summary_tags:
            book.tags = self.normalize_tags([*book.tags, *summary_tags])
        return suggestions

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
        """按 IB K-12 六大核心维度分别统计标签覆盖情况。"""
        dim_counters: dict[str, Counter[str]] = {
            "readability": Counter(),
            "ib": Counter(),
            "format_info": Counter(),
            "subjects": Counter(),
            "experience": Counter(),
            "operations": Counter(),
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
        """通过文本 TF-IDF 余弦相似度，从最相近的已标注书籍迁移结构化标签权重。"""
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
                ),
                *(("ib", "pyp_themes", t, True) for t in neighbor.ib.pyp_themes),
                *(
                    ("ib", "myp_global_contexts", c, True)
                    for c in neighbor.ib.myp_global_contexts
                ),
                *(("ib", "dp_subjects", d, True) for d in neighbor.ib.dp_subjects),
                *(
                    ("ib", "learner_profile", lp, True)
                    for lp in neighbor.ib.learner_profile
                ),
                *(("experience", "moods", m, True) for m in neighbor.experience.moods),
            ]
            # 兼容仅有扁平 tags 的旧数据
            for raw_t in neighbor.tags:
                norm_t = self.normalize_tag(raw_t)
                if norm_t in ALL_GENRES:
                    entries.append(("subjects", "genres", norm_t, True))
                elif norm_t:
                    entries.append(("subjects", "micro_topics", norm_t, False))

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
