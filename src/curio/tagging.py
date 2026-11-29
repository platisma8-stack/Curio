"""IB K-12 多维图书打标签引擎：受控词表校验、双语同义词归一化、六维规则推断与近邻标签迁移。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import re
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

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
    TAG_SYNONYMS,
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


# 声明式六维槽位表：(dimension, subdimension, vocab_key, is_scalar)
# 单一真相来源：统一驱动标签路由、受控校验、移除/覆盖与 LLM 结构化输出映射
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
    ("readability", "cefr", "cefr", True),
    ("readability", "zh_level", "zh_level", True),
    ("format_info", "edition_type", "edition_type", True),
    ("format_info", "length_bucket", "length_bucket", True),
    ("format_info", "illustration_ratio", "illustration_ratio", True),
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

TAGGABLE_CONTROLLED_TAGS: tuple[str, ...] = tuple(
    tag for tag in _TAG_ROUTING if tag not in CONTENT_ADVISORY_LEVELS
)

_LLM_PROMPT_GROUPS: tuple[tuple[str, str], ...] = (
    ("心智适读学段", "interest_levels"),
    ("PYP超学科主题", "pyp_themes"),
    ("PYP重要概念", "pyp_concepts"),
    ("MYP全球背景", "myp_global_contexts"),
    ("MYP项目支持", "myp_projects"),
    ("DP学科", "dp_subjects"),
    ("TOK关联", "tok_connections"),
    ("EE文献深度", "ee_depth"),
    ("DP文学属性", "dp_lang_a"),
    ("IB学习者目标", "learner_profile"),
    ("ATL技能", "atl_skills"),
    ("多元文化视角", "cultural_perspectives"),
    ("载体形态", "book_format"),
    ("虚构/非虚构", "fiction_type"),
    ("标准体裁", "genres"),
    ("情绪氛围", "moods"),
    ("叙事节奏与风格", "pacing_styles"),
    ("主角特征", "protagonist_types"),
    ("校本功能场景", "scenarios"),
    ("奖项荣誉", "awards"),
)


class ControlledTag(BaseModel):
    """受控词表标签（由 JSON Schema 枚举强约束）及原文依据。"""

    tag: Literal[*TAGGABLE_CONTROLLED_TAGS]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(description="简介中直接支持该标签的原文片段")


class OpenTopic(BaseModel):
    """开放细粒度探究微主题（2-8字）及原文依据。"""

    tag: str = Field(description="细粒度探究微主题，2-8字")
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(description="简介中直接支持该主题的原文片段")


class BookTagOutput(BaseModel):
    """LLM 结构化六维图书打标输出（方案三：受控枚举 + 开放微主题 + 安全分级 + 拒答）。"""

    insufficient_context: bool = Field(
        default=False,
        description="若简介过短或仅为营销宣传语、缺乏实质内容则设为 true",
    )
    content_advisory: Literal[*CONTENT_ADVISORY_LEVELS] = Field(
        default="全龄安全",
        description="K-12 内容敏感度护栏分级（宁严勿松）",
    )
    advisory_evidence: str = Field(
        default="",
        description="非全龄安全时必须给出简介中的原文依据",
    )
    controlled_tags: list[ControlledTag] = Field(default_factory=list)
    micro_topics: list[OpenTopic] = Field(default_factory=list)


def _build_tagging_instructions() -> str:
    vocab_lines = "\n".join(
        f"- {label}：{'、'.join(CONTROLLED_VOCABULARIES[key])}"
        for label, key in _LLM_PROMPT_GROUPS
    )
    return (
        "你是 Curio（奇阅）IB K-12 双语图书馆的图书多维打标专家。请仅根据提供的书籍元数据与简介完成结构化打标：\n"
        "1. controlled_tags 必须严格从以下受控词表中选择，严禁造词；优先覆盖适读学段、题材、IB课程、阅读体验等活跃维度。\n"
        "2. micro_topics 输出 1~3 个 2~8 字的开放细粒度探究微主题（如「海洋微塑料」「算法偏见」）。\n"
        "3. 每个标签必须附带 0~1 的 confidence 与简介原文依据 evidence；无依据不得臆测。\n"
        "4. 若简介过短或仅为营销赞誉、缺乏实质情节/主题信息，设 insufficient_context=true 并留空标签列表。\n"
        "5. content_advisory 独立执行 K-12 安全审查（全龄安全 / 轻度冲突 / 高年级慎读，宁严勿松），非全龄安全必须填写 advisory_evidence。\n\n"
        f"受控词表：\n{vocab_lines}"
    )


def _build_book_prompt(book: Book) -> str:
    lines = [
        f"书名：{book.title}",
        f"作者：{book.author}",
        f"语种：{book.language}",
    ]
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
    """创建基于 Pydantic AI 结构化输出的六维图书打标 Agent（方案三）。"""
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
        model_settings=model_settings,
    )
    return agent, model_label


def _append_unique(target: list[str], value: str) -> None:
    if all(existing.lower() != value.lower() for existing in target):
        target.append(value)


class BookTagger:
    """IB K-12 书籍多维标签管理、受控词表校验与自动打标引擎（支持 LLM 结构化输出与离线规则兜底）。"""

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
            k.strip().lower(): v for k, v in (synonyms or DEFAULT_TAG_SYNONYMS).items()
        }
        self._agent: Agent[None, BookTagOutput] | None = None
        self.model_name: str | None = None
        if model is not None and (
            isinstance(model, Model) or resolve_harness_model(model)[2]
        ):
            self._agent, self.model_name = create_book_tagging_agent(
                model, reasoning_effort=reasoning_effort
            )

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
        for dim, sub in _LIST_SLOTS:
            list_field = getattr(getattr(book, dim), sub)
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

    def suggest_tags(
        self,
        book: Book,
        corpus: list[Book] | None = None,
        max_tags: int = 8,
        min_score: float = 0.25,
        exclude_existing: bool = False,
    ) -> list[TagSuggestion]:
        """为书籍自动推断多维候选标签：配置 LLM 时使用结构化输出（方案三），否则使用规则与近邻迁移。"""
        raw: list[TagSuggestion] = self._lexile_suggestions(book)
        if self._agent is not None:
            raw.extend(self._llm_suggestions(book, min_score))
        else:
            raw.extend(self._rule_and_knn_suggestions(book, corpus))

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
        return self._select_balanced(candidates, max_tags)

    def apply_suggestions(
        self,
        book: Book,
        suggestions: Iterable[TagSuggestion],
        *,
        overwrite: bool = False,
    ) -> list[TagSuggestion]:
        """将候选标签写回 ``book`` 的六维槽位与通用标签列表。"""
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
                if s.dimension in ("subjects", "ib", "experience", "operations"):
                    summary_tags.append(s.tag)

        if summary_tags:
            book.tags = self.normalize_tags([*book.tags, *summary_tags])
        return suggestion_list

    def auto_tag_book(
        self,
        book: Book,
        corpus: list[Book] | None = None,
        max_tags: int = 8,
        min_score: float = 0.25,
        overwrite: bool = False,
    ) -> list[TagSuggestion]:
        """自动推断多维标签并写回 ``book`` 的六维槽位与通用标签列表。"""
        suggestions = self.suggest_tags(
            book=book,
            corpus=corpus,
            max_tags=max_tags,
            min_score=min_score,
            exclude_existing=not overwrite,
        )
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

    def _llm_suggestions(self, book: Book, min_score: float) -> list[TagSuggestion]:
        assert self._agent is not None
        if not book.description.strip():
            return []

        output = self._agent.run_sync(_build_book_prompt(book)).output
        if output.insufficient_context:
            return []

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
            topic = self.normalize_tag(item.tag)
            if not topic or not ev or item.confidence < min_score:
                continue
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
        return suggestions

    def _rule_and_knn_suggestions(
        self,
        book: Book,
        corpus: list[Book] | None,
    ) -> list[TagSuggestion]:
        title_lower = book.title.lower()
        desc_lower = book.description.lower()
        scored: dict[str, tuple[float, str, str, bool, bool, list[str]]] = {}

        def _add(
            dim: str,
            sub: str,
            tag: str,
            delta: float,
            is_ctrl: bool,
            review: bool,
            evidence: Iterable[str],
        ) -> None:
            prev = scored.get(tag)
            if prev is None:
                scored[tag] = (min(1.0, delta), dim, sub, is_ctrl, review, list(evidence))
            else:
                old, d, s, c, r, hits = prev
                scored[tag] = (min(1.0, old + delta), d, s, c, r or review, [*hits, *evidence])

        for (dim, sub, tag, is_ctrl, review), keywords in self.structured_rules.items():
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
                _add(dim, sub, tag, min(1.0, pts / 1.4), is_ctrl, review, hits)

        if corpus:
            labeled = [
                b for b in corpus if b.id != book.id and (b.tags or b.subjects.genres)
            ]
            if labeled:
                for (dim, sub, tag, is_ctrl), knn_score in self._knn_tag_scores(
                    book, labeled
                ).items():
                    if dim == "readability" and sub == "content_advisory":
                        continue
                    _add(dim, sub, tag, knn_score * 0.60, is_ctrl, False, ["相似馆藏迁移"])

        return [
            TagSuggestion(
                tag=tag,
                score=round(min(1.0, score), 4),
                matched_keywords=tuple(dict.fromkeys(hits)),
                dimension=dim,
                subdimension=sub,
                is_controlled=is_ctrl,
                needs_review=review,
            )
            for tag, (score, dim, sub, is_ctrl, review, hits) in scored.items()
        ]

    @staticmethod
    def _select_balanced(
        suggestions: list[TagSuggestion],
        max_tags: int,
    ) -> list[TagSuggestion]:
        suggestions.sort(
            key=lambda s: (
                0 if s.subdimension == "content_advisory" else 1,
                -s.score,
                s.dimension,
                s.tag,
            )
        )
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
            if s.tag not in selected_tags and s.dimension not in seen_dims:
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
