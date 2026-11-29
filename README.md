# Curio 奇阅 —— IB K-12 图书馆六维打标签与安全分级推荐系统

**Curio（奇阅）** 是一个专为 **IB（PYP / MYP / DP / CP）国际学校 K-12 双语图书馆** 构建的图书多维标签管理与推荐系统，基于 **Pydantic AI (`pydantic-ai` + `pydantic-ai-harness`)** 驱动线上公共图书数据库简介提取、防幻觉校验与六维自动打标。

针对传统排架分类（中图法 / DDC）难以支撑跨龄个性化推荐与探究教学的痛点，系统围绕 **K-12 跨龄心智保护**、**IB 概念驱动课程映射** 与 **多语种阶梯阅读习得** 构建了完整的六维标签架构与混合推荐引擎。

---

## 六大核心标签维度 (`src/curio/taxonomy.py` & `models.py`)

| 维度 | 核心子字段 | 设计目标与推荐作用 |
| :--- | :--- | :--- |
| **一、读者适读与安全分级**<br>*(Readability & Safety)* | `interest_levels` (`KG`~`G11-G12`)、`lexile`（保留 `AD`/`HL`/`GN`/`BR` 前缀）、`cefr`、`zh_level`、`content_advisory` (`全龄安全`/`轻度冲突`/`高年级慎读`) | **硬过滤护栏**：解耦“语言难度”与“心智成熟度”，对低中年级账号一票否决屏蔽高敏内容，防止低蓝思高敏书或低幼绘本跨龄错推 |
| **二、IB 课程与育人框架**<br>*(IB Curriculum)* | PYP 六大超学科主题与七大重要概念、MYP 六大全球背景与项目支持、DP 学科与 `TOK`/`EE` 文献深度/`PRL` 书单、十大学习者培养目标、ATL 技能、多元文化视角 | **课程壁垒打通**：同时服务学生自主探究、班主任品格晨会及教师 UOI / IDU / TOK / EE 备课选书 |
| **三、文献形态与阅读负荷**<br>*(Format & Effort)* | 语种与版本、载体形态（绘本/桥梁书/图像小说/纯文字小说/图鉴等）、页数与篇幅分档、图文比、`series_name` / `series_order` / `series_sequential` | **防畏难与防断档**：强剧情连贯丛书自动拦截跳册推荐，读完第 $k$ 册自动加权续推第 $k+1$ 册 |
| **四、内容题材与细粒度母题**<br>*(Subjects & Micro-topics)* | 一级分类（虚构/非虚构）、二级受控标准体裁 + 开放细粒度探究微主题（如 `海洋生态与塑料污染`、`人工智能伦理`、`女性科学家`） | **受控枚举 + 开放语义**：固定词表保障多维筛选一致，开放微主题配合 TF-IDF 向量检索承接具体探究课题 |
| **五、阅读体验与情绪基调**<br>*(Reading Experience)* | 情绪氛围（轻松爆笑/温暖治愈/深沉思辨等）、叙事节奏与风格（快节奏强情节/日记书信体/多视角等）、主角特征 | **软画像同频**：参考 StoryGraph 逻辑捕捉阅读口感，帮助不爱阅读的学生通过强情节或视觉叙事破冰 |
| **六、校本场景与动态运营**<br>*(School Operations)* | 功能场景（`大声朗读`、`SEL社交情感支持`、`Hi-Lo高兴趣低难度`、`EAL分级阅读`）、国际国内图书奖项、校本动态书单与 `沧海遗珠` | **盘活馆藏生态**：支持校本探究单元书单动态绑定，并通过 `沧海遗珠` 加权打破热门书马太效应 |

---

## 三大工程落地特性

1. **受控词表校验 + JSON Schema 导出**：固定核心枚举词表并提供双语同义词归一（如 `who we are` → `我们是谁`、`inquirers` → `探究者`、`hi-lo` → `Hi-Lo(高兴趣低难度)`），支持一键导出标准 JSON Schema 对接大模型冷启动批量打标或图书馆 LMS（Destiny / Koha）。
2. **元数据与规则融合冷启动打标 (`BookTagger`)**：结合蓝思前缀信号（`HL`/`AD`/`GN`）、页数分档、多维关键词规则与语料近邻标签迁移（kNN），并对**内容敏感度护栏**自动标注人工复核提醒。
3. **分角色视图渲染**：同一套底层标签对**低年级小学生 (`junior`)** 渲染为趣味图标徽章（如 `😂 爆笑开心`、`🚀 太空科创`），对 **DP 高中生与教师 (`academic`)** 展开完整 IB 课程、TOK/EE 深度与分级参数。

---

## 项目结构

```text
Curio/
├── pyproject.toml
├── README.md
├── data/
│   └── Book Data Sample.xlsx # 图书馆编目 Excel 参考信息表（中英文书目、ISBN、索书号与馆藏地）
├── src/
│   └── curio/
│       ├── __init__.py
│       ├── __main__.py
│       ├── taxonomy.py       # 六维受控词表、蓝思解析、安全护栏规则、角色视图与 JSON Schema
│       ├── models.py         # Book 六维模型、ReaderProfile、RecommendationFilter 等
│       ├── text_utils.py     # 中英文分词、TF-IDF 向量化与余弦相似度
│       ├── tagging.py            # 多维归一化、受控词表校验与冷启动自动打标引擎
│       ├── enrichment.py         # 编目脏数据清洗、多源公共图书数据库 Provider 与可选缓存
│       ├── harness_enrichment.py # 基于 pydantic-ai + pydantic-ai-harness 的线上简介提取 Agent 与护栏
│       ├── excel.py              # 纯 Python .xlsx 批量读取、索书号/馆藏地解析与标签/简介列回写工具
│       ├── recommender.py        # 安全护栏、i+1语言进阶、丛书续推、五域TF-IDF与协同过滤推荐
│       ├── sample_data.py        # 覆盖 KG / PYP / MYP / DP 的双语馆藏与师生画像示例
│       ├── storage.py            # JSON 持久化与多维检索仓库
│       └── cli.py                # 命令行交互工具 (curio)
└── tests/
    ├── test_curio.py              # 全面覆盖六维标签、护栏防错配、丛书续推与 CLI 的测试套件
    ├── test_excel.py              # 覆盖 .xlsx 读写保真、索书号解析与批量打标导出的测试套件
    ├── test_enrichment.py         # 覆盖编目清洗、多源瀑布流、缓存与打标集成的离线测试套件
    └── test_harness_enrichment.py # 覆盖 pydantic-ai-harness 护栏、工具预算、错误降级与打标集成测试
```

---

## 快速开始

### 1. 克隆并安装项目

```bash
git clone https://github.com/platisma8-stack/Curio.git
cd Curio
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -e .
```

### 2. 运行完整 IB K-12 场景演示

```bash
curio demo
# 若未安装到虚拟环境，也可直接以模块方式运行：
# PYTHONPATH=src python -m curio demo   (Windows PowerShell: $env:PYTHONPATH="src"; py -m curio demo)
```

### 3. 常用命令示例

```powershell
# 查看馆藏与按 IB 六大核心维度统计标签覆盖
py -m curio list
py -m curio tags --by-dimension
py -m curio readers

# 导出六维受控词表 JSON Schema（用于 AI 批量打标与 LMS 集成）
py -m curio schema --output data/tag_schema.json

# 为四年级学生生成推荐（自动启用安全护栏与低年级趣味图标视图）
py -m curio recommend --user leo_g4 --top-k 4

# 为八年级 EAL 二语学习者推荐（自动匹配 Hi-Lo 与哈利·波特第2册续推）
py -m curio recommend --user maya_g8 --top-k 4

# 教师按 PYP 超学科主题 + 沧海遗珠检索单元备课书单（专业学术视图）
py -m curio recommend --pyp-theme "共享地球" --hidden-gems --view academic

# DP 学生筛选含 TOK 关联的书目
py -m curio list --tok --grade G11 --view academic

# 录入新书并自动推断六维标签与护栏复核提示
py -m curio add-book --title "海洋微塑料追踪" --author "林海" --lexile "HL650L" --pages 160 --description "初中生合作研究海洋生态与塑料污染的科学探究故事" --auto-tag

# 通过 ISBN / 书名 / 作者在线提取书籍简介（支持 Google Books / Open Library / Wikipedia + SQLite 缓存）
py -m curio lookup --isbn "978-0-06-085052-4" --title "Brave New World" --author "Huxley, Aldous, 1894-1963."

# 录入新书时自动强制访问线上数据库获取简介、页数与出版年份后再打标
py -m curio add-book --title "Brave New World" --author "Aldous Huxley" --isbn "978-0-06-085052-4" --auto-tag

# 批量处理 data/ 中的参考 Excel（默认通过 pydantic-ai-harness 强制访问多源线上数据库提取简介后打标，可输出审计日志）
uv run curio tag-excel -o "data/Book Data Sample_tagged.xlsx" --write-description --audit-log "audit.json"

# 指定外部 LLM 模型与推理强度驱动 pydantic-ai-harness（自动加载 .env 并兼容 OPENAI_API_BASE / CURIO_AGENT_MODEL / CURIO_REASONING_EFFORT）
uv run curio tag-excel "data/Book Data Sample.xlsx" -o "data/Book Data Sample_tagged.xlsx" --write-description --model "openai:gpt-6.1-terra" --reasoning-effort high

# 单本在线查询调试（输出 Harness 模型、工具调用轨迹与可选审计日志）
uv run curio lookup --isbn "978-0-06-085052-4" --title "Brave New World" --author "Huxley, Aldous, 1894-1963." --model "openai:gpt-6.1-terra" --reasoning-effort high

# 自定义标签列名与分组视图格式（flat / grouped / junior）
py -m curio tag-excel "data/Book Data Sample.xlsx" --tag-column "Curio标签" --tag-format grouped
```

### 4. 运行单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。

