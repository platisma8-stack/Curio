# Curio（奇阅）

## 1. 程序如何通过简介打标

Curio 通过「**线上提取真实简介 → 基于简介结构化打标 → 均衡筛选回写**」三步完成图书打标：

1. **编目清洗与线上简介提取**
   - 自动清洗书目中的 ISBN、主副书名与作者（去除装帧备注、国籍前缀、生卒年、西文姓氏倒置等）。
   - 由 `pydantic-ai` + `pydantic-ai-harness` 驱动，遵循「**ISBN 精确查询优先 → 书名+作者模糊兜底**」的多源瀑布流检索真实简介：中文书优先豆瓣 ISBN、百度百科，外文书覆盖 Google Books、Apple Books、Internet Archive、Open Library 与 Wikipedia。
   - 内置 `OutputGuardrail` 防幻觉护栏：强制要求简介来自真实线上工具调用、满足最小有效长度，并在模糊检索时校验书名重合度，禁止凭空编造。
2. **基于简介的正交主题打标**
   - **配置了外部大模型时（LLM 结构化输出 + `OutputGuardrail`）**：将书名、作者、语种、蓝思/页数、馆藏分类号参考（仅作消歧提示，不预先占坑）及提取到的简介送入 Pydantic AI Agent，按固定 JSON Schema 输出：
     - **双语简介**：Excel 批处理时，在同一次打标请求中仅依据原始简介生成内容一致的简体中文和英文简介，标签依据仍引用原文；
     - **核心受控主题/体裁**：严格从简洁正交的中英双语原子词表（不含“与”拼接词）中选择核心标签，禁止造词；
     - **开放主题词**：可选提炼 **0~2 个（宁缺毋滥）**可跨书复用的简洁名词性主题词（中文 2~6 字 / 英文 1~3 词），通过 Schema 校验与 `OutputGuardrail` 强拦截含“与”拼接词、标点问句、局部剧情细节、空泛抽象词，以及与已有标签意思相似或带有相同字段的冲突项；
     - **安全分级护栏**：独立判定 `全龄安全` / `轻度冲突` / `高年级慎读`（非全龄安全自动标记需馆员人工复核），不混入关键词标签列；
     - **适合阅读年级**：根据简介主题深度与语言难度判断 `G6`–`G12`（多年级以逗号分隔，如 `G6,G7,G8`）；
     - **依据与拒答约束**：每个标签必须附带置信度与简介原文依据；若简介过短或仅为营销宣传语、缺乏实质内容，则触发拒答（`insufficient_context=true`）留空标签与适合阅读年级。
   - **未配置外部大模型时（离线兜底）**：通过内置路由器提取线上简介，再结合分类号与正交关键词规则从简介中推断标签及适合阅读年级。
3. **拆分去重、批量收敛与回写**
   - 输出前自动拆分含“与”拼接词，对意思相似（如 `经济`/`商业`/`管理`）或带有相同字段（如 `数学`/`数学思维`、`政治`/`英国政治`、`人工智能`/`人工智能风险`）的标签仅保留最简洁的 1 个，并过滤批量低置信孤立开放词，严格限制**每本书最多 5 个标签**，将中英文简介、标签与适合阅读年级分列写入目标 Excel（可选通过 `--include-ib-mapping` 输出独立的按学段互斥 `IB课程映射` 列，不污染关键词标签）。

---

## 2. `.env` 的内容

在项目根目录创建 `.env` 文件（CLI 启动时会自动加载，无需手动 `export`）：

```env
# OpenAI 或兼容接口配置（用于驱动线上简介检索与 LLM 结构化打标）
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_API_KEY=your_openai_api_key

# 指定打标与检索使用的模型及推理强度（可选：none/minimal/low/medium/high/xhigh/max）
CURIO_AGENT_MODEL=openai:gpt-6.1-terra
CURIO_REASONING_EFFORT=high

# Google Books API Key（可选，用于提高 Google Books 检索配额）
GOOGLEBOOK_API_KEY=your_google_books_api_key

# 可选：自定义模型单价（USD / 百万 tokens），用于覆盖或补充内置定价表计算每次运行成本
# CURIO_INPUT_PRICE_PER_MTOK=1.0
# CURIO_OUTPUT_PRICE_PER_MTOK=5.0
# CURIO_CACHE_READ_PRICE_PER_MTOK=0.25
```

> 说明：
> - 若使用第三方 OpenAI 兼容网关，需同时填写 `OPENAI_API_BASE`、`OPENAI_API_KEY` 与 `CURIO_AGENT_MODEL`。
> - 程序自动兼容 `OPENAI_API_BASE` → `OPENAI_BASE_URL` 以及 `GOOGLEBOOK_API_KEY` → `GOOGLE_BOOKS_API_KEY`。
> - 如不配置大模型 Key，也可仅依赖内置零配置路由器与关键词规则运行。

---

## 3. 克隆并安装项目

需要 **Python >= 3.11**。

```bash
git clone https://github.com/platisma8-stack/Curio.git
cd Curio

# 方式一：使用 uv（推荐）
uv sync

# 方式二：使用 venv + pip
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -e .
```

---

## 4. 批量处理 `data/` 中的参考 Excel

省略输入路径时，程序会自动读取 `data/` 中的原始参考 Excel（默认优先 `data/Book Data Sample.xlsx`），并输出到同目录下的 `<原文件名>_tagged.xlsx`：

默认同时处理 **4 本**，按原表顺序回写。同一书目网站的请求共享限速。如果模型接口频繁返回 `429`，可用 `--workers 2` 降低并发，或用 `--workers 1` 改回串行。重复处理同一批书时，可用 `--cache-db` 复用简介查询结果（不缓存打标结果）。

默认输出 **中文简介、英文简介、中文标签、英文标签、适合阅读年级** 五列。两列标签使用同一组筛选结果，按相同顺序排列，例如 `经济, 消费行为` 和 `Economics, Consumer Behavior`。再次处理时更新同名列；使用 `--always-append` 可改为追加新列。

双语简介需要配置大模型。线上未命中时，程序会使用表内已有的简介。使用 `--model router`、未配置大模型或模型判定信息不足时，只保留已有原文，缺少的译文留空。`--write-description` 可额外保存打标所用的原始简介，默认列名为「内容简介」。

```bash
# 默认分列输出双语简介与标签，同时导出审计日志
uv run curio tag-excel -o "data/Book Data Sample_tagged.xlsx" --audit-log "audit.json"

# 处理 40 本馆藏样本并保存简介缓存
uv run curio tag-excel "data/馆藏数据j基于分类号的抽样样本.xlsx" --workers 4 --cache-db "data/metadata.sqlite"

# 显式指定参考 Excel、模型与推理强度（覆盖 .env 配置）
uv run curio tag-excel "data/Book Data Sample.xlsx" -o "data/Book Data Sample_tagged.xlsx" --write-description --model "openai:gpt-6.1-terra" --reasoning-effort high

# 自定义标签列名与展示格式（flat / grouped / junior）
uv run curio tag-excel "data/Book Data Sample.xlsx" --tag-column "Curio中文标签" --tag-column-en "Curio英文标签" --tag-format grouped
```

> 若使用 `venv + pip` 安装并已激活虚拟环境，去掉命令前缀 `uv run` 直接运行 `curio tag-excel ...` 即可。

---

## 5. 运行单元测试

```bash
# 使用 uv
uv run python -m unittest discover -s tests -v

# 或在已激活的虚拟环境中
python -m unittest discover -s tests -v
```
