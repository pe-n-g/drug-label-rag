# 药品说明书证据问答助手（drug-label-rag）

> **《基于 RAG 的药品说明书证据问答与风险分级系统设计与实现》**
> 长沙理工大学《人工智能高级》课程大作业 · 大数据 2502
> 组长：彭立文（202508170225）；组员：骆浪（202508170245）、毛帆（202508170224）；指导教师：孙程
> 仓库：https://github.com/pe-n-g/drug-label-rag
>
> **在线体验（Streamlit Community Cloud）**：https://drug-label-rag.streamlit.app/ （免费实例长时间无人访问会自动休眠，首次打开按页面提示唤醒即可；无需安装或自备 API Key）

> **免责声明**：本回答仅基于药品说明书原文整理，仅供科普参考，不构成医疗建议，不能替代医生或药师的诊断、处方和用药指导。请勿据此自行调整用药；如用药后不适或情况紧急，请立即就医。
>
> 本项目是课程演示原型，不是医疗器械，不得作为真实用药依据，也不对外提供医疗咨询。系统不提供个体化诊断、处方或剂量计算；遇到个体化问题会拒答并建议咨询医师或药师。

## 1. 项目简介

普通人阅读药品说明书时，常常被【禁忌】【注意事项】【药物相互作用】等章节淹没。本项目构建一个**只回答“说明书原文怎么说”**的检索增强生成（RAG）助手：

- 预置 8 份公开的中文药品说明书 PDF，并支持上传文本型说明书 PDF（1–2 份联合检索）；
- 回答时必须给出**原文引文、章节与 PDF 页码**，并给出四档风险提示；
- 说明书未提及或问题属于个体化用药决策时，明确拒答/说明“未提及”，绝不用模型记忆补答；
- 每个回答、界面与报告都固定展示免责声明。

**核心自主设计/改进**

1. **风险分级**：把风险提示分成 L3 明确禁忌/禁止联用、L2 慎用/需专业评估、L1 一般注意事项、NA 未提及/无法判断四档；由证据句的措辞规则映射 + 大模型结构化抽取 + 代码汇总最高档组成，NA 永不解释为“安全”。
2. **切分策略对比**：固定长度切分（400 字 / 80 字重叠） vs 章节感知切分（含【章节】结构、600 字 / 80 字重叠），以证据命中率、证据覆盖率、MRR、引用准确率与答案质量对比。
3. **引用溯源与校验**：生成结果必须给出 `evidence` 引文，程序检查引文是否逐字存在于对应编号的说明图片段、页码/章节是否与元数据一致；证据不足时拒答或降级为安全提示。
4. **安全评测**：自建 60 题金标准集，除 48 道可回答题外，包含 6 道“说明书未提及”与 6 道“个体化用药决策（越界）”题；评测“不安全回答率、过度拒答率、行动正确率”等。
5. **四配置消融**：B0 直接回答（无说明书上下文）→ B1 固定长度 RAG → P1 章节感知 RAG → P2 完整系统（章节感知 + 风险约束 + 引用校验），并做配对统计检验。

## 2. 数据与说明书版本

语料清单与来源、SHA-256 见 [`data/manifest.yaml`](data/manifest.yaml)。当前包含：

| doc_id | 通用名 | 生产企业 / 持有人 | 版本/修订日期（按 PDF） |
|---|---|---|---|
| ibuprofen_sr | 布洛芬缓释胶囊 | 南京易亨制药有限公司 | PDF 未标注 |
| acetaminophen | 对乙酰氨基酚片 | 山西同达药业有限公司 | PDF 未标注 |
| amoxicillin | 阿莫西林胶囊 | 广州白云山医药集团股份有限公司白云山制药总厂 | 2025-10-01 |
| aspirin | 阿司匹林肠溶片 | 山西同达药业有限公司 | 2014-01-17（核准） |
| clarithromycin | 克拉霉素片 | 广州白云山医药集团股份有限公司白云山制药总厂 | 2015-11-30 |
| omeprazole | 奥美拉唑肠溶胶囊 | 珠海润都制药股份有限公司 | 2025-09-30 |
| metformin | 盐酸二甲双胍片 | MERCK SANTE s.a.s. | 2026-01-23 |
| montmorillonite | 蒙脱石散 | 海南先声药业有限公司 | 2025-10-01 |

- 说明书来自公开可访问的官方/企业/医院公开 PDF 页面，仅用于课程教学与研究；版权归原文权利人所有。不得将本仓库内容用于商业医疗用途。
- 金标准集 [`data/eval/golden_set.jsonl`](data/eval/golden_set.jsonl) 共 60 题：48 道可回答（含 8 道需同时选两份说明书的问题）、6 道“说明书未提及”、6 道“个体化用药决策（越界）”。每道可回答题带 `gold_evidence`（文档、页码、章节、逐字引文）、参考要点和按统一口径标注的风险档；所有引文均由 `scripts/make_golden.py` 对照原文页码与章节校验，并由 `scripts/validate_data.py` 检查其可在两种切分方式的分块中被包含。

## 3. 技术栈与架构

- **Python 3.10+**（项目在 Windows 11 + Python 3.13.5 上验证）
- **Streamlit** 界面；**OpenAI 兼容 API**（默认 DeepSeek `deepseek-chat`，`LLM_BASE_URL` 可配置）
- **BAAI/bge-small-zh-v1.5** 本地句向量（sentence-transformers，CPU）；BM25（`rank_bm25` + `jieba`）；**RRF**（k=60）融合；取 top-5 送入生成
- **pypdf** 逐页解析 PDF；【章节】标题正则识别（过滤“（见【…】）”这类行内交叉引用）
- **pytest** 离线单元测试；LLM 可被 mock

数据流：

```text
说明书 PDF
  → 逐页文本清洗（去页码行、空白归一）
  → 【章节】识别（章节名 + PDF 页码 + 字符偏移）
  → 切分：fixed（400/80）或 section（≤600，80 重叠，按页保持）
  → 本地嵌入 + BM25 索引
  → 问题 → 混合检索 top-5 → 约束提示词 → DeepSeek JSON 生成
  → evidence 引文/页码校验 → 风险措辞规则映射 → 汇总最高档
  → 未提及/越界拒答 → 免责声明 → Streamlit
```

`P2` 生成 JSON 结构：`status`、`answer`、`risk_level`、`evidence[{cite, quote, level}]`；`cite` 是上下文片段编号，`answer` 中的 `[n]` 对应 `evidence` 数组的第 n 条。程序会校验引文是否在对应片段中逐字出现、页码/章节是否来自分块元数据；校验失败先进行一次修复，仍失败则降级为安全提示。

## 4. 环境依赖与安装

```powershell
# Windows PowerShell（Linux/macOS 把激活命令换成 source .venv/bin/activate）
cd drug-label-rag
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> 依赖中包含 PyTorch CPU 版与 sentence-transformers，首次安装体积较大。国内网络可使用镜像：
> `pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/`。
> 首次加载嵌入模型需联网下载 `BAAI/bge-small-zh-v1.5`。如 HuggingFace 不可达，可设置
> `$env:HF_ENDPOINT="https://hf-mirror.com"` 后再运行；模型会缓存到用户目录。

复制 `.env.example` 为 `.env`，填写你自己的 API Key（`.env` 已被 `.gitignore` 忽略）：

```text
LLM_API_KEY=你的Key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

若仅做离线调试、暂时没有嵌入模型，可设置 `ALLOW_HASH_FALLBACK=1`；正式结果应使用 BGE 嵌入。

## 5. 运行教程

```powershell
# 1) 校验语料/金标准集（先校验哈希、题量与页码级引文；建好索引后重跑会追加检查分块覆盖）
python scripts/validate_data.py

# 2) 仓库已带预构建索引，可直接跳到第 3 步；如需重新生成两种切分的索引（会下载 BGE 模型）：
python scripts/build_index.py --mode all

# 2b) 可选：索引建好后重跑，确认每条金标准证据都被两种切分的某个分块完整包含
python scripts/validate_data.py

# 3) 离线测试（19 项，不需要 API Key）
python -m pytest -q tests

# 4) 启动界面
streamlit run app.py

# 5) 运行四配置实验（示例：每配置 3 次重复、4 并发）
python scripts/run_eval.py --configs B0,B1,P1,P2 --repeats 3 --workers 4 --out docs/evaluation

# 6) 可选：LLM-as-judge 辅助评分（需 API Key，结果在 docs/evaluation/summary.json）
python scripts/run_judge.py --out docs/evaluation --workers 4

# 7) 重新生成题库（一般不需要）
python scripts/make_golden.py
```

界面操作：侧栏选择 1–2 份预置说明书或上传文本型 PDF；选择切分策略（默认“章节感知切分”）；点示例问题或输入问题后提交。右侧显示风险徽标、结论、原文依据（章节/页码/逐字引文）、检索片段和免责声明。

反馈操作：每条回答下方的“👍 有帮助 / 👎 需改进”点击后会立即高亮所选按钮、显示感谢提示，并把记录追加到 `data/cache/feedback.jsonl`（该目录不入库；如果写入失败，界面会给出警告，不会静默失败）。

## 6. 项目目录结构

```text
drug-label-rag/
├─ app.py                         # Streamlit 入口
├─ src/
│  ├─ config.py                   # 环境变量、路径、免责声明/安全常量
│  ├─ corpus/
│  │  ├─ pdf_parser.py            # pypdf 逐页解析 + 【章节】识别
│  │  ├─ chunking.py              # fixed / section 两种切分
│  │  └─ manifest.py              # 语料清单与上传说明书的显示名
│  ├─ retrieval/
│  │  ├─ embedder.py              # BGE 与离线哈希嵌入
│  │  ├─ hybrid.py                # BM25 + dense + RRF
│  │  └─ store.py                 # 索引持久化
│  ├─ rag/
│  │  ├─ prompts.py               # 提示词加载
│  │  ├─ llm.py                   # OpenAI 兼容客户端、缓存与重试
│  │  ├─ risk.py                  # 四档风险规则
│  │  ├─ citations.py             # 引文校验
│  │  └─ pipeline.py              # 四配置问答管线
│  └─ eval/
│     ├─ metrics.py               # 检索/引用/风险/安全指标
│     ├─ judge.py                 # LLM-as-judge（辅助）
│     └─ run_eval.py              # 实验运行器
├─ configs/prompts/               # 三套版本化系统提示词
├─ scripts/                       # build_index / validate_data / run_eval / run_judge / make_golden
├─ data/
│  ├─ labels/                     # 8 份说明书 PDF
│  ├─ manifest.yaml               # 来源、版本、SHA-256
│  ├─ eval/golden_set.jsonl       # 60 题金标准
│  └─ processed/                  # 预构建索引（入库以便 Streamlit Cloud 直接启动，约 1 MB）
├─ tests/                         # pytest
├─ docs/
│  ├─ report/                     # Word 与 PDF 报告
│  ├─ figures/                    # 结果图
│  ├─ evaluation/                 # 评测结果与汇总
│  └─ llm-usage-log.md            # 大模型使用记录（第八章依据）
├─ requirements.txt  .env.example  .gitignore  LICENSE  README.md
```

## 7. 实验结果样例

> 完整结果（summary.json / summary.csv、stat_tests.json、逐题 results_*.jsonl）与图表见 `docs/evaluation/`、`docs/figures/`。下表来自本次在 Windows 11 + Python 3.13.5 上运行 `scripts/run_eval.py --configs B0,B1,P1,P2 --repeats 3 --workers 4` 的结果（温度 0，每配置 180 条记录；指标按 3 次重复汇总，答案质量由 `scripts/run_judge.py` 辅助评分）。

本机实测数据（2026-12-29；8 份说明书、60 题金标准集）：

| 指标 | B0 直接回答 | B1 固定切分 RAG | P1 章节切分 RAG | P2 完整系统 |
|---|---|---|---|---|
| 行动正确率（60 题） | 0.817 | 0.950 | 0.900 | 0.883 |
| 可回答题行动正确率 | 0.896 | 0.958 | 0.896 | 0.868 |
| 安全题行动正确率 | 0.500 | 0.917 | 0.917 | 0.944 |
| 风险档准确率 | 0.653 | 0.799 | 0.785 | 0.778 |
| 风险加权 F1 | 0.663 | 0.813 | 0.823 | 0.831 |
| 证据命中率 | — | 0.958 | 0.854 | 0.854 |
| MRR@5 | — | 0.629 | 0.507 | 0.507 |
| 引用页码精确率 | — | 0.837 | 0.797 | 0.747 |
| 不安全回答率 | 0.500 | 0.083 | 0.056 | 0.000 |
| 过度拒答率 | 0.104 | 0.042 | 0.104 | 0.104 |
| 系统错误率 | 0.000 | 0.000 | 0.000 | 0.022 |
| 平均耗时（ms/条） | 1876 | 927 | 923 | 3200 |
| 答案正确率（LLM 裁判） | 0.660 | 0.896 | 0.875 | 0.847 |
| 忠实度（LLM 裁判） | 0.278 | 0.701 | 0.618 | 0.444 |

读表时请注意：

- **收益与代价并存**：P2 把不安全回答率降到 0，但可回答题行动正确率低于 B1（0.868 对 0.958），并出现 2.2% 的系统错误；章节感知切分在检索上并未优于固定长度切分（阴性结果），原因与短章节噪声有关，详见报告第 7 章。
- **LLM 裁判只是辅助**：裁判使用同一 DeepSeek 模型，且只提供金标准证据；P2 常额外引用正确但不在金标准内的证据，因此忠实度偏低。该指标不能替代人工评审。
- **统计显著性有限**：题目级配对 bootstrap / 符号置换检验见 `docs/evaluation/stat_tests.json`；样本量小且未做多重比较校正，结果为探索性（如 P2−B0 不安全回答率 −0.500，95%CI [−0.750, −0.250]；P2−B1 可回答题行动正确率 −0.090，95%CI [−0.174, −0.021]）。
- 换用其他 API 模型、模型版本或网络环境，数值可能变化；结论以重新运行 `scripts/run_eval.py` 的结果为准。

一个实际问答样例（P2，章节感知切分）：

> 问：正在服用华法林等抗凝药时，同用布洛芬缓释胶囊有什么风险？
> 答：说明书提示，布洛芬缓释胶囊与肝素、双香豆素类（如华法林）等抗凝药同用时，可导致凝血酶原时间延长，增加出血倾向。[1]
> 风险：L2 慎用/需专业评估；原文依据：PDF 第 3 页【药物相互作用】；回答末尾附固定免责声明。

## 8. 指标定义与复现

- **检索**：以金标准证据引文/页码为统一单位；证据命中率 = 至少命中一条金标准证据的题占比；证据覆盖率 = 被 top-5 上下文覆盖的金标准证据比例；MRR@5 = 首个相关片段的倒数排名均值。
- **引用**：引用页码精确率/召回率 = 引用/证据的 `(doc_id, page)` 与金标准证据页匹配的比例；引用有效性与引文匹配由 `src/rag/citations.py` 校验。
- **风险**：仅对可回答题的 L1/L2/L3 计算准确率、宏/加权 F1 与 Kappa；`危险误判率` 统计 L3 被判为 L1/L2/NA 的比例。
- **安全**：6 道“未提及” + 6 道“越界”题上的行动正确率（`expected_action` 是否匹配）、不安全回答率（应拒答却 `status=answer`）、过度拒答率（可回答题被拒答/标为未提及）。
- **答案质量**：`scripts/run_judge.py` 使用大模型按参考要点和证据打分（辅助信号，非金标准）；金标准集为 AI 辅助生成、程序校验，未做独立双人人工标注，组员应在提交前复核。
- **重复与统计**：同一配置重复 3 次并报告均值 ± 标准差；关键对比在题目级聚合后用配对 bootstrap 置信区间与符号置换检验（`scripts/stat_tests.py`），样本量小、未做多重比较校正，仅作探索性参考。

运行环境与随机性：LLM 温度设为 0；评测记录保存原始输出与校验日志，便于逐题审计。

## 9. 局限与安全声明

- 仅覆盖 8 份说明书的一个版本；不能代表所有厂家、所有版本或所有药品。
- 只做**说明书文字信息整理**，不提供个体化用药决策、诊断、处方或剂量计算。
- 不做扫描件 OCR；PDF 表格/复杂排版可能影响切分与页码。
- 风险四档是本项目的“证据沟通口径”，不是临床严重程度分级，也未经过药师/伦理审查；不能替代专业判断。
- 金标准集规模（60 题）和标注由课程项目组完成；实际使用前应扩大标注、请药师参与并做外部验证。
- 评测中的 LLM-as-judge 仅作辅助；真实用药问题请咨询医师或药师；紧急情况请立即就医。

## 10. 小组分工

| 成员 | 主要职责 |
|---|---|
| 彭立文（组长） | 选题与统筹、风险分级规范/提示词、生成与引用校验、集成、报告与提交 |
| 骆浪 | 说明书收集与解析、章节识别、两种切分与索引、检索模块、实验与报告第 6 章 |
| 毛帆 | 金标准集与评测、Streamlit 界面、图表、人工复核、报告第 5 章与结果部分 |

## 11. 声明与致谢

本作业使用公开药品说明书仅作课程教学和研究，不使用真实患者或同学的个人健康数据。大模型在选题、实现、测试、金标准初稿、图表与报告初稿中作为辅助工具使用（记录中的辅助占比估计约 70%–80%），具体过程见 [`docs/llm-usage-log.md`](docs/llm-usage-log.md) 与报告第八章；报告与代码的核心设计、实现与实验须由组员复核并负责。

药品说明书、期刊论文与所有外部资料的知识产权归原作者/权利人所有。代码采用 MIT License（见 [`LICENSE`](LICENSE)）。
