# 智能问答助手（qa_assistant）

可复用的**企业知识库问答助手**：把企业内部文档沉淀为知识库，通过企业微信等渠道提供基于知识库的实时问答，并配套文档管理与入库运维后台。命名不绑定具体业务系统，可扩展到 OA、IT 服务台、售前售后等场景。

- **检索增强生成（RAG）**：LlamaIndex + Milvus 向量库 + Mongo docstore，父子块分层检索
- **回答质量可控**：外部 Rerank 精排、父块自动合并、意图路由（业务/闲聊/转人工分流）
- **成本可优化**：纯问候 0 成本快路径 + 语义缓存（知识库版本号失效）
- **全链路可运维**：MinIO 文档入库（全量/补漏/实时监听三种模式）、Web 管理后台

---

## 一、系统架构

```mermaid
flowchart TB

    subgraph USERS["用户与接入渠道"]
        direction LR
        U["用户"]
        WB["Web 浏览器<br/>管理文档 / 查看索引结果"]
        WX["企业微信客户<br/>提问咨询"]
        EXT["多种方式访问系统<br/>可扩展的新渠道"]
    end

    subgraph SVC["三大服务协同 · 企业级 RAG 知识库管理与问答系统"]
        direction LR

        subgraph ADMIN["qa_assistant_admin 管理后台 :8870"]
            direction TB
            A1["文件管理<br/>上传 / 下载 / 删除 / 新建目录"]
            A2["文件详情<br/>父子块可视化 / 索引状态"]
            A3["登录认证<br/>Session 会话管理"]
            A4["技术栈：FastAPI + Jinja2 + MinIO"]
        end

        subgraph INDEX["qa_assistant_index 索引服务 CLI / 常驻监听"]
            direction TB
            I1["监听 MinIO 事件<br/>解析 / 删除文档"]
            I2["文档处理<br/>父子分块 / 向量生成"]
            I3["双写入库<br/>Mongo 全量节点 + Milvus 子块"]
            I4["技术栈：LlamaIndex + Milvus + MongoDB"]
        end

        subgraph WXK["qa_assistant_wecom 问答服务 :8890"]
            direction TB
            R1["接入企业微信<br/>回调验签 / 拉取消息 / 去重"]
            R2["消息分流<br/>问候 / 时效 / 会话状态 / 转人工"]
            R3["RAG 问答<br/>语义缓存 / 意图路由 / 检索生成"]
            R4["回复客户<br/>文本回复 / 转人工引导"]
            R5["技术栈：FastAPI + LlamaIndex + Rerank"]
        end
    end

    subgraph DATA["共享数据层"]
        direction LR
        M1[("MinIO<br/>原始文档 / 对象事件")]
        M2[("MongoDB<br/>父块+子块 / relationships<br/>index_store / kb_version")]
        M3[("Milvus<br/>子块向量 / 语义缓存集合")]
    end

    U -.-> WB
    U -.-> WX
    EXT -.->|可扩展接入| SVC
    WB -->|管理文档| ADMIN
    WX -->|用户咨询| WXK

    ADMIN -->|上传 / 删除 / 建目录| M1
    M1 -.->|对象事件| INDEX
    INDEX -->|读取并解析对象| M1
    INDEX -->|先写：全部节点| M2
    INDEX -->|后写：仅叶子节点向量| M3
    WXK -->|检索子块 / 缓存读写| M3
    WXK -->|AutoMerging 反查父块| M2
```

**核心业务流程**

```mermaid
flowchart LR
    S1["1. 文档管理<br/>qa_assistant_admin<br/>上传 / 下载 / 删除 / 建目录"] --> S2["2. 索引构建<br/>qa_assistant_index<br/>解析 / 父子分块 / 双写入库"]
    S2 --> S3["3. 智能问答<br/>qa_assistant_wecom<br/>企业微信提问 / RAG 回答"]
```

<details>
<summary>纯文本架构视图（等价的 ASCII 版，便于纯文本环境查看）</summary>

```
                    ┌──────────────────────────────┐
   企业微信客户端 ──▶ │  企业微信渠道（回调 API）      │
                    └──────────┬───────────────────┘
                               │ 回调事件（加密 XML）
                    ┌──────────▼───────────────────────────────┐
                    │  qa_assistant_wecom   （问答服务 :8890）   │
                    │  回调校验/解密 → 拉取消息 → 去重 → 回复     │
                    │         │                                │
                    │         ├─ 纯问候快路径（无模型调用）       │
                    │         ├─ 语义缓存（Milvus 独立集合）      │
                    │         ├─ 意图路由（闲聊/业务/转人工）      │
                    │         └─ RAG：召回 → rerank → LLM 合成    │
                    └───────┬───────────────┬──────────────────┘
                            │               │
              ┌─────────────▼──────┐  ┌─────▼──────────────────┐
              │ Milvus（向量）      │  │ MongoDB（docstore）     │
              │ qa_assistant_*     │  │ qa_assistant_*         │
              │ 只存子块(leaf)      │  │ 全部节点+父子关系       │
              │ + 语义缓存集合      │  │ + kb_version 版本号     │
              └─────────────▲──────┘  └─────▲──────────────────┘
                            │               │
                    ┌───────┴───────────────┴──────────────┐
                    │  qa_assistant_index（文档入库，CLI）    │
                    │  解析 → 父子块切分 → 向量化 → 双写      │
                    └───────────────▲──────────────────────┘
                                    │ 监听对象事件
                            ┌───────┴────────┐
                            │ MinIO（对象存储） │
                            └───────▲────────┘
                                    │ 上传/删除/建目录
                    ┌───────────────┴──────────────────────┐
                    │  qa_assistant_admin（管理后台 :8870）  │
                    └──────────────────────────────────────┘
```

</details>

### 与架构图对应的实现位置

| 图中模块 | 实现位置 |
| --- | --- |
| 文件管理（上传 / 下载 / 删除 / 建目录） | `qa_assistant_admin/admin_app.py` |
| 文件详情：索引状态 + 父子块可视化 | `admin_app.py`（读 Mongo docstore 组装父子树）+ `static/js/file_detail.js` |
| 登录认证 / Session | `admin_app.py`（`SessionMiddleware`，`max_age=3600`） |
| 监听 MinIO 事件 / 解析 | `qa_assistant_index/minio_event_handler.py` |
| 父子分块 / 向量生成 / 双写 | `qa_assistant_index/ingestion_pipeline.py` + `storage_context.py` |
| 企业微信接入（验签 / 拉取 / 去重） | `qa_assistant_wecom/callback_app.py` + `message_handler.py` + `cursor_manager.py` |
| 消息分流（问候 / 时效 / 状态 / 转人工） | `message_handler.py` + `rag_service.py`（纯问候快路径） |
| 语义缓存 / 意图路由 / 检索生成 | `rag_service.py` + `cache_service.py` + `node_postprocessors.py` |

### 为什么分「子块 → Milvus、父块 → Mongo」

| 存储 | 内容 | 作用 |
| --- | --- | --- |
| Milvus `qa_assistant_collection` | 仅子块（leaf，约 512 字）向量 + 元数据 + `_node_content` | 小块检索，命中率高、开销小 |
| Mongo `qa_assistant_docstore` | 全部节点（父块约 2048 字 + 子块）及 `relationships` | 供 `AutoMergingRetriever` 反查父块，实现「小块检索、大块返回」 |

命中同一父块的子块比例超过 `0.5` 时，用父块替换子块，兼顾上下文完整性与上下文膨胀。

---

## 二、目录结构

```
qa_assistant/
├── README.md
├── docker-compose.yml            # 基础设施编排：Milvus + etcd + MinIO + Attu + MongoDB
├── .env                          # 仅供 compose 使用（容器数据卷目录）
├── requirements-all.txt          # 三个服务的依赖汇总
├── uv.lock
├── qa_assistant_index/           # 文档入库服务（解析/切块/向量化）
│   ├── main.py                   # 入口：--mode full-refresh|backfill|listen
│   ├── minio_event_handler.py    # MinIO 事件监听与增量处理
│   ├── ingestion_pipeline.py     # 父子块切分与双写管道
│   ├── milvus_api.py             # 集合/索引管理、文档存在性、kb_version
│   ├── storage_context.py        # StorageContext（Milvus + Mongo docstore）
│   ├── embedding.py              # Embedding 模型封装
│   ├── parser/simple_object_parser.py  # 多格式文档解析
│   └── logger/logging.py
├── qa_assistant_admin/           # Web 管理后台（FastAPI + Jinja2）
│   ├── admin_app.py              # 路由与 API
│   ├── templates/                # login / file_browser / file_detail
│   ├── static/                   # css / js
│   └── run_qa_assistant_admin    # 启动脚本（uv sync + uvicorn）
└── qa_assistant_wecom/           # 渠道问答服务
    ├── callback_app.py           # FastAPI 入口：回调校验/解密、事件分发
    ├── message_handler.py        # 消息拉取、去重、多类型回复、转人工
    ├── rag_service.py            # 路由引擎 + 检索 + rerank + LLM 合成
    ├── cache_service.py          # 语义缓存（Milvus + Mongo 版本号）
    ├── rerank_service.py         # 百炼 / 硅基流动 rerank 适配
    ├── node_postprocessors.py    # RerankPostprocessor
    ├── cursor_manager.py         # SQLite 持久化 cursor 与消息去重
    ├── wecom_api.py              # 企业微信 API 封装
    ├── WXBizMsgCrypt.py          # 企业微信消息加解密
    ├── config.py                 # 环境变量配置中心
    └── logger/logging.py
```

---

## 三、技术栈

| 层次 | 选型 |
| --- | --- |
| Web 框架 | FastAPI + Uvicorn（问答服务、管理后台） |
| RAG 框架 | LlamaIndex（`RetrieverQueryEngine` / `RouterQueryEngine` / `AutoMergingRetriever`） |
| 向量库 | Milvus 2.6（IVF_FLAT / COSINE，维度 768） |
| 文档存储 | MongoDB 7（LlamaIndex MongoDocumentStore） |
| 对象存储 | MinIO（桶 `qa-assistant`，事件监听驱动增量入库） |
| 模型服务 | 阿里百炼（`qwen-plus` + `text-embedding-v4`），OpenAI 兼容接口 |
| 重排序 | 百炼 `gte-rerank-v2` / 硅基流动 `BAAI/bge-reranker-v2-m3` |
| 本地状态 | SQLite（会话 cursor 与去重表） |
| 包管理 | uv（`requirements.txt` 亦可） |

---

## 四、核心机制

### 1. 文档入库（qa_assistant_index）

- **三种模式**：`full-refresh` 全量重建、`backfill` 排查补漏（校验 MinIO 与向量库一致性）、`listen` 监听 MinIO `s3:ObjectCreated:*` / `s3:ObjectRemoved:*` 做增量
- **解析格式**：PDF（PyMuPDF）、DOCX、XLSX/XLS（Pandas）、PPTX、Markdown、TXT/LOG/CSV/HTML（多编码回退 utf-8/gbk/gb2312/latin-1），单文件上限 512MB
- **切块策略**：`HierarchicalNodeParser`，父块 2048 / 子块 512，overlap 128
- **写入顺序**：先写 Mongo（全部节点），再写 Milvus（仅叶子节点），保证检索到子块时父块一定存在
- **文档变更**：删除文档时同时清理 MinIO + Milvus + Mongo，并把 `kb_version` 递增

### 2. 问答链路（qa_assistant_wecom）

`query_service()` 的判定顺序：

1. **纯问候快路径**：整句匹配问候/感谢/告别词表（且长度 ≤ `ROUTER_KEYWORD_MAX_LEN`），直接回复，不调用模型。用整句匹配而非包含匹配，避免「谢谢，那退货要几天」被误判
2. **语义缓存**：问题向量在缓存集合中相似度 ≥ `CACHE_SIMILARITY_THRESHOLD`（默认 0.93）且 `kb_version` 一致时直接返回，省掉「检索 + rerank + LLM」
3. **意图路由**：`RouterQueryEngine` 单选三类分支 —— 业务知识库（走 RAG）/ 闲聊（不检索，LLM 生成）/ 需转人工（不检索，生成引导话术）；路由解析失败自动降级为普通检索
4. **检索与合成**：`VectorIndexRetriever(top_k=10)` → `AutoMergingRetriever` → `RerankPostprocessor(top_n=3)` → `compact` 模式合成答案
5. **缓存回写**：仅「业务咨询」且非兜底话术的答案写入缓存

### 3. 语义缓存与失效

- 独立 Milvus 集合 `qa_assistant_qa_cache`（字段含 `question/answer/question_vector/kb_version/hit_count`）
- **版本号失效**：入库侧改动知识库即 `$inc` 递增 Mongo 单文档 `kb_version.version`，检索侧带 `filter: kb_version == 当前版本`，版本一变旧缓存自然查不到，无需删除或 TTL
- 缓存不可用时**降级放行**，绝不阻断主链路

### 4. 消息可靠性

- 回调只做校验/解密，实际处理放入后台线程，避免阻塞企业微信回调响应
- `cursor_manager`（SQLite）持久化每个接待账号的 `cursor` 与已处理 `msgid`，配合内存缓存双重去重
- 仅处理 `origin=3`（客户发送）且 10 分钟内的消息；「转人工」关键词直接切换会话状态至接待池
- 回复长度按 `MAX_REPLY_LENGTH`（2048）截断

---

## 五、快速开始

### 1. 前置环境

- Python 3.10+（推荐 3.11/3.12）、[uv](https://docs.astral.sh/uv/)（可选）
- Docker / Docker Compose
- 已注册的企业微信应用 + 可接待企业微信客户的账号（需在后台配置回调 URL、Token、EncodingAESKey）
- 阿里百炼（或其它 OpenAI 兼容服务）的 LLM / Embedding / Rerank API Key

### 2. 启动基础设施

```bash
# 在仓库根目录执行（docker-compose.yml 与 .env 均在根目录）
docker compose up -d
```

> 容器数据卷位置由根目录 `.env` 的 `DOCKER_VOLUME_DIRECTORY` 决定；删除该变量则使用 `./volumes`。迁移部署环境时务必保持该路径不变，否则会挂载到空目录（表现为「数据库是空的」）。

| 服务 | 地址 |
| --- | --- |
| Milvus | `127.0.0.1:19530` |
| Attu（Milvus 控制台） | http://127.0.0.1:8000 |
| MinIO API / Console | `127.0.0.1:9000` / http://127.0.0.1:9001 |
| MongoDB | `127.0.0.1:27017` |

首次启动后需在 MinIO 控制台创建桶 `qa-assistant`，并配置事件通知指向入库服务（`listen` 模式）。

### 3. 配置环境变量

三个服务各自在项目根下有 `.env`（由 `python-dotenv` 加载）。

**qa_assistant_wecom/.env**

| 变量 | 说明 |
| --- | --- |
| `CORP_ID` / `TOKEN` / `ENCODING_AES_KEY` | 企业微信企业 ID、回调 Token、消息加密密钥 |
| `AGENT_ID` / `APP_SECRET` | 应用 ID / 应用密钥（主动调用 API） |
| `HOST` / `PORT` / `DEBUG` | 服务监听地址（默认 `0.0.0.0:8890`） |
| `DATABASE_PATH` | SQLite 路径，如 `messages.db` |
| `MONGO_HOST` / `MONGO_PORT` / `MONGO_USER` / `MONGO_PASSWORD` / `MONGO_DATABASE` / `MONGO_DOCSTORE_NAMESPACE` | docstore 连接（与 index 侧保持一致） |
| `MILVUS_HOST` / `MILVUS_PORT` / `MILVUS_USER` / `MILVUS_PASSWORD` / `MILVUS_DATABASE` / `MILVUS_COLLECTION` / `MILVUS_VECTOR_DIM` | 向量库连接 |
| `LLM_MODEL_NAME` / `LLM_API_KEY` / `LLM_BASE_URL` | 对话模型（如 `qwen-plus`） |
| `LLM_EMBEDDING_MODEL_NAME` / `LLM_EMBEDDING_API_KEY` / `LLM_EMBEDDING_BASE_URL` | Embedding 模型（如 `text-embedding-v4`，维度需 = `MILVUS_VECTOR_DIM`） |
| `RERANK_PROVIDER` / `RERANK_API_KEY` / `RERANK_MODEL_NAME` / `RERANK_ENDPOINT` | rerank 服务（`dashscope` 或 `siliconflow`，缺失则跳过精排） |
| `CACHE_ENABLED` / `CACHE_COLLECTION` / `CACHE_VERSION_COLLECTION` / `CACHE_SIMILARITY_THRESHOLD` | 语义缓存开关与参数 |
| `ROUTER_ENABLED` / `ROUTER_KEYWORD_MAX_LEN` | 意图路由开关与问候词长度上限 |

**qa_assistant_index/.env**：`MINIO_ENDPOINT/ACCESS_KEY/SECRET_KEY/BUCKET/REGION/USE_VIRTUAL_HOST/USE_SSL`、`MONGO_*`、`MILVUS_*`、`CACHE_COLLECTION`、`CACHE_VERSION_COLLECTION`、`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `EMBEDDING_MODEL`

**qa_assistant_admin/.env**：`MINIO_*`、`MONGO_*`、`MILVUS_*`、`ADMIN_USERNAME` / `ADMIN_PASSWORD`、`FASTAPI_SECRET_KEY` / `FASTAPI_HOST` / `FASTAPI_PORT` / `FASTAPI_DEBUG`

> 三个服务的 Milvus / Mongo 库名、集合名、向量维度、缓存集合名必须一致，否则会「入库成功但检索不到」。

### 4. 安装依赖并启动

```bash
# 文档入库（先在管理后台上传文档，再全量入库）
cd qa_assistant_index
uv pip install -r requirements.txt
python main.py --mode full-refresh     # 全量
python main.py --mode backfill         # 排查补漏
python main.py --mode listen           # 实时监听

# 管理后台
cd ../qa_assistant_admin
./run_qa_assistant_admin                     # 等价于 uv run uvicorn admin_app:app --port 8870

# 问答服务
cd ../qa_assistant_wecom
python callback_app.py                 # 监听 8890，回调地址 http://<域名>/callback/command
```

生产环境建议用 `nohup` / systemd / supervisor 托管，并由 Nginx 反代 HTTPS（企业微信要求回调为 80/443）。

---

## 六、接口一览

### 问答服务（:8890）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/callback/command` | 企业微信回调 URL 验证（校验签名、解密 `echostr`） |
| POST | `/callback/command` | 接收消息/事件推送，解密后分发（事件异步处理） |
| GET | `/health` | 健康检查 |

### 管理后台（:8870，需登录）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 首页（登录校验） |
| GET/POST | `/login`、`/logout` | 登录/登出（Session Cookie，1 小时） |
| GET | `/files`、`/file/{path}` | 文件浏览 / 文件详情（父子块树） |
| GET | `/api/files`、`/api/file/{path}` | 目录列表、文件详情 JSON |
| GET | `/api/file/{path}/download` | 下载原始文件 |
| POST | `/api/upload`、`/api/create-directory` | 上传文件（重名跳过）、新建目录 |
| DELETE | `/api/file/{path}/delete`、`/api/delete-directory` | 删除（MinIO + Milvus + Mongo 三处同步清理） |

---

## 七、常见问题

| 现象 | 排查方向 |
| --- | --- |
| 回调 URL 验证失败（错误码 -40001 / -40002） | `TOKEN`、`ENCODING_AES_KEY`、`CORP_ID` 是否与企业微信后台完全一致 |
| 入库成功但检索无结果 | Milvus 库名/集合名/维度不一致；Embedding 模型不一致导致向量不可比 |
| 回答只有零散片段、缺少上下文 | Mongo docstore 不可用 → `StorageContext` 初始化失败，已降级为普通向量检索，检查 `MONGO_*` |
| 反复回答「找不到相关资料」 | 文档未入库（先 `backfill` 核对）、rerank 阈值过严、或路由误判为转人工 |
| 缓存长期不命中 | 相似度阈值过高；或 `kb_version` 读不到（Mongo 未连通时返回 -1，缓存整体禁用） |
| 消息重复回复 | `DATABASE_PATH` 指向的 SQLite 不可写，去重表失效 |

---

## 八、已知限制

- 图片/语音/视频/文件等多媒体消息仅做固定话术回复，未接入多模态理解
- 会话上下文为单轮，未做多轮对话记忆（仅依靠企业微信会话状态）
- 管理后台账号为明文比对，建议前置在内网或加网关鉴权
- 缓存命中统计（`hit_count` / `last_hit_at`）已落库，但尚无分析看板
