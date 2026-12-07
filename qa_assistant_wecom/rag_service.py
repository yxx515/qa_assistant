"""RAG 检索问答服务（LlamaIndex + Milvus + Mongo docstore）。"""

import logging
import os
from typing import List, Optional
from pydantic import BaseModel

from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core.base.response.schema import Response
from llama_index.core.llms import LLM
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.llms.openai_like import OpenAILike

from config import Config
from rerank_service import get_rerank_service

logger = logging.getLogger(__name__)

# 纯问候/感谢/告别类短消息。命中则跳过检索与路由判断，0 成本直接回复。
# 注意只用「整句匹配」（见 _is_pure_greeting），不做包含匹配，
# 否则「谢谢，那退货要几天」会被误判为闲聊。
GREETING_KEYWORDS = {
    "你好", "您好", "在吗", "在么", "在不在", "有人吗", "在嘛",
    "hi", "hello", "hey",
    "谢谢", "多谢", "感谢", "thanks", "thank you",
    "再见", "拜拜", "bye", "goodbye",
    "早上好", "中午好", "下午好", "晚上好", "早", "晚安",
}

CHITCHAT_PROMPT = """你是企业微信上的智能问答助手，正在和客户进行日常寒暄。

客户消息：{query_str}

回复要求：
1. 语气友好自然、简洁亲切，像真人接待一样，不要机械
2. 使用纯文本，不使用 markdown 格式
3. 控制在 50 字以内，适合微信对话
4. 结尾自然地引导客户说出需求（例如询问有什么可以帮忙的）
5. 【严禁】编造任何业务信息（产品、价格、政策、时效等），你不知道这些
6. 【禁止】主动建议转人工（闲聊场景没必要）

请直接给出回复内容："""

GUIDE_PROMPT = """你是企业微信上的智能问答助手。客户的这个问题超出了你掌握的知识范围。

客户消息：{query_str}

回复要求：
1. 语气礼貌专业、有同理心，【不要生硬】(避免"无法回答""我不知道"这类表述)
2. 委婉说明这方面需要更专业的同事来处理
3. 主动、自然地引导客户转接人工
4. 可以顺带提一句你能帮忙的范围（业务咨询类问题）
5. 使用纯文本，不使用 markdown 格式
6. 控制在 80 字以内
7. 【严禁】编造答案或做出任何承诺

请直接给出回复内容："""

# 默认选择器提示词问的是「哪一类最相关」，会强制 LLM 选一个 —— 即使
# 消息是「你好」也会硬选业务知识库，导致分流失效。因此必须定制为
# 「判断属于哪一类」，并要求只输出编号。
#
# 判据必须是「需不需要查阅知识库」，而不是「像不像业务咨询」：
# 后者会把知识库里已收录但与问答话术无关的内容（如文学、制度等）
# 误判为闲聊，导致明明有资料却不去检索。
ROUTER_SELECTOR_PROMPT = """你是一位意图判别助手。请判断用户消息应该走哪条处理路径。

可选分类（共 {num_choices} 类）：
{context_list}

用户消息：{query_str}

判断原则（关键：看是否【需要查阅知识库】才能回答，而不是看话题像不像业务）：
- 需要查阅知识库资料才能准确回答 → 选业务知识库。
  包括产品、订单、退换货、售后、价格、物流、发票等常规业务咨询，
  也包括询问知识库中已收录的任何其他内容（制度、文档、资料、小说角色等）。
- 完全不需要任何资料，仅凭常识即可回应 → 选闲聊类。
  仅限问候、感谢、告别、寒暄、情绪表达等，如「你好」「谢谢」「哈哈」。
- 属于业务范畴但明显超出知识库范围（如索要公司内部信息、要求越权操作）→ 选需转人工类。

注意：只要问题可能由资料回答（即便你不确定资料里有没有），都选业务知识库。

只输出一个数字编号，不要输出任何解释或其他文字。

编号："""


class SourceDocument(BaseModel):
    doc_name: str
    doc_path_name: str
    doc_type: str
    content_preview: str
    similarity_score: Optional[float] = None


class TokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class RAGResponse(BaseModel):
    content: str
    source_documents: List[SourceDocument]
    token_usage: Optional[TokenUsage] = None
    success: bool = True
    error_message: Optional[str] = None


class NoRetrievalQueryEngine(CustomQueryEngine):
    """不检索知识库、直接由 LLM 生成的查询引擎。

    用途：闲聊与「需转人工」两条分支都不应查知识库，但 RouterQueryEngine
    要求每个分支都是 QueryEngine 接口，故用官方扩展基类 CustomQueryEngine
    实现（这是框架提供的扩展点，不是重复实现已有能力）。
    """

    llm: LLM
    prompt_template: str
    failed_reply: str

    def custom_query(self, query_str: str) -> Response:
        try:
            prompt = self.prompt_template.format(query_str=query_str)
            return Response(response=str(self.llm.complete(prompt)).strip())
        except Exception as e:
            # 生成失败不退化为报错，给一句可用的兜底话术
            logger.error(f"无检索引擎生成失败: {e}")
            return Response(response=self.failed_reply)


class RAGService:
    """检索增强生成服务"""

    # 占位符必须用官方约定 {context_str} / {query_str}：
    # CompactAndRefine 按固定键名填充，自定义名（{context}/{question}）
    # 不会被替换，会把模板原文直接返回给用户。
    PROMPT_TEMPLATE = """你是一位专业的问答助手，请根据提供的知识库内容来回答用户的问题。

知识库内容:
{context_str}

用户问题: {query_str}

回答要求：
1. 【角色定位】你是一位专业、耐心、友善的问答助手
2. 【回答原则】严格基于知识库内容回答，不得编造或推测信息
3. 【准确性要求】
   - 如果知识库中有明确答案，请准确完整地回答
   - 如果知识库中信息不完整，说明现有信息并提示用户可联系人工获取更详细信息
   - 如果知识库中完全没有相关信息，请礼貌地说明无法找到相关资料，建议用户转接人工
4. 【回答格式】
   - 使用纯文本格式，不使用markdown格式
   - 语言简洁明了，适合微信对话环境
   - 使用礼貌、专业的语调
   - 如需列举，使用数字序号或简单的分行
5. 【转人工提示】当遇到以下情况时，主动建议用户转接人工：
   - 复杂的售后问题
   - 需要个人账户信息查询的问题
   - 投诉或纠纷相关问题
   - 知识库无法覆盖的专业技术问题

请基于以上要求，为用户提供专业的回答："""

    def __init__(self):
        """初始化RAG服务"""
        self.vector_store = None
        self.embed_model = None
        self.llm = None
        self.rerank_service = None  # 重排序服务
        self.token_counter = None  # 官方 token 计数回调（_initialize_llm 中创建）
        # 存储上下文（Milvus + Mongo docstore），供 AutoMergingRetriever 反查父块
        # 内部持有 MongoClient（自带连接池），初始化时创建并复用
        self.storage_context = None
        self.cache_service = None  # 语义缓存（可选，失败不影响主链路）
        self._initialize_components()

    def _build_llama_embed_model(self):
        """mode 仅用于枚举校验，真实模型名走 model_name。"""
        from llama_index.embeddings.openai import OpenAIEmbedding

        return OpenAIEmbedding(
            mode="text_search",
            api_key=Config.LLM_EMBEDDING_API_KEY,
            api_base=Config.LLM_EMBEDDING_BASE_URL,
            dimensions=Config.MILVUS_VECTOR_DIM,
            embed_batch_size=10,
            model_name=Config.LLM_EMBEDDING_MODEL_NAME,
        )

    def _initialize_components(self):
        try:
            self._initialize_embeddings()
            self._initialize_llm()
            self._initialize_vector_store()
            self._initialize_storage_context()
            self._initialize_rerank_service()
            self._initialize_cache_service()
            logger.info("RAG服务初始化完成")

        except Exception as e:
            logger.error(f"RAG服务初始化失败: {e}")
            raise

    def _initialize_cache_service(self):
        """语义缓存属于加速组件：不可用时只降级，不阻断服务启动。"""
        if not Config.CACHE_ENABLED:
            logger.info("语义缓存已通过配置关闭")
            return

        try:
            from cache_service import SemanticCacheService

            self.cache_service = SemanticCacheService(embed_model=self.embed_model)
            if not self.cache_service.available:
                logger.warning("语义缓存不可用，将按无缓存模式运行")
                self.cache_service = None
        except Exception as e:
            logger.warning(f"语义缓存初始化失败，按无缓存模式运行: {e}")
            self.cache_service = None

    def _initialize_storage_context(self):
        """AutoMergingRetriever 需要 storage_context 才能按 relationships[PARENT]
        从 docstore 反查父块。

        只建 vector_store + docstore，不建 index_store：index_store 存的是
        IndexStruct 元数据，仅在「从持久化恢复索引」时使用；本服务用
        from_vector_store 现场构造句柄，检索直接查 Milvus，用不到它。

        非关键组件：失败只降级（检索仅返回子块，上下文不完整），不阻断启动。
        """
        try:
            from llama_index.core import StorageContext
            from llama_index.storage.docstore.mongodb import MongoDocumentStore

            user = Config.MONGO_USER
            password = Config.MONGO_PASSWORD
            if user and password:
                uri = f"mongodb://{user}:{password}@{Config.MONGO_HOST}:{Config.MONGO_PORT}/"
            else:
                uri = f"mongodb://{Config.MONGO_HOST}:{Config.MONGO_PORT}/"

            docstore = MongoDocumentStore.from_uri(
                uri=uri,
                db_name=Config.MONGO_DATABASE,
                namespace=Config.MONGO_DOCSTORE_NAMESPACE,
            )

            self.storage_context = StorageContext.from_defaults(
                vector_store=self.vector_store,
                docstore=docstore,
            )
            logger.info(
                f"StorageContext 就绪: Milvus + Mongo({Config.MONGO_DATABASE})"
            )
        except Exception as e:
            logger.error(f"StorageContext 初始化失败，父块合并将不可用: {e}")
            self.storage_context = None

    def _initialize_embeddings(self):
        try:
            self.embed_model = self._build_llama_embed_model()

            actual_dim = len(self.embed_model.get_text_embedding("测试"))
            logger.info(f"嵌入模型初始化成功: {Config.LLM_EMBEDDING_MODEL_NAME}, 向量维度: {actual_dim}")

            if actual_dim != Config.MILVUS_VECTOR_DIM:
                logger.warning(f"向量维度不匹配! 实际({actual_dim}) != 期望({Config.MILVUS_VECTOR_DIM})")

        except Exception as e:
            logger.error(f"嵌入模型初始化失败: {e}")
            raise

    def _initialize_llm(self):
        try:
            # 官方回调在事件级别统计 token，无需手写解析 response.raw.usage
            self.token_counter = TokenCountingHandler()
            callback_manager = CallbackManager([self.token_counter])

            # 必须同时挂到全局 Settings：RouterQueryEngine 等组合引擎在构造时
            # 硬编码用 Settings.callback_manager 覆盖自身回调（源码：
            # super().__init__(callback_manager=Settings.callback_manager)），
            # 执行时又会用它去覆盖内部子组件的回调。只挂在 llm 上会被挤掉，
            # 表现为 token 统计恒为 0。
            Settings.callback_manager = callback_manager

            # OpenAILike 不校验模型名，可适配任意 OpenAI 兼容接口（如 qwen-plus）
            self.llm = OpenAILike(
                model=Config.LLM_MODEL_NAME,
                api_key=Config.LLM_API_KEY,
                api_base=Config.LLM_BASE_URL,
                temperature=0.1,
                max_tokens=800,
                context_window=128000,  # 第三方模型 tiktoken 不识别，必须显式设置
                is_chat_model=True,
                is_function_calling_model=False,
                callback_manager=callback_manager,
            )
            logger.info(f"大语言模型初始化成功: {Config.LLM_MODEL_NAME}")

        except Exception as e:
            logger.error(f"大语言模型初始化失败: {e}")
            raise

    def _initialize_vector_store(self):
        try:
            uri = f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}"
            token = f"{Config.MILVUS_USER}:{Config.MILVUS_PASSWORD}" if Config.MILVUS_USER else ""

            self.vector_store = MilvusVectorStore(
                uri=uri,
                token=token,
                db_name=Config.MILVUS_DATABASE,
                collection_name=Config.MILVUS_COLLECTION_NAME,
                dim=Config.MILVUS_VECTOR_DIM,
                text_key="content",
                embedding_field="content_vector",
                doc_id_field="id",
                similarity_metric="COSINE",
                overwrite=False,
                # 必须关闭：默认的 AsyncMilvusClient 在非 async 上下文会报
                # "no running event loop"
                use_async_client=False,
                # 不声明 output_fields 则 node.metadata 为空；
                # _node_content 让原生 query 还原 relationships，AutoMerging 依赖它
                output_fields=[
                    'chunk_id',
                    'doc_path_name',
                    'doc_type',
                    'doc_md5',
                    'doc_length',
                    '_node_content',
                    '_node_type',
                ],
            )
            logger.info(f"Milvus向量存储初始化成功: {Config.MILVUS_COLLECTION_NAME}")

        except Exception as e:
            logger.error(f"Milvus向量存储初始化失败: {e}")
            raise

    def _initialize_rerank_service(self):
        try:
            self.rerank_service = get_rerank_service()
            if self.rerank_service:
                logger.info("重排序服务初始化成功")
            else:
                logger.info("重排序服务未配置，将跳过rerank步骤")
        except Exception as e:
            logger.warning(f"重排序服务初始化失败: {e}")
            self.rerank_service = None

    def _build_retriever(self, top_k: int):
        """构建检索器：VectorIndexRetriever + AutoMergingRetriever

        AutoMergingRetriever 是 LlamaIndex 原生的父子块合并策略：
        - 用 VectorIndexRetriever 召回 top_k 个子块（叶子节点）
        - 按子块的 relationships[PARENT] 从 docstore 取父块
        - 当同一父块下的子块命中比例 > simple_ratio_thresh 时，
          用父块替换这些子块（小块检索、大块返回）
        - 命中比例不足时保留子块，避免上下文被无关父块撑大

        对比原先的自定义方案（无条件把所有子块替换成父块），
        这里的 ratio 阈值能在「上下文完整性」与「上下文膨胀」之间取得平衡。

        若 storage_context 不可用（Mongo 未就绪），则降级为普通向量检索。
        """
        from llama_index.core import VectorStoreIndex
        from llama_index.core.retrievers import AutoMergingRetriever, VectorIndexRetriever

        # 不传 storage_context：from_vector_store 内部会 pop 掉它并自建
        # （只含 vector_store）。检索只查 Milvus 的向量，不依赖 index_store。
        index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store,
            embed_model=self.embed_model,
        )

        # 不需要 filters：集合中只存 leaf nodes（子块），父块从不写入 Milvus，
        # 因此不存在「父块被误召回」的情况
        base_retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=top_k,
        )

        if self.storage_context is None:
            logger.warning("StorageContext 不可用，降级为普通向量检索（不合并父块）")
            return base_retriever

        return AutoMergingRetriever(
            vector_retriever=base_retriever,
            storage_context=self.storage_context,
            simple_ratio_thresh=0.5,
            verbose=True,
        )

    def _build_postprocessors(self, use_rerank: bool) -> list:
        """构建 NodePostprocessor 链（顺序即执行顺序）

        链路：重排序

        说明：父块合并已由 AutoMergingRetriever 在检索层完成
        （见 _build_retriever），此处只需对最终节点做 rerank。
        """
        from node_postprocessors import RerankPostprocessor

        postprocessors = []

        if use_rerank and self.rerank_service:
            postprocessors.append(
                RerankPostprocessor(rerank_service=self.rerank_service, top_n=3)
            )

        return postprocessors

    def _build_query_engine(
            self,
            top_k: int,
            use_rerank: bool = True,
    ):
        """构建 LlamaIndex 原生 RetrieverQueryEngine（response_mode='compact'）

        RetrieverQueryEngine 把「召回 + 后处理 + 提示词合成 + 调用 LLM」串成标准链路：
            query_engine.query(question) -> Response(answer, source_nodes)
        这正是 LlamaIndex 官方推荐的查询引擎用法。

        Args:
            top_k: 召回子块数量
            use_rerank: 是否启用重排序
        """
        from llama_index.core.query_engine import RetrieverQueryEngine
        from llama_index.core.response_synthesizers import get_response_synthesizer

        retriever = self._build_retriever(top_k=top_k)

        # compact：把多个节点压缩后再塞给 LLM，适合问答场景的短上下文
        synthesizer = get_response_synthesizer(
            llm=self.llm,
            response_mode="compact",
            text_qa_template=self._get_qa_template(),
        )

        return RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=synthesizer,
            node_postprocessors=self._build_postprocessors(use_rerank=use_rerank),
        )

    def _get_qa_template(self):
        """问答场景的问答提示词模板

        必须使用 LlamaIndex 官方占位符 {context_str} / {query_str}：
        Refine 与 CompactAndRefine 会按固定键名填充模板，自定义占位符
        （如 {context} / {question}）不会被替换，结果是把模板原文返回给用户。
        """
        from llama_index.core.prompts import PromptTemplate

        return PromptTemplate(self.PROMPT_TEMPLATE)

    def _build_router_engine(self, top_k: int, use_rerank: bool):
        """构建意图路由引擎：先判意图，再决定是否检索。

        三类分支：
            0 业务知识库 -> 现有 RAG 检索引擎（原样复用，一行未改）
            1 闲聊       -> 不检索，LLM 自然生成
            2 需转人工   -> 不检索，LLM 生成不生硬的引导话术

        选择器用 LLMSingleSelector 而非 Multi：多选会并行执行多个引擎
        并再调一次 LLM 汇总，成本翻倍，而本场景是单选。

        verbose 关闭：框架自身已 logger.info 输出选择结果，verbose 会
        再 print_text 一遍，与 root logger 叠加后日志出现重复行。
        """
        from llama_index.core.query_engine import RouterQueryEngine
        from llama_index.core.selectors import LLMSingleSelector
        from llama_index.core.tools import QueryEngineTool

        selector = LLMSingleSelector.from_defaults(
            llm=self.llm,
            prompt_template_str=ROUTER_SELECTOR_PROMPT,
        )

        return RouterQueryEngine(
            selector=selector,
            query_engine_tools=[
                QueryEngineTool.from_defaults(
                    query_engine=self._build_query_engine(
                        top_k=top_k, use_rerank=use_rerank
                    ),
                    description="业务知识库：凡需查阅资料才能回答的问题都归此类，"
                    "包括产品、订单、退换货、售后、价格、物流、发票等业务咨询，"
                    "以及知识库中已收录的其他主题内容",
                ),
                QueryEngineTool.from_defaults(
                    query_engine=self._build_no_retrieval_engine(
                        prompt_template=CHITCHAT_PROMPT,
                        failed_reply="您好！请问有什么可以帮您的？",
                    ),
                    description="闲聊对话：仅限问候、感谢、告别、寒暄、情绪表达等"
                    "完全不需要查阅资料的日常交流",
                ),
                QueryEngineTool.from_defaults(
                    query_engine=self._build_no_retrieval_engine(
                        prompt_template=GUIDE_PROMPT,
                        failed_reply="这个问题需要更专业的同事为您解答，我帮您转接人工可以吗？",
                    ),
                    description="超出知识库范围的业务问题：需引导客户转接人工",
                ),
            ],
            llm=self.llm,
            verbose=False,
        )

    def _build_no_retrieval_engine(self, prompt_template: str, failed_reply: str):
        """构建不检索知识库的引擎（闲聊 / 引导共用同一实现）。"""
        return NoRetrievalQueryEngine(
            llm=self.llm,
            prompt_template=prompt_template,
            failed_reply=failed_reply,
        )

    def _is_pure_greeting(self, text: str) -> bool:
        """判断是否为「纯粹」的问候/感谢/告别。

        必须整句匹配：若用包含匹配，「谢谢，那退货要几天」会因含「谢谢」
        被误判为闲聊，导致业务问题漏答。因此还加了长度上限——超过
        阈值说明句子有其他内容，交给 Router 判断。

        标点两侧都要剥（"！你好" 与 "你好！" 都算问候），故用 strip 而非 rstrip。
        """
        stripped = text.strip().lower().strip("!！。.~～,，、?？ \t\n")
        if not stripped or len(stripped) > Config.ROUTER_KEYWORD_MAX_LEN:
            return False
        return stripped in GREETING_KEYWORDS

    def _select_greeting_reply(self) -> str:
        """纯问候的统一回复（不经 LLM，0 成本）。"""
        return "您好！我是智能助手，请问有什么可以帮您的？"

    # 提示词要求 LLM 在无依据时给出的兜底话术特征词
    FALLBACK_MARKERS = ("无法找到", "没有相关", "未找到", "转接人工", "无法回答")

    def _is_fallback_answer(self, answer: str) -> bool:
        """判断是否为「知识库无相关内容」的兜底回答。

        兜底回答不进缓存：它不代表真实知识，缓存后即使补了文档，
        只要 kb_version 没变，用户就会一直拿到「找不到」。
        """
        return any(marker in answer for marker in self.FALLBACK_MARKERS)

    def query_service(self, query: str, use_rerank: bool = True) -> RAGResponse:
        """核心查询服务方法

        流程：
            0) 纯问候快路径：0 成本直接回复，不检索、不判意图
            1) 语义缓存：命中则直接返回（省掉检索 + rerank + LLM）
            2) 意图路由：业务问题走 RAG，闲聊/需转人工走不检索的 LLM 生成
            3) 仅「业务咨询」的答案回写缓存，避免闲聊与引导话术污染缓存

        Args:
            query: 用户输入的查询内容
            use_rerank: 是否使用重排序功能

        Returns:
            RAGResponse: 包含回答内容、源文档和token使用情况的响应对象
        """
        try:
            logger.info(f"🔍 开始处理查询（rerank={use_rerank}): {query}")

            if not query or not query.strip():
                return RAGResponse(
                    content="请输入有效的查询内容",
                    source_documents=[],
                    success=False,
                    error_message="查询内容为空"
                )

            # 纯问候快路径：高频且无需理解，直接回复以省掉路由与检索成本
            if Config.ROUTER_ENABLED and self._is_pure_greeting(query):
                logger.info("👋 纯问候消息，走快路径直接回复（不检索、不判意图）")
                return RAGResponse(
                    content=self._select_greeting_reply(),
                    source_documents=[],
                    success=True,
                )

            # 语义缓存：命中则跳过整条 RAG 链路
            kb_version = -1
            if self.cache_service:
                kb_version = self.cache_service.get_kb_version()
                cached_answer = self.cache_service.lookup(query, kb_version)
                if cached_answer:
                    logger.info("⚡ 命中语义缓存，直接返回")
                    return RAGResponse(
                        content=cached_answer,
                        source_documents=[],
                        success=True,
                    )

            # 构建查询引擎
            # ROUTER_ENABLED 时由 RouterQueryEngine 决定是否检索；关闭时直接走
            # RAG，等同原有行为（便于出问题时一键回退）。
            # 检索分支的链路：retriever(召回 top_k 子块 + AutoMerging 合并父块)
            #       -> node_postprocessors(rerank) -> RetrieverQueryEngine 合成答案
            initial_k = 10 if use_rerank and self.rerank_service else 3

            # 归零 token 计数（计数器挂在共享的 llm 上，需按次重置）
            self.token_counter.reset_counts()

            response = None
            if Config.ROUTER_ENABLED:
                query_engine = self._build_router_engine(
                    top_k=initial_k, use_rerank=use_rerank
                )
                logger.info(f"🧭 路由引擎就绪（top_k={initial_k}, rerank={use_rerank}）")
                try:
                    response = query_engine.query(query)
                except Exception as e:
                    # 选择器要求 LLM 严格输出编号，模型未按格式返回时框架会
                    # 直接抛 ValueError（不会自行降级）。此处退回普通检索，
                    # 避免客户因意图识别失败而收不到任何回复。
                    logger.error(f"路由引擎失败（多半是意图解析失败），降级为普通检索: {e}")

            if response is None:
                query_engine = self._build_query_engine(
                    top_k=initial_k, use_rerank=use_rerank
                )
                logger.info(f"📄 查询引擎就绪（普通检索, top_k={initial_k}, rerank={use_rerank}）")
                response = query_engine.query(query)

            source_nodes = response.source_nodes or []

            # 路由结果：0=业务知识库 1=闲聊 2=需转人工
            # （未启用路由、或路由失败降级时均为 None）
            selector_result = (response.metadata or {}).get("selector_result")
            routed_ind = selector_result.ind if selector_result is not None else None
            if routed_ind is not None:
                route_names = {0: "业务知识库", 1: "闲聊", 2: "需转人工"}
                # 选择理由由 selector 给出，排查误判时最关键的信息，
                # 关闭 verbose 后日志里不再有，故这里显式带上。
                reason = (selector_result.reason or "").strip()
                logger.info(
                    f"🧭 意图路由结果: ind={routed_ind}"
                    f"（{route_names.get(routed_ind, '未知')}）| 理由: {reason}"
                )

            answer = str(response)
            final_docs = source_nodes

            # 从官方 TokenCountingHandler 读取本次查询的 token 用量
            prompt_tokens = self.token_counter.prompt_llm_token_count
            completion_tokens = self.token_counter.completion_llm_token_count
            total_tokens = self.token_counter.total_llm_token_count

            # 更新文档引用为最终选择的文档
            source_documents = final_docs

            logger.info(f"✅ 查询完成，检索到 {len(source_documents)} 个相关文档")
            logger.info(f"📄 答案长度: {len(answer)} 字符")
            logger.info(f"📝 答案内容: {answer}")
            logger.info(f"💰 Token使用: 输入{prompt_tokens}, 输出{completion_tokens}, 总计{total_tokens}")

            # 处理源文档信息
            processed_source_docs = []
            for i, doc in enumerate(source_documents):
                try:
                    # 提取文档元数据
                    metadata = doc.node.metadata if doc.node.metadata is not None else {}
                    doc_path_name = metadata.get("doc_path_name", "")
                    # Milvus 不再单独存 doc_name，展示用名称从路径取 basename
                    doc_name = os.path.basename(doc_path_name) or f"文档{i + 1}"
                    doc_type = metadata.get("doc_type", "unknown")
                    rerank_score = metadata.get("rerank_score")

                    # 获取内容预览
                    content = doc.node.text
                    content_preview = content[:200] + "..." if len(content) > 200 else content

                    source_doc = SourceDocument(
                        doc_name=doc_name,
                        doc_path_name=doc_path_name,
                        doc_type=doc_type,
                        content_preview=content_preview,
                        similarity_score=rerank_score  # 使用rerank分数
                    )
                    processed_source_docs.append(source_doc)

                    score_info = f" (rerank: {rerank_score:.3f})" if rerank_score else ""
                    logger.info(f"📖 文档{i + 1}: {doc_name}{score_info} - {content_preview[:50]}...")

                except Exception as e:
                    logger.warning(f"处理源文档{i + 1}时出错: {e}")
                    # 添加默认文档信息
                    processed_source_docs.append(SourceDocument(
                        doc_name=f"文档{i + 1}",
                        doc_path_name="",
                        doc_type="unknown",
                        content_preview="无法获取文档信息"
                    ))

            # 构建token使用情况
            token_usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens
            )

            # 回写缓存的两个前提：
            # 1) 只缓存「业务咨询」。routed_ind 为 1/2 说明是闲聊或引导话术，
            #    缓存它们既占空间，还可能让真正的业务问题命中无关话术；
            #    为 None 表示未启用路由或路由失败已降级为检索，按业务处理。
            # 2) 不缓存兜底回答，否则补了文档、版本号未变时用户会持续拿到「找不到」
            is_business = routed_ind in (None, 0)
            if (
                self.cache_service
                and answer
                and is_business
                and not self._is_fallback_answer(answer)
            ):
                self.cache_service.store(query, answer, kb_version)

            return RAGResponse(
                content=answer if answer else "抱歉，我无法根据现有信息回答您的问题。",
                source_documents=processed_source_docs,
                token_usage=token_usage,
                success=True,
            )

        except Exception as e:
            logger.error(f"❌ 查询服务失败: {e}")
            return RAGResponse(
                content="",
                source_documents=[],
                success=False,
                error_message=f"查询过程中发生错误：{str(e)}",
            )


# 全局RAG服务实例
_rag_service_instance = None


def get_rag_service() -> Optional[RAGService]:
    """获取RAG服务实例（单例模式）"""
    global _rag_service_instance

    if _rag_service_instance is None:
        try:
            _rag_service_instance = RAGService()
            logger.info("RAG服务实例创建成功")
        except Exception as e:
            logger.error(f"RAG服务实例创建失败: {e}")
            return None

    return _rag_service_instance


if __name__ == "__main__":
    # 测试代码 - 问答 RAG 系统
    rag = get_rag_service()

    test_cases = [
        "帮我介绍一下盗窃罪",
        "我要退货，怎么办理？",
        "忘记密码了，如何重置？",
    ]

    print(100 * "=")

    for i, question in enumerate(test_cases, 1):
        print(100 * "*")
        print(f"\n=== 测试案例 {i}: {question} ===")

        response = rag.query_service(question, use_rerank=True)
        print(f"💬 回答: {response.content}")
        if response.token_usage:
            print(f"💰 Token使用: {response.token_usage.total_tokens}")
        print(f"📚 参考文档数: {len(response.source_documents)}")

    print(100 * "=")

    print("\n=== 测试经典产品咨询 ===")
    response = rag.query_service("介绍一下老人与海这本书", use_rerank=True)
    print(f"回答: {response.content}")
    print(f"源文档数量: {len(response.source_documents)}")
    if response.token_usage:
        print(f"Token使用: {response.token_usage.total_tokens}")

    for doc in response.source_documents:
        print("--------------------------------")
        print(f"源文档: {doc.doc_name}")
        print(f"相似度分数: {doc.similarity_score}")
        print(f"内容预览: {doc.content_preview[:50]}...")
