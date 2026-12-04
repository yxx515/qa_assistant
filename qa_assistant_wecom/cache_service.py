"""语义缓存服务：把「相似问题」的问答结果缓存在独立 Milvus 集合中。

设计要点
--------
1. **独立集合**：不复用业务集合 `MILVUS_COLLECTION`。缓存与知识块是两类数据，
   schema、生命周期、检索语义都不同，混在一起会互相污染。
2. **kb_version 失效**：入库侧每次改库都会把版本号 +1，查询时带上
   `filter: kb_version == 当前版本`。版本一变，旧缓存自然查不到，
   无需删除动作，也不需要 TTL。
3. **相似度阈值**：不是字符串相等，而是向量相似度。命中即直接返回答案，
   省掉「检索 + rerank + LLM」整条链路。
4. **不使用 Redis**：Milvus 已是现有基础设施，多引入一个中间件不值得。

缓存不可用（集合缺失、向量化失败等）时必须**降级放行**，
让请求继续走正常 RAG 链路，绝不能因为缓存异常阻断问答服务。
"""

import time
from typing import Optional

from pymongo import MongoClient, ReturnDocument
from pymilvus import DataType, MilvusClient

from config import Config
from logger.logging import setup_logging

logger = setup_logging()

# 缓存集合字段
FIELD_ID = "id"
FIELD_QUESTION = "question"
FIELD_QUESTION_VECTOR = "question_vector"
FIELD_ANSWER = "answer"
FIELD_KB_VERSION = "kb_version"
FIELD_HIT_COUNT = "hit_count"
FIELD_CREATED_AT = "created_at"
FIELD_LAST_HIT_AT = "last_hit_at"


class SemanticCacheService:
    """语义缓存的读写与失效判断。

    集合不存在时自行创建（幂等）。之所以允许这里「自建表」，
    是因为缓存的 schema 与业务集合无关，且 qa_assistant_wecom 可能先于
    qa_assistant_index 启动，不能依赖对方建表。
    """

    def __init__(self, embed_model=None):
        self.collection_name = Config.CACHE_COLLECTION_NAME
        self.threshold = Config.CACHE_SIMILARITY_THRESHOLD
        self.vector_dim = Config.MILVUS_VECTOR_DIM
        self.embed_model = embed_model
        self._available = False
        self._client: Optional[MilvusClient] = None
        self._mongo_client: Optional[MongoClient] = None  # 懒加载并复用，避免连接池泄漏

        try:
            self._client = self._build_client()
            self._ensure_collection()
            self._available = True
            logger.info(
                f"语义缓存就绪: 集合={self.collection_name}, 阈值={self.threshold}"
            )
        except Exception as e:
            logger.error(f"语义缓存初始化失败，将退回无缓存模式: {e}")
            self._available = False

    @property
    def available(self) -> bool:
        return self._available and self._client is not None

    def _build_client(self) -> MilvusClient:
        token = (
            f"{Config.MILVUS_USER}:{Config.MILVUS_PASSWORD}"
            if Config.MILVUS_USER
            else ""
        )
        return MilvusClient(
            uri=f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}",
            user=Config.MILVUS_USER,
            password=Config.MILVUS_PASSWORD,
            token=token,
            db_name=Config.MILVUS_DATABASE,
        )

    def _ensure_collection(self) -> None:
        """集合不存在则按缓存 schema 创建（create_schema + 显式索引）。

        必须显式建 schema：缓存与业务集合字段完全不同，
        交给框架自动建表会得到错误的字段集合。
        """
        if self._client.has_collection(collection_name=self.collection_name):
            logger.info(f"缓存集合 '{self.collection_name}' 已存在")
            return

        schema = self._client.create_schema(
            auto_id=True, enable_dynamic_field=False
        )
        schema.add_field(FIELD_ID, DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(FIELD_QUESTION, DataType.VARCHAR, max_length=2048)
        schema.add_field(FIELD_ANSWER, DataType.VARCHAR, max_length=65535)
        schema.add_field(FIELD_QUESTION_VECTOR, DataType.FLOAT_VECTOR, dim=self.vector_dim)
        schema.add_field(FIELD_KB_VERSION, DataType.INT64)
        schema.add_field(FIELD_HIT_COUNT, DataType.INT64)
        schema.add_field(FIELD_CREATED_AT, DataType.INT64)
        schema.add_field(FIELD_LAST_HIT_AT, DataType.INT64)

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name=FIELD_QUESTION_VECTOR,
            index_type="IVF_FLAT",
            metric_type="COSINE",
            params={"nlist": 1024},
        )

        self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        logger.info(f"缓存集合 '{self.collection_name}' 创建成功")

    def _embed(self, text: str):
        if self.embed_model is None:
            raise RuntimeError("embed_model 未注入，无法生成问题向量")
        return self.embed_model.get_text_embedding(text)

    def get_kb_version(self) -> int:
        """读取当前知识库版本号（存于 Mongo 单文档，原子递增）。

        读不到时返回 -1，表示「版本未知」。此时缓存一律不命中
        （宁可多跑一次 RAG，也不要返回可能过期的答案）。
        """
        try:
            client = self._get_mongo_client()
            if client is None:
                return -1

            doc = client[Config.MONGO_DATABASE][Config.CACHE_VERSION_COLLECTION].find_one(
                {"_id": Config.CACHE_VERSION_DOC_ID}
            )
            if not doc:
                return 0
            return int(doc.get("version", 0))
        except Exception as e:
            logger.error(f"读取知识库版本号失败: {e}")
            return -1

    def _get_mongo_client(self) -> Optional[MongoClient]:
        """懒加载并复用 MongoClient。

        必须在实例上缓存：MongoClient 自带连接池，每条消息都新建
        等于每请求新建一个连接池，旧池不被回收会耗尽 Mongo 连接数。
        """
        if self._mongo_client is None:
            user = Config.MONGO_USER
            password = Config.MONGO_PASSWORD
            if user and password:
                self._mongo_client = MongoClient(
                    host=Config.MONGO_HOST,
                    port=int(Config.MONGO_PORT),
                    username=user,
                    password=password,
                    authSource="admin",
                )
            else:
                self._mongo_client = MongoClient(
                    host=Config.MONGO_HOST, port=int(Config.MONGO_PORT)
                )
        return self._mongo_client

    def lookup(self, question: str, kb_version: int) -> Optional[str]:
        """查缓存。

        Returns:
            命中时返回缓存答案；未命中或缓存不可用时返回 None。
        """
        if not self.available or kb_version < 0:
            return None
        if not question or not question.strip():
            return None

        try:
            vector = self._embed(question)
            results = self._client.search(
                collection_name=self.collection_name,
                data=[vector],
                filter=f"{FIELD_KB_VERSION} == {kb_version}",
                limit=1,
                output_fields=[FIELD_ID, FIELD_QUESTION, FIELD_ANSWER, FIELD_HIT_COUNT],
                search_params={"metric_type": "COSINE"},
            )

            if not results or not results[0]:
                logger.info(f"缓存未命中（集合为空，版本 {kb_version}）")
                return None

            top = results[0][0]
            score = float(top.get("distance", 0.0))
            entity = top.get("entity", {}) or {}

            if score < self.threshold:
                logger.info(
                    f"缓存未命中（相似度 {score:.4f} < 阈值 {self.threshold}）"
                    f" 最接近: {str(entity.get(FIELD_QUESTION, ''))[:40]}"
                )
                return None

            self._increase_hit_count(entity.get(FIELD_ID))
            logger.info(
                f"缓存命中（相似度 {score:.4f}）问题: {str(entity.get(FIELD_QUESTION, ''))[:40]}"
            )
            return entity.get(FIELD_ANSWER)

        except Exception as e:
            logger.error(f"缓存查询失败，降级走 RAG: {e}")
            return None

    def store(self, question: str, answer: str, kb_version: int) -> bool:
        """写缓存。kb_version < 0（版本未知）时不写，避免写入无法失效的数据。"""
        if not self.available or kb_version < 0:
            return False
        if not question or not question.strip() or not answer or not answer.strip():
            return False

        try:
            vector = self._embed(question)
            now = int(time.time())
            self._client.insert(
                collection_name=self.collection_name,
                data=[
                    {
                        FIELD_QUESTION: question,
                        FIELD_QUESTION_VECTOR: vector,
                        FIELD_ANSWER: answer,
                        FIELD_KB_VERSION: kb_version,
                        FIELD_HIT_COUNT: 0,
                        FIELD_CREATED_AT: now,
                        FIELD_LAST_HIT_AT: 0,
                    }
                ],
            )
            logger.info(f"缓存已写入（版本 {kb_version}）: {question[:40]}")
            return True

        except Exception as e:
            logger.error(f"缓存写入失败（不影响本次回答）: {e}")
            return False

    def _increase_hit_count(self, cache_id) -> None:
        """命中次数 +1，并记录最后命中时间（供后续分析缓存质量）。

        Milvus 没有字段级自增，且集合 enable_dynamic_field=False 时
        upsert 必须给全字段，因此要先 query 出整行再回写。
        失败只记 debug 日志，绝不影响本次回答。
        """
        if cache_id is None:
            return
        try:
            rows = self._client.query(
                collection_name=self.collection_name,
                filter=f"{FIELD_ID} == {cache_id}",
                output_fields=[
                    FIELD_ID, FIELD_QUESTION, FIELD_QUESTION_VECTOR, FIELD_ANSWER,
                    FIELD_KB_VERSION, FIELD_HIT_COUNT, FIELD_CREATED_AT,
                ],
                limit=1,
            )
            if not rows:
                return

            # id 必须显式带回：集合是 auto_id=True，upsert 缺主键会新增一行而非更新
            row = rows[0]
            row[FIELD_HIT_COUNT] = int(row.get(FIELD_HIT_COUNT, 0) or 0) + 1
            row[FIELD_LAST_HIT_AT] = int(time.time())
            self._client.upsert(collection_name=self.collection_name, data=[row])

        except Exception as e:
            logger.debug(f"更新缓存命中信息失败: {e}")
