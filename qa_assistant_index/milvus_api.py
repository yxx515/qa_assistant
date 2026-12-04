from enum import Enum
from pymilvus import MilvusClient, DataType
import os
from dotenv import load_dotenv
from logger.logging import setup_logging

load_dotenv()

logger = setup_logging()


class MilvusDocumentField(str, Enum):
    ID = "id" # 主键ID
    DOC_PATH_NAME = "doc_path_name" # 文档路径（含名字，doc_name 由它取 basename 得到）
    DOC_TYPE = "doc_type" # 文档类型
    DOC_MD5 = "doc_md5" # 文档MD5
    DOC_LENGTH = "doc_length" # 文档字节数
    CONTENT = "content" # 文档分段内容
    CONTENT_VECTOR = "content_vector" # 分段内容向量
    CHUNK_ID = "chunk_id" # 块唯一ID（即 LlamaIndex 原生 node_id）
    NODE_CONTENT = "_node_content" # LlamaIndex 节点完整 JSON（用于还原 relationships）
    NODE_TYPE = "_node_type" # 节点类型（TextNode 等）

class MilvusAPI:
    def __init__(self):
        """初始化Milvus客户端连接"""
        self.database_name = os.getenv("MILVUS_DATABASE")
        self.collection_name = os.getenv("MILVUS_COLLECTION") 
        self.index_name = os.getenv("MILVUS_INDEX_NAME")
        self.vector_dim = int(os.getenv("MILVUS_VECTOR_DIM")) 
        
        if not self.database_name or not self.collection_name or not self.index_name or not self.vector_dim:
            logger.error("Milvus配置错误")
            raise ValueError("Milvus配置错误")

        # MongoDB 配置（docstore：节点全文与父子关系）
        self.mongo_database = os.getenv("MONGO_DATABASE", "qa_assistant_docstore")
        self.mongo_namespace = os.getenv("MONGO_DOCSTORE_NAMESPACE", "qa_assistant")
        self._mongo_client = None  # 懒加载，避免只用 Milvus 时也建 Mongo 连接

        # 知识库版本号：语义缓存靠它失效。存 Mongo 单文档而非内存变量，
        # 因为 qa_assistant_index 与 qa_assistant_wecom 是两个进程，必须共享同一个值。
        self.cache_collection_name = os.getenv("CACHE_COLLECTION", "qa_assistant_qa_cache")
        self.version_collection = os.getenv("CACHE_VERSION_COLLECTION", "kb_version")
        self.version_doc_id = "kb"

        self.client = MilvusClient(
            uri=f"http://{os.getenv('MILVUS_HOST')}:{os.getenv('MILVUS_PORT')}",
            user=os.getenv('MILVUS_USER'),
            password=os.getenv('MILVUS_PASSWORD'),
            db_name=self.database_name
        )

        if not self._initialize():
            logger.error("Milvus初始化失败")
            raise ValueError("Milvus初始化失败")

        # 缓存集合与业务集合并列建表，确保 qa_assistant_wecom 启动时集合一定存在
        self._create_cache_collection_if_not_exists()

    def _get_mongo_client(self):
        """获取并复用 MongoClient（懒加载）。

        必须在实例上缓存：MongoClient 自带连接池，每次新建会耗尽连接。
        """
        if self._mongo_client is None:
            try:
                from pymongo import MongoClient

                host = os.getenv("MONGO_HOST", "127.0.0.1")
                port = int(os.getenv("MONGO_PORT", "27017"))
                user = os.getenv("MONGO_USER")
                password = os.getenv("MONGO_PASSWORD")

                if user and password:
                    self._mongo_client = MongoClient(
                        host=host, port=port, username=user, password=password,
                        authSource="admin",
                    )
                else:
                    self._mongo_client = MongoClient(host=host, port=port)

                self._mongo_client.admin.command("ping")
                logger.info(f"MongoDB 已连接: {self.mongo_database}")
            except Exception as e:
                logger.error(f"MongoDB 连接失败: {e}")
                self._mongo_client = None
                return None

        return self._mongo_client

    def _create_collection_if_not_exists(self) -> bool:
        """用精确 schema 建集合（enable_dynamic_field=False）。

        必须由本类建表：交给 LlamaIndex 自动建表会丢失 max_length 等约束，
        且会与 doc_id_field="id" 冲突（主键重复定义）。
        """
        try:
            if self.client.has_collection(collection_name=self.collection_name):
                logger.info(f"集合 '{self.collection_name}' 已存在")
                return True

            schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
            schema.add_field(MilvusDocumentField.ID.value, DataType.INT64,
                             is_primary=True, auto_id=True)
            schema.add_field(MilvusDocumentField.DOC_PATH_NAME.value, DataType.VARCHAR, max_length=1000)
            schema.add_field(MilvusDocumentField.DOC_TYPE.value, DataType.VARCHAR, max_length=50)
            schema.add_field(MilvusDocumentField.DOC_MD5.value, DataType.VARCHAR, max_length=32)
            schema.add_field(MilvusDocumentField.DOC_LENGTH.value, DataType.INT64)
            schema.add_field(MilvusDocumentField.CONTENT.value, DataType.VARCHAR, max_length=65535)
            schema.add_field(MilvusDocumentField.CONTENT_VECTOR.value, DataType.FLOAT_VECTOR,
                             dim=self.vector_dim)
            # 原生 node_id（UUID 36 位），留余量到 64
            schema.add_field(MilvusDocumentField.CHUNK_ID.value, DataType.VARCHAR, max_length=64)
            # _node_content 让原生 query 还原 relationships，AutoMergingRetriever 依赖它。
            # 注意：无 parent_id 字段——父块从不写入本集合，无需过滤。
            schema.add_field(MilvusDocumentField.NODE_CONTENT.value, DataType.VARCHAR, max_length=65535)
            schema.add_field(MilvusDocumentField.NODE_TYPE.value, DataType.VARCHAR, max_length=64)

            self.client.create_collection(collection_name=self.collection_name, schema=schema)
            logger.info(f"集合 '{self.collection_name}' 创建成功")
            return True

        except Exception as e:
            logger.error(f"创建集合失败: {e}")
            return False

    def _create_cache_collection_if_not_exists(self) -> bool:
        """建语义缓存集合 `qa_assistant_qa_cache`（与业务集合独立）。

        独立集合的理由：缓存存的是「问题→答案」，与知识块 schema 无交集；
        生命周期也不同（随 kb_version 整体失效）。
        """
        try:
            if self.client.has_collection(collection_name=self.cache_collection_name):
                logger.info(f"缓存集合 '{self.cache_collection_name}' 已存在")
                return True

            schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
            schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
            schema.add_field("question", DataType.VARCHAR, max_length=2048)
            schema.add_field("answer", DataType.VARCHAR, max_length=65535)
            schema.add_field("question_vector", DataType.FLOAT_VECTOR, dim=self.vector_dim)
            schema.add_field("kb_version", DataType.INT64)
            schema.add_field("hit_count", DataType.INT64)
            schema.add_field("created_at", DataType.INT64)
            schema.add_field("last_hit_at", DataType.INT64)

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="question_vector",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 1024},
            )

            self.client.create_collection(
                collection_name=self.cache_collection_name,
                schema=schema,
                index_params=index_params,
            )
            logger.info(f"缓存集合 '{self.cache_collection_name}' 创建成功")
            return True

        except Exception as e:
            logger.error(f"创建缓存集合失败: {e}")
            return False

    def get_kb_version(self) -> int:
        """读取当前知识库版本号；无记录时返回 0。"""
        try:
            client = self._get_mongo_client()
            if client is None:
                return -1

            doc = client[self.mongo_database][self.version_collection].find_one(
                {"_id": self.version_doc_id}
            )
            return int(doc.get("version", 0)) if doc else 0

        except Exception as e:
            logger.error(f"读取知识库版本号失败: {e}")
            return -1

    def bump_kb_version(self) -> int:
        """知识库变更后版本号 +1，使旧语义缓存整体失效。

        用 Mongo `$inc` 保证原子性（并发入库不会丢更新）。
        递增失败返回 -1，调用方据此告警，但不回滚入库
        ——入库成功是主目标，缓存失效是附加动作。
        """
        try:
            from pymongo import ReturnDocument

            client = self._get_mongo_client()
            if client is None:
                return -1

            result = client[self.mongo_database][self.version_collection].find_one_and_update(
                {"_id": self.version_doc_id},
                {"$inc": {"version": 1}},
                upsert=True,
                # 必须传枚举：传 True 会被当作 BEFORE，日志里的版本号会比实际小 1
                return_document=ReturnDocument.AFTER,
            )
            new_version = int(result.get("version", 1))
            logger.info(f"知识库版本号已更新为 {new_version}（旧语义缓存失效）")
            return new_version

        except Exception as e:
            logger.error(f"更新知识库版本号失败（旧缓存将无法自动失效）: {e}")
            return -1

    def _create_index_if_not_exists(self) -> bool:
        try:
            if self.index_name in self.client.list_indexes(collection_name=self.collection_name):
                logger.info(f"索引 '{self.index_name}' 已存在")
                return True

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name=MilvusDocumentField.CONTENT_VECTOR.value,
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 1024}
            )
            self.client.create_index(collection_name=self.collection_name, index_params=index_params)
            logger.info(f"索引 '{self.index_name}' 创建成功")
            return True

        except Exception as e:
            logger.error(f"创建索引失败: {e}")
            return False

    def _load_collection(self) -> bool:
        try:
            self.client.load_collection(collection_name=self.collection_name)
            logger.info(f"集合 '{self.collection_name}' 加载成功")
            return True
        except Exception as e:
            logger.error(f"加载集合失败: {e}")
            return False

    def _initialize(self) -> bool:
        logger.info("开始初始化Milvus...")
        if not self._create_collection_if_not_exists():
            return False
        if not self._create_index_if_not_exists():
            return False
        if not self._load_collection():
            return False
        logger.info("Milvus初始化完成!")
        return True

    def check_document_exists(self, doc_path_name: str) -> bool:
        try:
            self._load_collection()
            results = self.client.query(
                collection_name=self.collection_name,
                filter=f'doc_path_name == "{doc_path_name}"',
                output_fields=[MilvusDocumentField.ID.value],
                limit=1
            )
            return len(results) > 0

        except Exception as e:
            logger.error(f"检查文档是否存在失败: {e}")
            raise e

    def delete_existing_document(self, doc_path_name: str) -> bool:
        """删除 Milvus 中该文档的全部子块记录。"""
        try:
            if not doc_path_name or not doc_path_name.strip():
                logger.error("错误: 文档路径名不能为空，拒绝执行删除操作")
                return False

            self.client.delete(
                collection_name=self.collection_name,
                filter=f'doc_path_name == "{doc_path_name}"'
            )
            # 必须 flush：否则 force_update 的「先删后写」会出现新旧数据并存
            self.client.flush(collection_name=self.collection_name)

            logger.info(f"已删除 Milvus 记录: {doc_path_name}")
            return True

        except Exception as e:
            logger.error(f"删除 Milvus 记录失败: {e}")
            raise e

    def delete_docstore_nodes(self, doc_path_name: str) -> int:
        """删除 Mongo docstore 中该文档的全部节点（父块 + 子块），返回节点数。

        必须用官方 delete_ref_doc 而非手工 delete_many：
        docstore 有三张表（data / metadata / ref_doc_info），
        手工删只会清 data，后两张表会持续累积孤儿记录。

        只删 Milvus 不删 Mongo 也不行：父块全文只存在于 Mongo，
        会变成永不可达的孤儿数据，在后台显示为重复内容。
        """
        if not doc_path_name or not doc_path_name.strip():
            logger.error("错误: 文档路径名不能为空，拒绝执行删除操作")
            return -1

        try:
            from storage_context import build_docstore

            store = build_docstore()
            coll = store._kvstore._db[store._node_collection]
            query = {"__data__.metadata.doc_path_name": doc_path_name}

            # relationships."1" 即 NodeRelationship.SOURCE，指向源文档
            ref_doc_ids = [
                rid for rid in coll.distinct("__data__.relationships.1.node_id", query)
                if rid
            ]
            node_count = coll.count_documents(query)

            for rid in ref_doc_ids:
                store.delete_ref_doc(rid, raise_error=False)

            logger.info(
                f"已删除 docstore 记录: {doc_path_name} "
                f"({node_count} 个节点, {len(ref_doc_ids)} 个源文档)"
            )
            return node_count

        except Exception as e:
            logger.error(f"删除 docstore 记录失败: {e}")
            return -1

    def delete_document_completely(self, doc_path_name: str) -> bool:
        """Milvus（子块）+ Mongo docstore（父块与子块）两侧一起删。

        供「MinIO 删除事件」与「force_update 重入库」复用，避免孤儿数据。
        """
        milvus_ok = self.delete_existing_document(doc_path_name)
        mongo_count = self.delete_docstore_nodes(doc_path_name)

        if not milvus_ok or mongo_count < 0:
            logger.error(
                f"文档清理不完整 [{doc_path_name}]："
                f"Milvus={'成功' if milvus_ok else '失败'}，"
                f"Mongo={'失败' if mongo_count < 0 else f'{mongo_count} 条'}"
            )
            return False

        logger.info(f"文档已完整清理: {doc_path_name}（Mongo 清理 {mongo_count} 条）")
        return True

    def get_all_documents(self) -> list:
        """所有已入库文档的去重清单：[{"doc_path_name": ...}, ...]"""
        try:
            self._load_collection()
            results = self.client.query(
                collection_name=self.collection_name,
                filter='',
                output_fields=[MilvusDocumentField.DOC_PATH_NAME.value],
                limit=16384
            )
            paths = {
                r.get('doc_path_name', '')
                for r in results
                if r.get('doc_path_name')
            }
            return [{"doc_path_name": p} for p in sorted(paths)]

        except Exception as e:
            logger.error(f"获取文档清单失败: {e}")
            return []

    def flush_collection(self) -> bool:
        try:
            self.client.flush(collection_name=self.collection_name)
            logger.info(f"集合 '{self.collection_name}' 刷新成功")
            return True
        except Exception as e:
            logger.error(f"刷新集合失败: {e}")
            return False

    def get_collection_info(self):
        try:
            return self.client.describe_collection(collection_name=self.collection_name)
        except Exception as e:
            logger.error(f"获取集合信息失败: {e}")
            return None


if __name__ == "__main__":
    info = MilvusAPI().get_collection_info()
    if info:
        print("集合信息:")
        print(info)
