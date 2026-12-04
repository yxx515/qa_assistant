"""StorageContext 统一组织三类存储，全部落服务端存储、不做本地持久化：

    vector_store : Milvus，仅子块的向量 + 业务标量字段
    docstore     : MongoDB
    index_store  : MongoDB（官方 KVIndexStore + MongoDBKVStore）

入库（qa_assistant_index）与检索（qa_assistant_wecom）是独立部署的服务，不共享文件系统，
因此三类存储都必须放在两边都能访问的地方，不能落本地文件。
"""

import os

from dotenv import load_dotenv
from llama_index.core import StorageContext
from llama_index.core.storage.index_store.keyval_index_store import KVIndexStore
from llama_index.vector_stores.milvus import MilvusVectorStore

from logger.logging import setup_logging

load_dotenv()

logger = setup_logging()

# MongoDB 配置（docstore 与 index_store 共用同一 database，靠集合名区分）
MONGO_DB_NAME = os.getenv("MONGO_DATABASE", "qa_assistant_docstore")
MONGO_NAMESPACE = os.getenv("MONGO_DOCSTORE_NAMESPACE", "qa_assistant")

# index_store 的集合后缀。
# 必须显式指定：KVIndexStore 默认集合名是 "{namespace}/data"，
# 与 MongoDocumentStore 的节点集合完全相同，不加后缀会互相覆盖。
INDEX_STORE_SUFFIX = "_indexstore"


def get_mongo_uri() -> str:
    host = os.getenv("MONGO_HOST", "127.0.0.1")
    port = os.getenv("MONGO_PORT", "27017")
    user = os.getenv("MONGO_USER")
    password = os.getenv("MONGO_PASSWORD")

    if user and password:
        return f"mongodb://{user}:{password}@{host}:{port}/"
    return f"mongodb://{host}:{port}/"


def build_milvus_vector_store() -> MilvusVectorStore:
    """只创建读写句柄，不负责建表。

    index_management 必须为 NO_VALIDATION：集合由 MilvusAPI 用精确 schema
    创建（如 content 的 max_length），交给框架建表会丢失这些约束。
    """
    from llama_index.vector_stores.milvus.base import IndexManagement

    uri = f"http://{os.getenv('MILVUS_HOST')}:{os.getenv('MILVUS_PORT')}"
    token = (
        f"{os.getenv('MILVUS_USER')}:{os.getenv('MILVUS_PASSWORD')}"
        if os.getenv("MILVUS_USER")
        else None
    )

    return MilvusVectorStore(
        uri=uri,
        token=token,
        db_name=os.getenv("MILVUS_DATABASE"),
        collection_name=os.getenv("MILVUS_COLLECTION"),
        dim=int(os.getenv("MILVUS_VECTOR_DIM")),
        text_key="content",
        embedding_field="content_vector",
        doc_id_field="id",
        similarity_metric="COSINE",
        overwrite=False,
        output_fields=[
            "chunk_id", "doc_path_name",
            "doc_type", "doc_md5", "doc_length",
            "_node_content", "_node_type",
        ],
        index_management=IndexManagement.NO_VALIDATION,  # 建表由 MilvusAPI 负责
        use_async_client=False,  # 非 async 上下文必须关闭，否则报 "no running event loop"
    )


def build_docstore():
    """MongoDocumentStore 无需 persist：add_documents 直接写入 MongoDB。"""
    from llama_index.storage.docstore.mongodb import MongoDocumentStore

    try:
        store = MongoDocumentStore.from_uri(
            uri=get_mongo_uri(),
            db_name=MONGO_DB_NAME,
            namespace=MONGO_NAMESPACE,
        )
        logger.info(f"MongoDocumentStore 已连接: {MONGO_DB_NAME}/{MONGO_NAMESPACE}")
        return store
    except Exception as e:
        logger.error(f"MongoDocumentStore 连接失败: {e}")
        raise


def build_index_store() -> KVIndexStore:
    """官方 KVIndexStore + MongoDBKVStore，写入即时生效、无需 persist。

    collection_suffix 必须传，否则集合名会与 docstore 的节点集合撞车。
    """
    from llama_index.storage.kvstore.mongodb import MongoDBKVStore

    try:
        kvstore = MongoDBKVStore.from_uri(uri=get_mongo_uri(), db_name=MONGO_DB_NAME)
        store = KVIndexStore(
            kvstore=kvstore,
            namespace=MONGO_NAMESPACE,
            collection_suffix=INDEX_STORE_SUFFIX,
        )
        logger.info(f"KVIndexStore 已连接: {MONGO_DB_NAME}/{store._collection}")
        return store
    except Exception as e:
        logger.error(f"KVIndexStore 连接失败: {e}")
        raise


def build_storage_context(vector_store=None) -> StorageContext:
    """构建统一的 StorageContext（vector_store / docstore / index_store 全落服务端）。

    Args:
        vector_store: 自定义向量存储；不传时使用默认的 MilvusVectorStore
    """
    return StorageContext.from_defaults(
        vector_store=vector_store or build_milvus_vector_store(),
        docstore=build_docstore(),
        index_store=build_index_store(),
    )
