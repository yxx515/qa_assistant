"""入库管道：Milvus 只存子块（向量检索），Mongo docstore 存全部节点（父块全文）。

父子关系全部走 LlamaIndex 原生 relationships，不物化扁平字段。
"""

import os
from typing import Any, Dict, List, Optional, Sequence

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import HierarchicalNodeParser
from llama_index.core.node_parser.relational.hierarchical import get_leaf_nodes
from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores.utils import node_to_metadata_dict
from llama_index.vector_stores.milvus import MilvusVectorStore

from logger.logging import setup_logging

logger = setup_logging()


class MilvusDocVectorStore(MilvusVectorStore):
    """仅覆写 add() 以适配项目的精确 schema，query() 复用原生实现。

    add() 需要覆写是因为集合用 enable_dynamic_field=False，写入字段必须与
    schema 一一对应。query() 不覆写是为了让框架读到 _node_content 后还原
    完整节点（含 relationships），AutoMergingRetriever 依赖这一点。
    """

    def node_to_row(self, node: BaseNode, embedding: Optional[List[float]] = None) -> Dict[str, Any]:
        metadata = node.metadata or {}
        if embedding is None:
            # 必须读属性而非 get_embedding()：后者在无向量时抛 ValueError
            embedding = getattr(node, "embedding", None)
        if embedding is None:
            raise ValueError(
                f"节点 {node.node_id} 无向量，不应写入 Milvus："
                "本集合只存子块（父块的全文在 Mongo docstore）"
            )

        # _node_content / _node_type 是 AutoMergingRetriever 还原父块关系的前提
        node_meta = node_to_metadata_dict(
            node, remove_text=True, text_field="content"
        )

        return {
            "doc_path_name": metadata.get("doc_path_name", ""),
            "doc_type": metadata.get("doc_type", ""),
            "doc_md5": metadata.get("doc_md5", ""),
            "doc_length": int(metadata.get("doc_length", 0) or 0),
            "content": node.get_content(metadata_mode="none"),
            "content_vector": embedding,
            "chunk_id": node.node_id,
            "_node_content": node_meta.get("_node_content", ""),
            "_node_type": node_meta.get("_node_type", ""),
        }

    def add(self, nodes: Sequence[BaseNode], **add_kwargs: Any) -> List[str]:
        """由 VectorStoreIndex(leaf_nodes, ...) 内部调用。

        传入的只有叶子节点（子块），父块因此不会写入 Milvus。
        """
        if not nodes:
            return []

        rows: List[Dict[str, Any]] = [self.node_to_row(n) for n in nodes]
        self.client.insert(collection_name=self.collection_name, data=rows)
        logger.info(f"MilvusDocVectorStore: 写入 {len(rows)} 条子块记录")
        return [n.node_id for n in nodes]


class DocumentIngestionPipeline:
    """文档入库管道。

    存储组织（StorageContext 统一管理）：
        vector_store : Milvus，只存带向量的子块
        docstore     : MongoDB，存全部节点（父块全文的唯一来源）
        index_store  : 本地文件，索引结构元数据
    """

    PARENT_CHUNK_SIZE = 2048
    CHILD_CHUNK_SIZE = 512

    def __init__(self, embedding_model=None):
        from embedding import EmbeddingTool

        self.embedding_tool = embedding_model or EmbeddingTool()

        from storage_context import build_storage_context

        self.storage_context = build_storage_context(vector_store=self._build_vector_store())
        self.vector_store = self.storage_context.vector_store
        self.docstore = self.storage_context.docstore
        self.pipeline = self._build_pipeline()

    def _build_vector_store(self) -> MilvusDocVectorStore:
        """仅创建读写句柄，建表由 MilvusAPI 负责（否则框架会用自己的 schema 建表）"""
        from llama_index.vector_stores.milvus.base import IndexManagement

        uri = f"http://{os.getenv('MILVUS_HOST')}:{os.getenv('MILVUS_PORT')}"
        token = f"{os.getenv('MILVUS_USER')}:{os.getenv('MILVUS_PASSWORD')}" if os.getenv("MILVUS_USER") else ""

        return MilvusDocVectorStore(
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
            # _node_content 让原生 query 还原完整节点（含 relationships）
            output_fields=[
                "chunk_id", "doc_path_name",
                "doc_type", "doc_md5", "doc_length",
                "_node_content", "_node_type",
            ],
            # 建表由 MilvusAPI 用精确 schema 完成，这里跳过校验
            index_management=IndexManagement.NO_VALIDATION,
            use_async_client=False,  # 非 async 上下文必须关闭，否则报 "no running event loop"
        )

    def _get_embed_model(self):
        return self.embedding_tool.embed_model

    def _build_pipeline(self) -> IngestionPipeline:
        """只做父子切分。

        不能传 vector_store：否则 run() 会把带向量的节点直接写进 Milvus，
        导致「写 Mongo」与「写 Milvus」的顺序失控。
        本链路也不生成向量，向量化由 ingest() 里的 VectorStoreIndex 负责。
        """
        return IngestionPipeline(
            transformations=[
                HierarchicalNodeParser.from_defaults(
                    chunk_sizes=[self.PARENT_CHUNK_SIZE, self.CHILD_CHUNK_SIZE],
                    chunk_overlap=128,
                ),
            ]
        )

    def ingest(self, documents: List[Document], doc_meta: Dict[str, Any]) -> int:
        """执行入库，返回节点总数。

        顺序为「先 Mongo 后 Milvus」：若 Milvus 失败，Mongo 仍有完整节点，
        该文档只是检索不到（可接受降级）；反之会出现「检索到子块但反查不到
        父块」，上下文静默缩水，更难排查。
        """
        if not documents:
            return 0

        all_nodes = self.pipeline.run(documents=documents, **doc_meta)
        if not all_nodes:
            logger.warning("管道未产出任何节点")
            return 0

        # 必须显式铺平：pipeline.run(**doc_meta) 的 kwargs 只传给 Transform，
        # 而 HierarchicalNodeParser 不写 metadata。
        # excluded_embed_metadata_keys 避免业务字段污染 embedding 文本。
        excluded_keys = list(doc_meta.keys())
        for node in all_nodes:
            node.metadata.update(doc_meta)
            node.excluded_embed_metadata_keys = excluded_keys

        self.docstore.add_documents(all_nodes, allow_update=True)
        logger.info(f"节点已写入 Mongo docstore：{len(all_nodes)} 条")

        # 只把叶子节点交给 VectorStoreIndex，父块因此天然不落 Milvus
        leaf_nodes = get_leaf_nodes(all_nodes)
        if leaf_nodes:
            VectorStoreIndex(
                leaf_nodes,
                storage_context=self.storage_context,
                embed_model=self._get_embed_model(),
            )
            logger.info(f"子块已写入 Milvus：{len(leaf_nodes)} 条")
        else:
            logger.warning("没有叶子节点，Milvus 未写入任何数据")

        # 三类存储全在服务端（Milvus / Mongo），写入即时生效，无需本地 persist

        child_count = len(leaf_nodes)
        logger.info(
            f"IngestionPipeline 完成：子块 {child_count} 条（入 Milvus）"
            f" + 父块 {len(all_nodes) - child_count} 条（仅入 Mongo）= {len(all_nodes)} 条"
        )
        return len(all_nodes)
