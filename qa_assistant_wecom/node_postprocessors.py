"""
自定义 LlamaIndex NodePostprocessor 组件集

NodePostprocessor 是 LlamaIndex 检索后的标准后处理插件：
    在 retriever 召回节点之后、交给 LLM 合成答案之前，对节点做过滤/重排。

本模块只保留一件事：
    RerankPostprocessor —— 调用外部 rerank 服务（百炼/硅基流动）重排

说明：父块反查已改用 LlamaIndex 原生的 AutoMergingRetriever
     （见 rag_service._build_retriever），不再需要自定义 Postprocessor。
     父块从不写入 Milvus（只写 leaf nodes），故无需任何过滤条件。
"""

import logging
from typing import Any, List, Optional

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

logger = logging.getLogger(__name__)


class RerankPostprocessor(BaseNodePostprocessor):
    """重排序后处理器（封装外部 rerank 服务）

    把项目原有的 RerankService（百炼/硅基流动）接入 LlamaIndex 标准 Postprocessor 接口，
    串进 node_postprocessors 列表，对检索结果做精排。
    """

    rerank_service: Any = None
    top_n: int = 3

    @classmethod
    def class_name(cls) -> str:
        return "RerankPostprocessor"

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        if not nodes or self.rerank_service is None or len(nodes) <= 1:
            return nodes[: self.top_n] if nodes else nodes
        if query_bundle is None:
            return nodes

        query = query_bundle.query_str
        doc_contents = [n.node.get_content() for n in nodes]

        response = self.rerank_service.rerank_documents(
            query=query,
            documents=doc_contents,
            top_n=min(self.top_n, len(nodes)),
        )

        if not response.success:
            logger.warning(f"重排序失败，使用原始检索结果: {response.error_message}")
            return nodes[: self.top_n]

        reranked: List[NodeWithScore] = []
        for rerank_doc in response.documents:
            if 0 <= rerank_doc.index < len(nodes):
                original = nodes[rerank_doc.index]
                if original.node.metadata is not None:
                    original.node.metadata["rerank_score"] = rerank_doc.relevance_score
                reranked.append(original)

        logger.info(f"RerankPostprocessor: {len(nodes)} 个候选 -> {len(reranked[:self.top_n])} 个最终文档")
        return reranked[: self.top_n]
