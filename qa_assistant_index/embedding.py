import os
from dotenv import load_dotenv
from logger.logging import setup_logging
from llama_index.embeddings.openai import OpenAIEmbedding

load_dotenv()

logger = setup_logging()


class EmbeddingTool:
    """封装 LlamaIndex OpenAIEmbedding 的初始化。"""

    def __init__(self):
        # 兼容多种环境变量命名（ENBEDDING_MODEL 是历史拼写错误，需保留兼容）
        self.model = (
            os.getenv("EMBEDDING_MODEL")
            or os.getenv("ENBEDDING_MODEL")
            or os.getenv("LLM_EMBEDDING_MODEL_NAME")
        )
        self.dimensions = int(os.getenv("MILVUS_VECTOR_DIM"))
        self.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("EMBEDDING_API_KEY")
        self.base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("EMBEDDING_BASE_URL")

        if not self.model or not self.dimensions:
            logger.error("Embedding工具初始化失败")
            raise ValueError("Embedding工具初始化失败")

        # mode 仅用于枚举校验（合法值只有 text_search），标注检索用途；
        # 真实模型名走 model_name —— model 参数的默认值会被它覆盖，故不传
        self.embed_model = OpenAIEmbedding(
            mode="text_search",
            api_key=self.api_key,
            api_base=self.base_url,
            dimensions=self.dimensions,
            embed_batch_size=10,
            model_name=self.model,
        )


if __name__ == "__main__":
    tool = EmbeddingTool()
    print("模型信息:", {"model": tool.model, "dimensions": tool.dimensions})
    vec = tool.embed_model.get_text_embedding("这是一个测试文档的内容。")
    print(f"向量维度: {len(vec)}（预期 {tool.dimensions}）")
    assert len(vec) == tool.dimensions, "向量维度不匹配"
    print("OK")
