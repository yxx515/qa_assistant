"""
企业微信回调服务配置文件
"""

import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """配置类"""
    
    # 企业微信基础配置
    CORP_ID = os.getenv('CORP_ID')
    TOKEN = os.getenv('TOKEN')
    ENCODING_AES_KEY = os.getenv('ENCODING_AES_KEY')
    
    # 应用配置
    APP_SECRET = os.getenv('APP_SECRET')  # 应用密钥，用于主动调用API
    AGENT_ID = os.getenv('AGENT_ID')     # 应用ID
    
    
    # 服务器配置
    HOST = os.getenv('HOST')
    PORT = int(os.getenv('PORT'))
    DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'
    
    # 数据库配置
    DATABASE_PATH = os.getenv('DATABASE_PATH')
    
    # 回复配置
    MAX_REPLY_LENGTH = 2048  # 单条回复最大长度

    # MongoDB配置（docstore：父块全文与父子关系，Milvus 只存子块）
    MONGO_HOST = os.getenv('MONGO_HOST', '127.0.0.1')
    MONGO_PORT = os.getenv('MONGO_PORT', '27017')
    MONGO_USER = os.getenv('MONGO_USER')
    MONGO_PASSWORD = os.getenv('MONGO_PASSWORD')
    MONGO_DATABASE = os.getenv('MONGO_DATABASE', 'qa_assistant_docstore')
    MONGO_DOCSTORE_NAMESPACE = os.getenv('MONGO_DOCSTORE_NAMESPACE', 'qa_assistant')

    # Milvus配置
    MILVUS_HOST = os.getenv('MILVUS_HOST')
    MILVUS_PORT = int(os.getenv('MILVUS_PORT'))
    MILVUS_USER = os.getenv('MILVUS_USER')
    MILVUS_PASSWORD = os.getenv('MILVUS_PASSWORD')
    MILVUS_DATABASE = os.getenv('MILVUS_DATABASE')
    MILVUS_COLLECTION_NAME = os.getenv('MILVUS_COLLECTION')  # 默认集合名称
    MILVUS_INDEX_TYPE = os.getenv('MILVUS_INDEX_TYPE')
    MILVUS_VECTOR_DIM = int(os.getenv('MILVUS_VECTOR_DIM'))

    # LLM配置
    LLM_MODEL_NAME = os.getenv('LLM_MODEL_NAME')
    LLM_API_KEY = os.getenv('LLM_API_KEY')
    LLM_BASE_URL = os.getenv('LLM_BASE_URL')

    # LLM Embedding配置
    LLM_EMBEDDING_MODEL_NAME = os.getenv('LLM_EMBEDDING_MODEL_NAME')
    LLM_EMBEDDING_API_KEY = os.getenv('LLM_EMBEDDING_API_KEY')
    LLM_EMBEDDING_BASE_URL = os.getenv('LLM_EMBEDDING_BASE_URL')

    # Rerank服务配置
    RERANK_PROVIDER = os.getenv('RERANK_PROVIDER')  # dashscope 或 siliconflow
    RERANK_API_KEY = os.getenv('RERANK_API_KEY')
    RERANK_MODEL_NAME = os.getenv('RERANK_MODEL_NAME')  # 百炼: gte-rerank-v2, 硅基: BAAI/bge-reranker-v2-m3
    RERANK_ENDPOINT = os.getenv('RERANK_ENDPOINT')  # 自定义API端点

    # 语义缓存配置
    CACHE_ENABLED = os.getenv('CACHE_ENABLED', 'true').lower() == 'true'
    CACHE_COLLECTION_NAME = os.getenv('CACHE_COLLECTION', 'qa_assistant_qa_cache')
    # 相似度命中阈值：过高省不下什么，过低会答错（如「退货」命中「换货」）
    CACHE_SIMILARITY_THRESHOLD = float(os.getenv('CACHE_SIMILARITY_THRESHOLD', '0.93'))
    # 版本号存在 Mongo 单文档，入库侧 $inc 递增，检索侧 filter 比对
    CACHE_VERSION_COLLECTION = os.getenv('CACHE_VERSION_COLLECTION', 'kb_version')
    CACHE_VERSION_DOC_ID = 'kb'

    # 意图路由配置（闲聊/业务分流）
    # 出问题时置 false 即退回「无条件检索」的原有行为
    ROUTER_ENABLED = os.getenv('ROUTER_ENABLED', 'true').lower() == 'true'
    # 短消息最长字数：超过此长度不再走关键词快路径，避免「谢谢，那退货要几天」
    # 这类带业务内容的句子被误判
    ROUTER_KEYWORD_MAX_LEN = int(os.getenv('ROUTER_KEYWORD_MAX_LEN', '8'))

# 功能配置
class FeatureConfig:
    """功能配置"""
    
    # 支持的消息类型
    SUPPORTED_MESSAGE_TYPES = [
        'text', 'image', 'voice', 'video', 'file', 'location', 'link'
    ]
    
    # 支持的事件类型
    SUPPORTED_EVENT_TYPES = [
        'subscribe', 'unsubscribe', 'LOCATION', 'CLICK'
    ]
    