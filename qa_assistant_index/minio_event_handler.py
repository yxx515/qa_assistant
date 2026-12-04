import json
from datetime import datetime
from typing import Dict, Any
import os
from dotenv import load_dotenv

from minio import Minio
from parser.simple_object_parser import SimpleObjectParser
from embedding import EmbeddingTool
from milvus_api import MilvusAPI
from logger.logging import setup_logging

load_dotenv()

logger = setup_logging()


# Minio 配置
MINIO_BUCKET = os.getenv('MINIO_BUCKET')
MINIO_ENDPOINT = os.getenv('MINIO_ENDPOINT')
MINIO_ACCESS_KEY = os.getenv('MINIO_ACCESS_KEY')
MINIO_SECRET_KEY = os.getenv('MINIO_SECRET_KEY')
MINIO_REGION = os.getenv('MINIO_REGION')
MINIO_USE_VIRTUAL_HOST = os.getenv('MINIO_USE_VIRTUAL_HOST', 'false').lower() == 'true'
MINIO_USE_SSL = os.getenv('MINIO_USE_SSL', 'false').lower() == 'true'

## 获取MinIO客户端
def _get_minio_client() -> Minio:
    client = Minio(
        endpoint=MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_USE_SSL,
        region=MINIO_REGION,
    )

    if MINIO_USE_VIRTUAL_HOST:
        client.enable_virtual_style_endpoint()
        
    return client

class MinioEventHandler:
    """Minio事件监听器"""
    
    def __init__(self, bucket_name: str = None):
        self.bucket_name = bucket_name or os.getenv("MINIO_BUCKET", "qa-assistant")
        self.minio_client = _get_minio_client()

        logger.info("初始化解析器...")
        self.parser: SimpleObjectParser = SimpleObjectParser(minio_client=self.minio_client)

        # MilvusAPI 同时负责建表，必须先于 IngestionPipeline 初始化
        logger.info("初始化Milvus...")
        self.milvus_api: MilvusAPI = MilvusAPI()

        logger.info("测试embedding工具...")
        self.embedding_tool: EmbeddingTool = EmbeddingTool()

        logger.info("初始化入库管道（IngestionPipeline）...")
        from ingestion_pipeline import DocumentIngestionPipeline
        self.ingestion_pipeline = DocumentIngestionPipeline(embedding_model=self.embedding_tool)

        logger.info("所有组件初始化完成！")
    
    def _extract_event_info(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        从事件数据中提取关键信息
        
        Args:
            event_data (Dict[str, Any]): 事件数据
            
        Returns:
            Dict[str, Any]: 提取的信息
        """
        try:

            #logger.info(f"event_data: {event_data}")
            logger.info(f"数据: {json.dumps(event_data, ensure_ascii=False, indent=2)}")

            record = event_data.get('Records', [{}])[0]
            s3_info = record.get('s3', {})
            
            return {
                'event_name': record.get('eventName', ''),
                'event_time': record.get('eventTime', ''),
                'bucket_name': s3_info.get('bucket', {}).get('name', ''),
                'object_name': s3_info.get('object', {}).get('key', ''),
                'object_size': s3_info.get('object', {}).get('size', 0),
                'content_type': s3_info.get('object', {}).get('contentType', ''),
                'etag': s3_info.get('object', {}).get('eTag', ''),
            }
        except Exception as e:
            logger.error(f"提取事件信息失败: {e}")
            return {}
    
    def _handle_object_created(self, event_info: Dict[str, Any]):
        """
        处理对象创建事件
        
        Args:
            event_info (Dict[str, Any]): 事件信息
        """
        try:
            bucket_name = event_info['bucket_name']
            object_name = event_info['object_name']
            
            logger.info(f"\n=== 处理新增对象: {bucket_name}/{object_name} ===")
            logger.info(f"对象大小: {event_info['object_size']} 字节")
            logger.info(f"内容类型: {event_info['content_type']}")
            
            # 直接调用_process_single_object方法处理
            self._process_single_object(bucket_name, object_name, force_update=True)
            
        except Exception as e:
            logger.error(f"处理对象创建事件失败: {e}")
    
    def _handle_object_deleted(self, event_info: Dict[str, Any]):
        """
        处理对象删除事件
        
        Args:
            event_info (Dict[str, Any]): 事件信息
        """
        try:
            bucket_name = event_info['bucket_name']
            object_name = event_info['object_name']
            doc_path_name = object_name  # 不再包含bucket_name前缀
            
            logger.info(f"\n=== 处理删除对象: {bucket_name}/{object_name} ===")
            
            # 完整删除：Milvus（子块）+ Mongo docstore（父块与子块）
            # 只删 Milvus 会让 Mongo 中的父块变成孤儿数据
            logger.info("从 Milvus 与 Mongo 中删除相关记录...")
            
            if self.milvus_api.delete_document_completely(doc_path_name):
                logger.info(f"成功删除文档记录: {doc_path_name}")
                # 知识库已变更，递增版本号让旧语义缓存整体失效
                if self.milvus_api.bump_kb_version() < 0:
                    logger.warning("版本号递增失败，语义缓存可能返回过期答案")
            else:
                logger.error(f"删除文档记录失败（可能存在残留数据）: {doc_path_name}")
            
        except Exception as e:
            logger.exception(f"处理对象删除事件失败: {e}")
    
    def _process_event(self, event_data: Dict[str, Any]):
        """
        处理单个事件
        
        Args:
            event_data (Dict[str, Any]): 事件数据
        """
        try:
            # 提取事件信息
            event_info = self._extract_event_info(event_data)
            if not event_info:
                logger.error("无法提取事件信息，跳过处理")
                return
            
            event_name = event_info['event_name']
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            logger.info(f"\n[{timestamp}] 收到事件: {event_name}")
            logger.info(f"对象: {event_info['bucket_name']}/{event_info['object_name']}")
            
            # 根据事件类型进行处理
            if 'ObjectCreated' in event_name:
                self._handle_object_created(event_info)
            elif 'ObjectRemoved' in event_name:
                self._handle_object_deleted(event_info)
            else:
                logger.error(f"未处理的事件类型: {event_name}")
                
        except Exception as e:
            logger.error(f"处理事件时出错: {e}")
    
    def _process_single_object(self, bucket_name: str, object_name: str, force_update: bool = False):
        """
        处理单个对象（用于全量刷新和排查补漏）
        
        Args:
            bucket_name (str): 桶名称
            object_name (str): 对象名称
            force_update (bool): 是否强制更新（True=全量刷新，False=排查补漏）
        
        Returns:
            bool: 处理是否成功
        """
        try:
            doc_path_name = object_name  # 不再包含bucket_name前缀
            
            # 如果是排查补漏模式，先检查是否已存在
            if not force_update:
                if self.milvus_api.check_document_exists(doc_path_name):
                    logger.info(f"  文档已存在，跳过: {object_name}")
                    return True
            
            logger.info(f"  处理文档: {object_name}")
            
            # 解析对象内容
            parse_result = self.parser.parse_object(bucket_name, object_name)
            
            if parse_result is None:
                logger.error(f"    解析失败: {object_name}")
                return False
            
            if 'error' in parse_result:
                logger.error(f"    解析失败: {parse_result['error']}")
                return False
            
            documents = parse_result.get('documents', [])
            has_text = parse_result.get('has_text', False)
            char_count = parse_result.get('char_count', 0)

            if not documents or not has_text:
                logger.error(f"    未提取到文本内容，跳过")
                return True

            logger.info(f"    解析成功，有效文本 {char_count} 字符")

            # 如果是强制更新，先完整删除旧记录（Milvus 子块 + Mongo 父块/子块）
            # 清理不完整时中止，避免新旧数据混杂
            if force_update:
                if not self.milvus_api.delete_document_completely(doc_path_name):
                    logger.error(f"    旧记录清理失败，跳过本次入库: {doc_path_name}")
                    return False

            # 交给 LlamaIndex 原生 IngestionPipeline 完成
            # 链路：HierarchicalNodeParser（父子切分，建立原生 relationships）
            #       -> 全部节点入 MongoDB docstore
            #       -> leaf nodes 经 VectorStoreIndex 生成向量后落 Milvus
            doc_meta = {
                'doc_path_name': parse_result['doc_path_name'],
                'doc_type': parse_result['doc_type'],
                'doc_md5': parse_result['doc_md5'],
                'doc_length': parse_result['doc_length'],
            }

            success_count = self.ingestion_pipeline.ingest(
                documents=documents,
                doc_meta=doc_meta,
            )

            logger.info(f"    完成！成功存储 {success_count} 条记录")

            # 入库成功即视为知识库变更：递增版本号，让旧语义缓存整体失效。
            # 失败只告警不回滚——入库成功是主目标，缓存失效是附加动作。
            if success_count > 0 and self.milvus_api.bump_kb_version() < 0:
                logger.warning("    版本号递增失败，语义缓存可能返回过期答案")

            return success_count > 0
            
        except Exception as e:
            # 用 exception 保留堆栈，便于定位是解析失败还是写库失败
            logger.exception(f"  处理对象失败 [{object_name}]: {e}")
            return False
    
    def full_update(self):
        """
        模式1：全量刷新 - 遍历Minio桶中的所有数据并更新到Milvus
        """
        logger.info(f"\n=== 模式1：全量刷新 ===")
        logger.info(f"正在遍历桶 '{self.bucket_name}' 中的所有对象...")
        
        try:
            # 获取桶中的所有对象
            objects = self.minio_client.list_objects(self.bucket_name, recursive=True)
            
            total_objects = 0
            processed_objects = 0
            
            for obj in objects:
                object_name = obj.object_name
                
                # 跳过文件夹
                if object_name.endswith('/'):
                    continue

                total_objects += 1
                
                logger.info(f"\n[{total_objects}] 处理对象: {object_name}")
                
                if self._process_single_object(self.bucket_name, object_name, force_update=True):
                    processed_objects += 1
                    
            self.milvus_api.flush_collection()
            
            logger.info(f"\n=== 全量刷新完成 ===")
            logger.info(f"总对象数: {total_objects}")
            logger.info(f"成功处理: {processed_objects}")
            logger.info(f"失败数量: {total_objects - processed_objects}")
            
        except Exception as e:
            # 外层异常通常来自 list_objects / flush_collection 等基础设施调用，
            # 单条文档的处理失败已在 _process_single_object 内部兜底
            logger.exception(f"全量刷新中断: {e}")
    
    def backfill_update(self):
        """
        模式2：排查补漏 - 检查Milvus中不存在的文档并新增
        """
        logger.info(f"\n=== 模式2：排查补漏 ===")
        logger.info(f"正在检查桶 '{self.bucket_name}' 中缺失的文档...")
        
        try:
            # 获取桶中的所有对象
            objects = self.minio_client.list_objects(self.bucket_name, recursive=True)
            
            total_objects = 0
            new_objects = 0
            existing_objects = 0
            
            for obj in objects:
                object_name = obj.object_name
                
                # 跳过文件夹
                if object_name.endswith('/'):
                    continue
                
                total_objects += 1

                logger.info(f"\n[{total_objects}] 检查对象: {object_name}")
                
                # 检查是否已存在
                if self.milvus_api.check_document_exists(object_name):
                    logger.info(f"  已存在，跳过")
                    existing_objects += 1
                else:
                    logger.info(f"  不存在，开始处理...")
                    if self._process_single_object(self.bucket_name, object_name, force_update=False):
                        new_objects += 1
            
            self.milvus_api.flush_collection()
            
            logger.info(f"\n=== 排查补漏完成 ===")
            logger.info(f"总对象数: {total_objects}")
            logger.info(f"已存在: {existing_objects}")
            logger.info(f"新增: {new_objects}")
            logger.info(f"失败数量: {total_objects - existing_objects - new_objects}")
            
        except Exception as e:
            logger.exception(f"排查补漏中断: {e}")
    
    def start_listening(self):
        """
        模式3：增量更新 - 根据消息通知进行增量更新
        """
        logger.info(f"\n=== 模式3：增量更新 ===")
        logger.info(f"开始监听桶 '{self.bucket_name}' 的事件...")
        logger.info("按 Ctrl+C 停止监听")
        
        try:
            # 监听桶事件
            events = self.minio_client.listen_bucket_notification(
                bucket_name=self.bucket_name,
                events=['s3:ObjectCreated:*', 's3:ObjectRemoved:*']
            )
            
            for event in events:
                try:
                    if event:
                        # 解析事件数据
                        if isinstance(event, bytes):
                            event_data = json.loads(event.decode('utf-8'))
                        elif isinstance(event, str):
                            event_data = json.loads(event)
                        elif isinstance(event, dict):
                            event_data = event
                        else:
                            logger.error(f"未知的事件数据类型: {type(event)}")
                            continue
                        
                        # 处理事件
                        self._process_event(event_data)
                        
                except json.JSONDecodeError as e:
                    logger.error(f"解析事件数据失败: {e}")
                except Exception as e:
                    logger.error(f"处理事件失败: {e}")
                    
        except KeyboardInterrupt:
            logger.info("\n监听已停止")
        except Exception as e:
            logger.error(f"监听过程中出错: {e}")
 