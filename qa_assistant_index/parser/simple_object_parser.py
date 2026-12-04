from minio import Minio
from dotenv import load_dotenv
import os, sys
import hashlib
import argparse
import tempfile
from typing import List, Dict, Any
from llama_index.core import Document

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from logger.logging import setup_logging

load_dotenv()
logger = setup_logging()

# 官方 SimpleDirectoryReader 只认 utf-8，业务中实际存在 GBK/GB2312 中文文本
TEXT_ENCODINGS = ['utf-8', 'gbk', 'gb2312', 'latin-1']

# 纯文本扩展名（富文本格式交给官方 Reader）
PLAIN_TEXT_EXTENSIONS = {'.txt', '.text', '.log', '.csv'}


def _build_file_extractor() -> Dict[str, Any]:
    """扩展名 -> 官方 Reader 映射，交由 SimpleDirectoryReader 完成格式路由"""
    from llama_index.readers.file import (
        DocxReader,
        MarkdownReader,
        PandasExcelReader,
        PptxReader,
        PyMuPDFReader,
    )

    return {
        '.pdf': PyMuPDFReader(),
        '.docx': DocxReader(),
        '.xlsx': PandasExcelReader(),
        '.xls': PandasExcelReader(),
        '.pptx': PptxReader(),
        '.md': MarkdownReader(),
        '.markdown': MarkdownReader(),
    }


def _read_text_with_fallback(file_path: str) -> str:
    """按多编码顺序读取纯文本"""
    for encoding in TEXT_ENCODINGS:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def load_documents(file_path: str, extension: str) -> List[Document]:
    """解析文件为 Document 列表；不支持的格式或解析失败时返回空列表。

    富文本走 SimpleDirectoryReader + file_extractor，纯文本走多编码回退。
    """
    try:
        if extension in PLAIN_TEXT_EXTENSIONS or extension in {'.html', '.htm'}:
            content = _read_text_with_fallback(file_path)
            if not content.strip():
                logger.warning(f"文本文件内容为空: {file_path}")
                return []
            return [Document(text=content)]

        extractor = _build_file_extractor()
        if extension not in extractor:
            logger.info(f"不支持的格式，跳过解析: {extension}")
            return []

        from llama_index.core import SimpleDirectoryReader

        reader = SimpleDirectoryReader(
            input_files=[file_path],
            file_extractor=extractor,
        )
        return reader.load_data()

    except Exception as e:
        logger.error(f"文档解析失败 ({extension}): {e}")
        return []


class SimpleObjectParser:
    """只负责「MinIO 对象 -> Document 列表」，不持有分割器。

    父子分割由 IngestionPipeline 完成，避免同一份文档被重复分割。
    """

    def __init__(self, minio_client: Minio):
        self.minio_client = minio_client

    def _extract_doc_type(self, content_type: str) -> str:
        """从 content-type 推断扩展名形态的文档类型"""
        if not content_type:
            return "unknown"

        # 提取主要类型
        sub_type = content_type.split('/')[-1].lower()

        # 映射常见类型
        type_mapping = {
            'application/pdf': 'pdf',
            'text/plain': 'txt',
            'text/html': 'html',
            'text/markdown': 'md',
            'text/x-markdown': 'md',
            'application/markdown': 'md',

            # Word文档
            'application/msword': 'doc',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',

            # Excel文档
            'application/vnd.ms-excel': 'xls',
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'xlsx',

            # PowerPoint文档
            'application/vnd.ms-powerpoint': 'ppt',
            'application/vnd.openxmlformats-officedocument.presentationml.presentation': 'pptx',
        }

        return type_mapping.get(content_type.lower(), sub_type)

    def _calculate_md5(self, data: bytes) -> str:
        return hashlib.md5(data).hexdigest()

    def _download_to_temp_file(self, data: bytes, object_name: str) -> str:
        """写入临时文件并保留扩展名，供 SimpleDirectoryReader 识别格式"""
        ext = os.path.splitext(object_name)[1] or '.txt'
        fd, temp_path = tempfile.mkstemp(suffix=ext, prefix='qa_assistant_')
        try:
            with os.fdopen(fd, 'wb') as f:
                f.write(data)
        except Exception:
            os.close(fd)
            raise
        return temp_path

    def _cleanup_temp_file(self, temp_path: str):
        try:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception as e:
            logger.warning(f"清理临时文件失败: {e}")

    def _parse_document_to_nodes(self, temp_path: str, object_name: str) -> tuple:
        """解析为 Document 列表，并统计有效文本量。

        Returns:
            (has_text, char_count, documents)
        """
        try:
            extension = os.path.splitext(object_name)[1].lower()
            logger.info(f"解析文件: {object_name} (扩展名: {extension})")

            documents = load_documents(temp_path, extension)
            if not documents:
                logger.warning(f"文档加载为空: {object_name}")
                return False, 0, []

            char_count = sum(len((d.text or "").strip()) for d in documents)
            return char_count > 0, char_count, documents

        except Exception as e:
            logger.error(f"文档解析失败: {e}")
            return False, 0, []

    def parse_object(self, bucket_name: str, object_name: str) -> Dict[str, Any]:
        """下载 MinIO 对象并解析，返回元数据与 Document 列表；失败或超大时返回 None。"""
        temp_path = None
        try:
            logger.info(f"正在检查对象信息: {bucket_name}/{object_name}")
            try:
                stat = self.minio_client.stat_object(bucket_name, object_name)
                file_size = stat.size
                max_size = 512 * 1024 * 1024
                logger.info(f"对象大小: {file_size} 字节 ({file_size / 1024 / 1024:.2f} MB)")
                if file_size > max_size:
                    logger.info(f"文件过大 ({file_size / 1024 / 1024:.2f} MB > 512 MB)，跳过解析")
                    return None
            except Exception as e:
                # stat 失败不阻断，继续尝试真正下载
                logger.info(f"获取对象信息失败: {e}")

            logger.info(f"正在获取对象内容: {bucket_name}/{object_name}")
            response = self.minio_client.get_object(bucket_name, object_name)

            data = response.data
            headers = response.headers
            logger.info(f"对象大小: {len(data)} 字节, Content-Type: {headers.get('Content-Type', 'unknown')}")

            doc_type = self._extract_doc_type(headers.get('Content-Type', ''))
            doc_md5 = headers.get('ETag', '').strip('"')
            if len(doc_md5) != 32:
                # 分片上传的 ETag 形如 "<md5>-<分片数>"，不是内容 MD5，需自算
                doc_md5 = self._calculate_md5(data)
            doc_length = int(headers.get('Content-Length', len(data)))

            temp_path = self._download_to_temp_file(data, object_name)
            has_text, char_count, documents = self._parse_document_to_nodes(temp_path, object_name)
            logger.info(f"解析完成: {object_name} -> 有效文本 {char_count} 字符")

            return {
                "doc_path_name": object_name,
                "doc_type": doc_type,
                "doc_md5": doc_md5,
                "doc_length": doc_length,
                "has_text": has_text,
                "char_count": char_count,
                "documents": documents,
            }

        except Exception as e:
            logger.error(f"解析对象失败: {e}")
            return None
        finally:
            if temp_path:
                self._cleanup_temp_file(temp_path)
            if 'response' in locals():
                response.close()
                response.release_conn()


# 命令行自测：直接解析 MinIO 上的对象，打印解析结果（不做分块/入库）
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='对象解析器自测（基于 LlamaIndex SimpleDirectoryReader）')
    parser.add_argument('--bucket', type=str, default='test', help='Minio桶名称 (默认: test)')
    parser.add_argument('--file', type=str, action='append', required=True,
                        help='要解析的对象路径，可多次指定')
    args = parser.parse_args()

    minio_client = Minio(
        endpoint=os.getenv("MINIO_ENDPOINT"),
        access_key=os.getenv("MINIO_ACCESS_KEY"),
        secret_key=os.getenv("MINIO_SECRET_KEY"),
        secure=False,
    )
    object_parser = SimpleObjectParser(minio_client=minio_client)

    for object_path in args.file:
        print(f"\n=== 解析对象: {args.bucket}/{object_path} ===")
        result = object_parser.parse_object(args.bucket, object_path)
        if not result:
            print("解析失败或文件过大被跳过")
            continue
        print(f"文档路径: {result['doc_path_name']}")
        print(f"文档类型: {result['doc_type']}")
        print(f"有效文本: {result['has_text']}（{result['char_count']} 字符）")
        print(f"Document 对象数: {len(result['documents'])}（分块由 IngestionPipeline 完成）")
