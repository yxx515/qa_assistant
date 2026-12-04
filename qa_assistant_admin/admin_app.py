# -*- coding: utf-8 -*-
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from minio import Minio
from pymilvus import MilvusClient
from llama_index.core.storage.docstore.utils import json_to_doc
from llama_index.core.schema import NodeRelationship
import os
import io
from urllib.parse import unquote, quote
from dotenv import load_dotenv
from datetime import timezone
from typing import Optional
import pytz

# 加载环境变量
load_dotenv()


def _setup_logging():
    """配置日志（复用统一的日志配置实现）"""
    from logger.logging import setup_logging

    return setup_logging(
        name='qa_assistant_admin',
        log_filename='qa_assistant_admin.log',
        log_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'log'),
    )


logger = _setup_logging()

# 管理员账号
ADMIN_USERNAME = os.getenv('ADMIN_USERNAME')
ADMIN_PASSWORD = os.getenv('ADMIN_PASSWORD')

# Minio 配置
MINIO_BUCKET = os.getenv('MINIO_BUCKET')
MINIO_ENDPOINT = os.getenv('MINIO_ENDPOINT')
MINIO_ACCESS_KEY = os.getenv('MINIO_ACCESS_KEY')
MINIO_SECRET_KEY = os.getenv('MINIO_SECRET_KEY')
MINIO_REGION = os.getenv('MINIO_REGION')
MINIO_USE_VIRTUAL_HOST = os.getenv('MINIO_USE_VIRTUAL_HOST', 'false').lower() == 'true'
MINIO_USE_SSL = os.getenv('MINIO_USE_SSL', 'false').lower() == 'true'

# Milvus 配置
MILVUS_HOST = os.getenv("MILVUS_HOST")
MILVUS_PORT = os.getenv("MILVUS_PORT")
MILVUS_USER = os.getenv("MILVUS_USER")
MILVUS_PASSWORD = os.getenv("MILVUS_PASSWORD")
MILVUS_DATABASE = os.getenv("MILVUS_DATABASE")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION")
MILVUS_INDEX_NAME = os.getenv("MILVUS_INDEX_NAME")

# MongoDB 配置（docstore：全部节点全文与父子关系，Milvus 只存子块）
MONGO_HOST = os.getenv("MONGO_HOST", "127.0.0.1")
MONGO_PORT = int(os.getenv("MONGO_PORT", "27017"))
MONGO_USER = os.getenv("MONGO_USER")
MONGO_PASSWORD = os.getenv("MONGO_PASSWORD")
MONGO_DATABASE = os.getenv("MONGO_DATABASE", "qa_assistant_docstore")
MONGO_DOCSTORE_NAMESPACE = os.getenv("MONGO_DOCSTORE_NAMESPACE", "qa_assistant")


app = FastAPI()

# session 中间件（替代 Flask 的 session）
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv('FASTAPI_SECRET_KEY', 'default-secret-key'),
    session_cookie="session",
    max_age=3600,
)

# 模板引擎
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), 'templates'))

# 挂载静态文件目录（FastAPI 不像 Flask 会自动挂载 static，需手动 mount）
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(os.path.dirname(__file__), 'static')),
    name="static",
)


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


# 初始化 Minio 客户端
minio_client = _get_minio_client()


# 初始化 Milvus API
milvus_client = MilvusClient(
    uri=f"http://{MILVUS_HOST}:{MILVUS_PORT}",
    token=f"{MILVUS_USER}:{MILVUS_PASSWORD}",
    db_name=MILVUS_DATABASE,
)


def _get_mongo_client():
    """初始化 MongoDB 客户端（连接失败返回 None，由调用方降级处理）"""
    try:
        from pymongo import MongoClient

        if not MONGO_USER or not MONGO_PASSWORD:
            logger.warning("Mongo 配置缺失，文档详情将无法从 Mongo 读取")
            return None

        client = MongoClient(
            host=MONGO_HOST,
            port=MONGO_PORT,
            username=MONGO_USER,
            password=MONGO_PASSWORD,
        )
        client.admin.command("ping")
        logger.info(f"MongoDB 已连接: {MONGO_DATABASE}")
        return client
    except Exception as e:
        logger.error(f"MongoDB 连接失败: {e}")
        return None


# 初始化 MongoDB 客户端
mongo_client = _get_mongo_client()


def _get_docstore_collection():
    """docstore 的节点集合（{namespace}/data），供详情查询使用"""
    if mongo_client is None:
        return None
    return mongo_client[MONGO_DATABASE][f"{MONGO_DOCSTORE_NAMESPACE}/data"]


def _get_docstore_store():
    """构建 MongoDocumentStore 实例，供删除时调用官方 delete_ref_doc

    仅用底层集合做 delete_many 只会清 {namespace}/data，
    而 docstore 实际有三张表（data / metadata / ref_doc_info），
    因此删除必须走官方接口。
    """
    try:
        from llama_index.storage.docstore.mongodb import MongoDocumentStore

        if not MONGO_USER or not MONGO_PASSWORD:
            logger.warning("Mongo 配置缺失，无法清理 docstore")
            return None

        uri = f"mongodb://{MONGO_USER}:{MONGO_PASSWORD}@{MONGO_HOST}:{MONGO_PORT}/"
        return MongoDocumentStore.from_uri(
            uri=uri,
            db_name=MONGO_DATABASE,
            namespace=MONGO_DOCSTORE_NAMESPACE,
        )
    except Exception as e:
        logger.error(f"MongoDocumentStore 初始化失败: {e}")
        return None


def convert_utc_to_local(utc_datetime, timezone_name='Asia/Shanghai'):
    """
    将UTC时间转换为本地时间

    Args:
        utc_datetime: UTC时间对象（datetime）
        timezone_name: 目标时区名称，默认为'Asia/Shanghai'（中国标准时间）

    Returns:
        str: 格式化后的本地时间字符串（YYYY-MM-DD HH:MM:SS）
    """
    if not utc_datetime:
        return ''

    try:
        # 确保UTC时间有时区信息
        if utc_datetime.tzinfo is None:
            utc_time = utc_datetime.replace(tzinfo=timezone.utc)
        else:
            utc_time = utc_datetime

        # 转换为目标时区
        local_tz = pytz.timezone(timezone_name)
        local_time = utc_time.astimezone(local_tz)

        # 格式化为字符串
        return local_time.strftime('%Y-%m-%d %H:%M:%S')

    except Exception as e:
        logger.error(f"时区转换失败: {str(e)}")
        # 如果转换失败，返回原始时间的字符串格式
        return utc_datetime.strftime('%Y-%m-%d %H:%M:%S') if utc_datetime else ''


def is_logged_in(request: Request) -> bool:
    """判断是否已登录"""
    return 'username' in request.session


def _get_flashed_messages(request: Request):
    """从 session 中获取并清空 flash 消息（模拟 Flask flash）"""
    messages = request.session.pop('_flashes', [])
    return messages


def _flash(request: Request, message: str, category: str = 'info'):
    """模拟 Flask flash：将消息写入 session"""
    flashes = request.session.get('_flashes', [])
    flashes.append((category, message))
    request.session['_flashes'] = flashes


class _SessionProxy(dict):
    """兼容 Flask 模板的 session 对象：同时支持属性访问和下标访问"""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value


# 为模板提供自定义上下文（替代 Flask 的 url_for、session、get_flashed_messages）
def _template_context(request: Request, **kwargs):
    context = {
        "request": request,
        "session": _SessionProxy(request.session),
        "get_flashed_messages": lambda with_categories=False: (
            _get_flashed_messages(request) if with_categories else [m for _, m in _get_flashed_messages(request)]
        ),
        "url_for": _url_for,
    }
    context.update(kwargs)
    return context


def _url_for(endpoint: str, filename: Optional[str] = None, **kwargs):
    """简化版 url_for，支持 static 和页面路由"""
    if endpoint == 'static':
        return f"/static/{filename}"
    routes = {
        'login': '/login',
        'logout': '/logout',
        'file_browser': '/files',
        'index': '/',
    }
    return routes.get(endpoint, '/')


@app.get('/', response_class=HTMLResponse)
def index(request: Request):
    """首页，重定向到登录页面或文件浏览页面"""
    if is_logged_in(request):
        return RedirectResponse(url='/files')
    return RedirectResponse(url='/login')


@app.get('/login', response_class=HTMLResponse)
def login_page(request: Request):
    """登录页面（GET）"""
    return templates.TemplateResponse("login.html", _template_context(request))


@app.post('/login')
def login(request: Request, username: str = Form(...), password: str = Form(...)):
    """登录处理（POST）"""
    if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
        request.session['username'] = username
        _flash(request, '登录成功！', 'success')
        return RedirectResponse(url='/files', status_code=302)
    else:
        _flash(request, '用户名或密码错误', 'error')
        return RedirectResponse(url='/login', status_code=302)


@app.get('/logout')
def logout(request: Request):
    """退出登录"""
    request.session.pop('username', None)
    _flash(request, '已退出登录', 'info')
    return RedirectResponse(url='/login', status_code=302)


# 文件浏览页面
@app.get('/files', response_class=HTMLResponse)
def file_browser(request: Request, path: str = ''):
    """文件浏览页面"""
    if not is_logged_in(request):
        return RedirectResponse(url='/login')
    return templates.TemplateResponse("file_browser.html", _template_context(request, current_path=path))


# 获取文件列表 API
@app.get('/api/files')
def api_files(request: Request, path: str = ''):
    """获取文件列表 API"""
    if not is_logged_in(request):
        return JSONResponse({'error': '未登录'}, status_code=401)

    try:
        # 测试 MinIO 连接
        if not minio_client.bucket_exists(MINIO_BUCKET):
            return JSONResponse({'error': f'桶 "{MINIO_BUCKET}" 不存在，请检查配置'}, status_code=500)

        # 获取 Minio 中的文件列表
        # 构建搜索前缀
        search_prefix = path if path == '' else (path if path.endswith('/') else path + '/')

        objects = minio_client.list_objects(MINIO_BUCKET, prefix=search_prefix, recursive=False)

        files = []
        folders = set()

        for obj in objects:
            # 跳过当前目录的标记对象
            if obj.object_name == search_prefix.rstrip('/'):
                continue

            # 计算相对路径
            if search_prefix:
                if not obj.object_name.startswith(search_prefix):
                    continue
                relative_path = obj.object_name[len(search_prefix):]
            else:
                relative_path = obj.object_name

            # 跳过空路径
            if not relative_path:
                continue

            if '/' in relative_path:
                # 这是一个子目录中的对象，我们只需要目录名
                folder_name = relative_path.split('/')[0]
                if folder_name and folder_name not in folders:
                    folders.add(folder_name)
                    folder_path = path + '/' + folder_name if path else folder_name
                    files.append({
                        'name': folder_name,
                        'path': folder_path,
                        'type': 'folder',
                        'size': 0,
                        'modified': ''
                    })
            else:
                # 这是当前目录下的文件
                files.append({
                    'name': relative_path,
                    'path': obj.object_name,
                    'type': 'file',
                    'size': obj.size,
                    'modified': convert_utc_to_local(obj.last_modified)
                })

        return JSONResponse({'files': files})
    except Exception as e:
        logger.error(f"获取文件列表失败: {str(e)}")
        if "SignatureDoesNotMatch" in str(e):
            return JSONResponse({'error': 'MinIO 认证失败，请检查 ACCESS_KEY 和 SECRET_KEY 配置'}, status_code=500)
        elif "Connection" in str(e):
            return JSONResponse({'error': f'无法连接到 MinIO 服务器 ({MINIO_ENDPOINT})，请检查网络和地址配置'}, status_code=500)
        else:
            return JSONResponse({'error': f'获取文件列表失败: {str(e)}'}, status_code=500)


# 文件详情页面
@app.get('/file/{file_path:path}', response_class=HTMLResponse)
def file_detail(request: Request, file_path: str):
    """文件详情页面"""
    if not is_logged_in(request):
        return RedirectResponse(url='/login')
    return templates.TemplateResponse("file_detail.html", _template_context(request, file_path=file_path))


# 获取文件详情 API
@app.get('/api/file/{file_path:path}')
def api_file_detail(request: Request, file_path: str):
    """获取文件详情 API"""
    if not is_logged_in(request):
        return JSONResponse({'error': '未登录'}, status_code=401)

    try:
        # URL 解码文件路径（处理可能的双重编码）
        decoded_path = unquote(file_path)
        if '%' in decoded_path:
            decoded_path = unquote(decoded_path)
        file_path = decoded_path

        logger.info(f"原始路径: {file_path}")
        logger.info(f"解码后路径: {decoded_path}")
        # 从 Minio 获取文件基本信息
        try:
            file_stat = minio_client.stat_object(MINIO_BUCKET, file_path)

            file_info = {
                'doc_name': os.path.basename(file_path),
                'doc_path_name': file_path,
                'file_size': file_stat.size,
                'file_md5': file_stat.etag.strip('"'),
                'last_modified': convert_utc_to_local(file_stat.last_modified),
                'indexed': False,
                'index_time': '',
                'chunks': []
            }
        except Exception as e:
            logger.error(f"获取文件信息失败: {str(e)}")
            if "SignatureDoesNotMatch" in str(e):
                return JSONResponse({'error': 'MinIO 认证失败，请检查 ACCESS_KEY 和 SECRET_KEY 配置'}, status_code=500)
            elif "NoSuchKey" in str(e) or "not found" in str(e).lower():
                return JSONResponse({'error': f'文件不存在: {file_path}'}, status_code=404)
            else:
                return JSONResponse({'error': f'获取文件信息失败: {str(e)}'}, status_code=500)

        # 从 MongoDB docstore 查询文件全部节点（父块 + 子块）
        # Milvus 只存子块，父块全文与父子关系都在 Mongo 的 docstore 集合中
        try:
            collection = _get_docstore_collection()
            if collection is None:
                raise RuntimeError("MongoDB 未连接，无法读取文档详情")

            raw_docs = list(
                collection.find({"__data__.metadata.doc_path_name": file_path})
            )

            if raw_docs:
                file_info['indexed'] = True

                # 组装成 [{chunk_id, content, children: [...]}]
                # 父子关系直接读 LlamaIndex 原生 relationships：
                #   父块：有 CHILD 关系、无 PARENT 关系
                #   子块：有 PARENT 关系，其 node_id 即父块标识
                parent_map = {}       # node_id -> 父块 dict
                child_items = []      # 子块列表（待挂到父块下）

                for doc in raw_docs:
                    doc.pop('_id', None)
                    # docstore 记录结构为 {"__data__": {...}, "__type__": "1"}，
                    # 节点内容位于 __data__ 内，必须用官方 json_to_doc 反序列化，
                    # 直接从顶层取 metadata/text 会得到空值
                    try:
                        node = json_to_doc(doc)
                    except Exception as e:
                        logger.warning(f"节点反序列化失败，跳过: {e}")
                        continue

                    metadata = node.metadata or {}
                    text = node.get_content(metadata_mode='none') or ''
                    # 块标识直接用原生 node_id（写入 Milvus 的 chunk_id 也是它）
                    node_id = node.node_id
                    rels = node.relationships or {}
                    parent_rel = rels.get(NodeRelationship.PARENT)

                    if parent_rel is None:
                        # 父块（或孤立块）
                        parent_map[node_id] = {
                            'chunk_id': node_id,
                            'content': text,
                            'length': len(text),
                            'children': []
                        }
                        # 文档级信息取自父块的 metadata
                        if not file_info.get('doc_type'):
                            file_info['doc_type'] = metadata.get('doc_type', '')
                            file_info['indexed_md5'] = metadata.get('doc_md5', '')
                            file_info['doc_length'] = metadata.get('doc_length', 0)
                            file_info['embedding_model'] = metadata.get('embedding_model', '')
                    else:
                        child_items.append({
                            'chunk_id': node_id,
                            'parent_id': parent_rel.node_id,
                            'content': text,
                            'length': len(text),
                        })

                # 组装：父块列表 + 孤儿子块（容错，当作独立项展示）
                file_info['chunks'] = list(parent_map.values())
                for child in child_items:
                    if child['parent_id'] in parent_map:
                        parent_map[child['parent_id']]['children'].append({
                            'chunk_id': child['chunk_id'],
                            'content': child['content'],
                            'length': child['length'],
                        })
                    else:
                        file_info['chunks'].append({
                            'chunk_id': child['chunk_id'],
                            'content': child['content'],
                            'length': child['length'],
                            'children': [],
                            'is_orphan': True  # 标记为孤儿子块（找不到父块）
                        })
        except Exception as e:
            logger.error(f"从 MongoDB 查询文档详情失败: {e}")

        return JSONResponse(file_info)
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)


# 文件下载 API
@app.get('/api/file/{file_path:path}/download')
def api_download_file(request: Request, file_path: str):
    """文件下载 API"""
    if not is_logged_in(request):
        return JSONResponse({'error': '未登录'}, status_code=401)

    try:
        # URL 解码文件路径（处理可能的双重编码）
        decoded_path = unquote(file_path)
        if '%' in decoded_path:
            decoded_path = unquote(decoded_path)
        file_path = decoded_path

        logger.info(f"下载文件: {file_path}")

        # 检查文件是否存在
        try:
            file_stat = minio_client.stat_object(MINIO_BUCKET, file_path)
        except Exception as e:
            if "NoSuchKey" in str(e) or "not found" in str(e).lower():
                return JSONResponse({'error': f'文件不存在: {file_path}'}, status_code=404)
            else:
                return JSONResponse({'error': f'获取文件信息失败: {str(e)}'}, status_code=500)

        # 从 MinIO 获取文件
        try:
            response = minio_client.get_object(MINIO_BUCKET, file_path)
            file_data = response.read()
            response.close()
            response.release_conn()

            # 获取文件名
            filename = os.path.basename(file_path)

            # 设置正确的 Content-Type
            content_type = file_stat.content_type or 'application/octet-stream'

            # 对文件名进行URL编码以支持中文字符
            encoded_filename = quote(filename, safe='')

            # 创建响应
            return Response(
                content=file_data,
                media_type=content_type,
                headers={
                    'Content-Disposition': f"attachment; filename*=UTF-8''{encoded_filename}",
                    'Content-Length': str(len(file_data)),
                    'Cache-Control': 'no-cache'
                }
            )

        except Exception as e:
            logger.error(f"下载文件失败: {str(e)}")
            return JSONResponse({'error': f'下载文件失败: {str(e)}'}, status_code=500)

    except Exception as e:
        logger.error(f"下载请求处理失败: {str(e)}")
        return JSONResponse({'error': f'下载请求处理失败: {str(e)}'}, status_code=500)


# 文件删除 API
@app.delete('/api/file/{file_path:path}/delete')
def api_delete_file(request: Request, file_path: str):
    """文件删除 API"""
    if not is_logged_in(request):
        return JSONResponse({'error': '未登录'}, status_code=401)

    try:
        # URL 解码文件路径（处理可能的双重编码）
        decoded_path = unquote(file_path)
        if '%' in decoded_path:
            decoded_path = unquote(decoded_path)
        file_path = decoded_path

        logger.info(f"删除文件: {file_path}")

        # 检查文件是否存在
        try:
            file_stat = minio_client.stat_object(MINIO_BUCKET, file_path)
            file_name = os.path.basename(file_path)
        except Exception as e:
            if "NoSuchKey" in str(e) or "not found" in str(e).lower():
                return JSONResponse({'error': f'文件不存在: {file_path}'}, status_code=404)
            else:
                return JSONResponse({'error': f'获取文件信息失败: {str(e)}'}, status_code=500)

        # 从 MinIO 删除文件
        try:
            minio_client.remove_object(MINIO_BUCKET, file_path)
            logger.info(f"文件删除成功: {file_path}")

            # 删除 Milvus 中的子块向量记录
            try:
                milvus_client.load_collection(collection_name=MILVUS_COLLECTION)
                filter_expr = f'doc_path_name == "{file_path}"'

                results = milvus_client.query(
                    collection_name=MILVUS_COLLECTION,
                    filter=filter_expr,
                    output_fields=["id"],
                    limit=1000
                )

                if results:
                    # 删除 Milvus 中的记录（id 为 INT64 主键，需用整数列表）
                    ids_to_delete = [int(result['id']) for result in results]
                    milvus_client.delete(
                        collection_name=MILVUS_COLLECTION,
                        ids=ids_to_delete
                    )
                    logger.info(f"已删除 Milvus 中的 {len(ids_to_delete)} 条子块记录")

            except Exception as e:
                logger.error(f"删除 Milvus 索引时出错 (文件已删除): {str(e)}")

            # 删除 Mongo docstore 中的全部节点（父块 + 子块）
            # docstore 有三张表（data / metadata / ref_doc_info），
            # 必须用官方 delete_ref_doc 一并清理，否则后两张会累积孤儿记录
            try:
                store = _get_docstore_store()
                if store is not None:
                    coll = store._kvstore._db[store._node_collection]
                    query = {"__data__.metadata.doc_path_name": file_path}

                    # relationships."1" 即 SOURCE 关系，指向源文档（ref_doc）
                    ref_doc_ids = [
                        rid for rid in coll.distinct("__data__.relationships.1.node_id", query)
                        if rid
                    ]
                    node_count = coll.count_documents(query)

                    for rid in ref_doc_ids:
                        store.delete_ref_doc(rid, raise_error=False)

                    logger.info(
                        f"已删除 Mongo docstore 记录: {file_path} "
                        f"({node_count} 个节点, {len(ref_doc_ids)} 个源文档)"
                    )
            except Exception as e:
                logger.error(f"删除 Mongo docstore 记录时出错 (文件已删除): {str(e)}")

            return JSONResponse({
                'success': True,
                'message': f'文件 "{file_name}" 删除成功',
                'file_name': file_name,
                'file_path': file_path
            })

        except Exception as e:
            logger.error(f"删除文件失败: {str(e)}")
            return JSONResponse({'error': f'删除文件失败: {str(e)}'}, status_code=500)

    except Exception as e:
        logger.error(f"删除请求处理失败: {str(e)}")
        return JSONResponse({'error': f'删除请求处理失败: {str(e)}'}, status_code=500)


# 创建目录 API
@app.post('/api/create-directory')
async def api_create_directory(request: Request):
    """创建目录 API"""
    if not is_logged_in(request):
        return JSONResponse({'success': False, 'error': '未登录'}, status_code=401)

    try:
        data = await request.json()
        if not data:
            return JSONResponse({'success': False, 'error': '无效的请求数据'}, status_code=400)

        current_path = data.get('path', '')
        dir_name = data.get('name', '').strip()

        # 验证目录名称
        if not dir_name:
            return JSONResponse({'success': False, 'error': '目录名称不能为空'}, status_code=400)

        # 检查非法字符
        import re
        if re.search(r'[/\\:*?"<>|]', dir_name):
            return JSONResponse({'success': False, 'error': '目录名称不能包含以下字符: / \\ : * ? " < > |'}, status_code=400)

        # 构建完整路径
        if current_path:
            full_path = current_path.rstrip('/') + '/' + dir_name + '/'
        else:
            full_path = dir_name + '/'

        logger.info(f"创建目录: {full_path}")

        # 检查目录是否已存在
        try:
            minio_client.stat_object(MINIO_BUCKET, full_path)
            return JSONResponse({'success': False, 'error': '目录已存在'}, status_code=400)
        except Exception:
            # 目录不存在，可以创建
            pass

        # 创建目录（通过上传一个空对象）
        minio_client.put_object(
            MINIO_BUCKET,
            full_path,
            io.BytesIO(b''),
            0,
            content_type='application/x-directory'
        )

        logger.info(f"目录创建成功: {full_path}")
        return JSONResponse({'success': True, 'message': '目录创建成功'})

    except Exception as e:
        logger.error(f"创建目录失败: {str(e)}")
        return JSONResponse({'success': False, 'error': f'创建目录失败: {str(e)}'}, status_code=500)


# 删除目录 API
@app.delete('/api/delete-directory')
async def api_delete_directory(request: Request):
    """删除目录 API"""
    if not is_logged_in(request):
        return JSONResponse({'success': False, 'error': '未登录'}, status_code=401)

    try:
        data = await request.json()
        if not data:
            return JSONResponse({'success': False, 'error': '无效的请求数据'}, status_code=400)

        dir_path = data.get('path', '').strip()

        # 验证路径
        if not dir_path:
            return JSONResponse({'success': False, 'error': '目录路径不能为空'}, status_code=400)

        # 确保路径以 / 结尾
        if not dir_path.endswith('/'):
            dir_path += '/'

        logger.info(f"删除目录: {dir_path}")

        # 检查目录是否存在
        try:
            minio_client.stat_object(MINIO_BUCKET, dir_path)
        except Exception:
            return JSONResponse({'success': False, 'error': '目录不存在'}, status_code=404)

        # 检查目录是否为空（不包含任何文件或子目录）
        objects = list(minio_client.list_objects(MINIO_BUCKET, prefix=dir_path, recursive=True))

        # 过滤掉目录本身
        content_objects = [obj for obj in objects if obj.object_name != dir_path]

        if content_objects:
            return JSONResponse({'success': False, 'error': '目录不为空，无法删除'}, status_code=400)

        # 删除目录
        minio_client.remove_object(MINIO_BUCKET, dir_path)

        logger.info(f"目录删除成功: {dir_path}")
        return JSONResponse({'success': True, 'message': '目录删除成功'})

    except Exception as e:
        logger.error(f"删除目录失败: {str(e)}")
        return JSONResponse({'success': False, 'error': f'删除目录失败: {str(e)}'}, status_code=500)


# 上传文件 API
@app.post('/api/upload')
async def api_upload_files(request: Request):
    """文件上传 API"""
    if not is_logged_in(request):
        return JSONResponse({'error': '未登录'}, status_code=401)

    try:
        form = await request.form()

        # 获取上传路径
        upload_path = form.get('path', '')

        # 检查是否有文件
        files = form.getlist('files')
        if not files:
            return JSONResponse({'error': '没有选择文件'}, status_code=400)

        # 过滤掉空文件
        valid_files = [f for f in files if f.filename]
        if not valid_files:
            return JSONResponse({'error': '没有选择有效的文件'}, status_code=400)

        logger.info(f"开始上传 {len(valid_files)} 个文件到路径: {upload_path}")

        uploaded_files = []
        failed_files = []

        for file in valid_files:
            if not file.filename:
                continue

            try:
                # 构建完整的对象路径
                if upload_path:
                    object_name = f"{upload_path}/{file.filename}"
                else:
                    object_name = file.filename

                # 检查文件是否已存在
                try:
                    minio_client.stat_object(MINIO_BUCKET, object_name)
                    failed_files.append({
                        'filename': file.filename,
                        'error': '文件已存在'
                    })
                    continue
                except Exception:
                    # 文件不存在，可以上传
                    pass

                # 读取文件内容
                file_data = await file.read()
                file_size = len(file_data)

                # 检查文件大小限制 (500MB)
                max_size = 500 * 1024 * 1024
                if file_size > max_size:
                    failed_files.append({
                        'filename': file.filename,
                        'error': f'文件过大 ({file_size / 1024 / 1024:.2f} MB > 500 MB)'
                    })
                    continue

                # 上传到 MinIO
                minio_client.put_object(
                    MINIO_BUCKET,
                    object_name,
                    io.BytesIO(file_data),
                    file_size,
                    content_type=file.content_type or 'application/octet-stream'
                )

                uploaded_files.append({
                    'filename': file.filename,
                    'object_name': object_name,
                    'size': file_size
                })

                logger.info(f"文件上传成功: {object_name}")

            except Exception as e:
                logger.error(f"上传文件 {file.filename} 失败: {str(e)}")
                failed_files.append({
                    'filename': file.filename,
                    'error': str(e)
                })

        # 构造返回结果
        result = {
            'success': len(uploaded_files) > 0,
            'uploaded_count': len(uploaded_files),
            'failed_count': len(failed_files),
            'uploaded_files': uploaded_files,
            'failed_files': failed_files,
            'message': f'成功上传 {len(uploaded_files)} 个文件'
        }

        if failed_files:
            result['message'] += f'，{len(failed_files)} 个文件上传失败'

        return JSONResponse(result)

    except Exception as e:
        logger.error(f"文件上传处理失败: {str(e)}")
        return JSONResponse({'error': f'文件上传处理失败: {str(e)}'}, status_code=500)


if __name__ == '__main__':
    import uvicorn

    # 获取主机和端口配置
    host = os.getenv('FASTAPI_HOST')
    port = int(os.getenv('FASTAPI_PORT'))

    logger.info("=" * 60)
    logger.info("智能问答管理后台启动中...")
    logger.info(f"访问端口: {port}")
    logger.info("=" * 60)

    uvicorn.run(
        app,
        host=host,
        port=port,
    )
