import logging
import os
from logging.handlers import RotatingFileHandler

# 默认日志文件名
DEFAULT_LOG_FILENAME = 'qa_assistant_admin.log'


def setup_logging(name="default", level=logging.INFO, log_filename=None, log_dir=None):
    """配置日志系统（同时输出到控制台和文件）

    Args:
        name: 应用专用 logger 名称
        level: 日志级别
        log_filename: 日志文件名，默认 qa_assistant_admin.log
        log_dir: 日志目录，默认为本模块所在服务目录下的 log/

    Returns:
        logging.Logger: 应用专用 logger
    """
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(log_format)

    # 默认日志目录：服务目录下的 log 文件夹
    # __file__ = .../qa_assistant_admin/logger/logging.py，往上两级到 qa_assistant_admin
    if log_dir is None:
        log_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'log'
        )
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, log_filename or DEFAULT_LOG_FILENAME)

    # 配置根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 避免重复添加 handler（重复调用 setup_logging 时）
    if not root_logger.handlers:
        # 控制台输出
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

        # 文件输出（滚动：每个文件 10MB，保留 5 个备份）
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # 创建应用专用日志器
    logger = logging.getLogger(name)
    logger.setLevel(level)

    return logger
