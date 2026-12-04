#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
会话消息 cursor 持久化管理模块
用于管理每个接待账号的消息拉取 cursor，避免重复处理消息
"""

import os
import json
import logging
import sqlite3
import threading
from config import Config

logger = logging.getLogger(__name__)

class CursorManager:
    """Cursor持久化管理器"""
    
    def __init__(self, db_path: str = None):
        self.db_path = db_path or Config.DATABASE_PATH
        self.lock = threading.Lock()
        self._init_database()
    
    def _init_database(self):
        """初始化数据库表"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # 兼容旧库：历史表名为 kf_cursors，改名为 wecom_cursors 以保留已拉取进度
                cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='kf_cursors'"
                )
                has_legacy_table = cursor.fetchone() is not None
                cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='wecom_cursors'"
                )
                has_current_table = cursor.fetchone() is not None
                if has_legacy_table and not has_current_table:
                    cursor.execute('ALTER TABLE kf_cursors RENAME TO wecom_cursors')
                    logger.info("已将旧表 kf_cursors 迁移为 wecom_cursors")

                # 创建cursor存储表
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS wecom_cursors (
                        open_kfid TEXT PRIMARY KEY,
                        cursor TEXT NOT NULL,
                        last_updated INTEGER NOT NULL,
                        message_count INTEGER DEFAULT 0,
                        created_time INTEGER DEFAULT (strftime('%s', 'now'))
                    )
                ''')
                
                # 创建消息去重表
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS processed_messages (
                        msgid TEXT PRIMARY KEY,
                        open_kfid TEXT NOT NULL,
                        external_userid TEXT,
                        msgtype TEXT,
                        origin INTEGER,
                        processed_time INTEGER DEFAULT (strftime('%s', 'now')),
                        reply_sent INTEGER DEFAULT 0
                    )
                ''')
                
                # 创建索引
                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_processed_messages_time 
                    ON processed_messages(processed_time)
                ''')
                
                # 旧索引名带 kf，先清理再用新名字重建（列名 open_kfid 为接口固定字段）
                cursor.execute('DROP INDEX IF EXISTS idx_processed_messages_kfid')

                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_processed_messages_open_kfid 
                    ON processed_messages(open_kfid)
                ''')
                
                conn.commit()
                logger.info("Cursor管理数据库初始化完成")
                
        except Exception as e:
            logger.error(f"初始化cursor数据库失败: {e}")
    
    def get_cursor(self, open_kfid: str) -> str:
        """
        获取指定接待账号的cursor
        
        Args:
            open_kfid: 接待账号ID
            
        Returns:
            cursor字符串，如果不存在则返回空字符串
        """
        try:
            with self.lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        'SELECT cursor FROM wecom_cursors WHERE open_kfid = ?',
                        (open_kfid,)
                    )
                    result = cursor.fetchone()
                    
                    if result:
                        logger.debug(f"获取cursor成功 - {open_kfid}: {result[0][:20]}...")
                        return result[0]
                    else:
                        logger.info(f"接待账号 {open_kfid} 无历史cursor，将进行首次拉取")
                        return ""
                        
        except Exception as e:
            logger.error(f"获取cursor失败: {e}")
            return ""
    
    def save_cursor(self, open_kfid: str, cursor: str, message_count: int = 0) -> bool:
        """
        保存指定接待账号的cursor
        
        Args:
            open_kfid: 接待账号ID
            cursor: 新的cursor值
            message_count: 本次处理的消息数量
            
        Returns:
            保存是否成功
        """
        try:
            with self.lock:
                with sqlite3.connect(self.db_path) as conn:
                    db_cursor = conn.cursor()
                    
                    # 使用UPSERT语法
                    db_cursor.execute('''
                        INSERT OR REPLACE INTO wecom_cursors 
                        (open_kfid, cursor, last_updated, message_count)
                        VALUES (?, ?, strftime('%s', 'now'), 
                               COALESCE((SELECT message_count FROM wecom_cursors WHERE open_kfid = ?), 0) + ?)
                    ''', (open_kfid, cursor, open_kfid, message_count))
                    
                    conn.commit()
                    logger.info(f"保存cursor成功 - {open_kfid}: {cursor[:20]}..., 消息数: {message_count}")
                    return True
                    
        except Exception as e:
            logger.error(f"保存cursor失败: {e}")
            return False
    
    def is_message_processed(self, msgid: str) -> bool:
        """
        检查消息是否已经处理过
        
        Args:
            msgid: 消息ID
            
        Returns:
            是否已处理
        """
        try:
            with self.lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        'SELECT 1 FROM processed_messages WHERE msgid = ?',
                        (msgid,)
                    )
                    result = cursor.fetchone()
                    return result is not None
                    
        except Exception as e:
            logger.error(f"检查消息处理状态失败: {e}")
            return False
    
    def mark_message_processed(self, msgid: str, open_kfid: str, external_userid: str = "", 
                             msgtype: str = "", origin: int = 0, reply_sent: bool = False) -> bool:
        """
        标记消息为已处理
        
        Args:
            msgid: 消息ID
            open_kfid: 接待账号ID
            external_userid: 外部用户ID
            msgtype: 消息类型
            origin: 消息来源
            reply_sent: 是否已发送回复
            
        Returns:
            标记是否成功
        """
        try:
            with self.lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute('''
                        INSERT OR REPLACE INTO processed_messages 
                        (msgid, open_kfid, external_userid, msgtype, origin, reply_sent)
                        VALUES (?, ?, ?, ?, ?, ?)
                    ''', (msgid, open_kfid, external_userid, msgtype, origin, int(reply_sent)))
                    
                    conn.commit()
                    logger.debug(f"标记消息已处理: {msgid}")
                    return True
                    
        except Exception as e:
            logger.error(f"标记消息处理状态失败: {e}")
            return False
    
# 全局cursor管理器实例
cursor_manager = CursorManager() 