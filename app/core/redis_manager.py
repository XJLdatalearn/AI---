"""
Redis 管理器

统一管理 Redis 连接和操作，包括：
- 高频问题缓存
- 向量检索结果缓存
- 对话上下文缓存
- 单例模式 + 自动降级（Redis 不可用时使用内存存储）
"""

import json
import threading
import time
from typing import Dict, List, Optional, Any

from app.core.config import settings
from app.common.logger import logger


class RedisManager:
    """Redis 管理器（单例模式），Redis 不可用时自动降级为内存存储"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init_redis()
        return cls._instance

    def _init_redis(self):
        """初始化 Redis 连接"""
        self.redis_client = None
        self._memory_storage: Dict[str, Any] = {}
        self._memory_expiry: Dict[str, float] = {}

        try:
            import redis as redis_lib
            self.redis_client = redis_lib.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                db=settings.REDIS_DB,
                password=settings.REDIS_PASSWORD or None,
                decode_responses=settings.REDIS_DECODE_RESPONSES,
                socket_timeout=settings.REDIS_TIMEOUT,
                socket_connect_timeout=5,
            )
            self.redis_client.ping()
            logger.info("[RedisManager] Redis 连接成功")
        except Exception as e:
            logger.warning(f"[RedisManager] Redis 连接失败: {e}，将使用内存存储")
            self.redis_client = None

    def is_available(self) -> bool:
        """检查 Redis 是否可用"""
        if not self.redis_client:
            return False
        try:
            return self.redis_client.ping()
        except Exception:
            return False

    # ========== 通用 KV 操作 ==========

    def set(self, key: str, value: Any, expiry: int = 3600) -> bool:
        """
        设置键值（带过期时间）

        Args:
            key: 键名
            value: 值（任意类型，自动 JSON 序列化）
            expiry: 过期时间（秒），默认 1 小时
        """
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            if self.is_available():
                self.redis_client.setex(key, expiry, serialized)
                return True
            else:
                self._memory_storage[key] = value
                self._memory_expiry[key] = time.time() + expiry
                return True
        except Exception as e:
            logger.error(f"[RedisManager] set 失败: {e}")
            return False

    def get(self, key: str) -> Optional[Any]:
        """获取键值"""
        try:
            if self.is_available():
                data = self.redis_client.get(key)
                if data:
                    return json.loads(data)
                return None
            else:
                # 内存模式：检查是否过期
                if key in self._memory_expiry and time.time() > self._memory_expiry[key]:
                    self._memory_storage.pop(key, None)
                    self._memory_expiry.pop(key, None)
                    return None
                return self._memory_storage.get(key)
        except Exception as e:
            logger.error(f"[RedisManager] get 失败: {e}")
            return None

    def delete(self, key: str) -> bool:
        """删除键"""
        try:
            if self.is_available():
                self.redis_client.delete(key)
            else:
                self._memory_storage.pop(key, None)
                self._memory_expiry.pop(key, None)
            return True
        except Exception as e:
            logger.error(f"[RedisManager] delete 失败: {e}")
            return False

    # ========== 高频问题缓存 ==========

    def cache_question(self, question: str, answer: str, expiry: int = 86400) -> bool:
        """缓存高频问题答案"""
        key = f"cache:question:{hash(question) & 0xFFFFFFFF}"
        return self.set(key, {"question": question, "answer": answer}, expiry)

    def get_cached_question(self, question: str) -> Optional[str]:
        """获取缓存的问题答案"""
        key = f"cache:question:{hash(question) & 0xFFFFFFFF}"
        data = self.get(key)
        if data and isinstance(data, dict):
            return data.get("answer")
        return None

    # ========== 向量检索结果缓存 ==========

    def cache_retrieval(self, query: str, results: List[Dict], expiry: int = 600) -> bool:
        """缓存向量检索结果"""
        key = f"cache:retrieval:{hash(query) & 0xFFFFFFFF}"
        return self.set(key, results, expiry)

    def get_cached_retrieval(self, query: str) -> Optional[List[Dict]]:
        """获取缓存的检索结果"""
        key = f"cache:retrieval:{hash(query) & 0xFFFFFFFF}"
        return self.get(key)

    # ========== 对话上下文缓存 ==========

    def cache_conversation(self, thread_id: str, messages: List[Dict], expiry: int = 1800) -> bool:
        """缓存对话上下文"""
        key = f"conversation:{thread_id}"
        return self.set(key, messages, expiry)

    def get_conversation(self, thread_id: str) -> Optional[List[Dict]]:
        """获取缓存的对话上下文"""
        key = f"conversation:{thread_id}"
        return self.get(key)


# 全局单例
redis_manager = RedisManager()
