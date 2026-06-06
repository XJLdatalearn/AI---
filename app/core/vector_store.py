"""
ChromaDB 向量数据库管理器

基于 ChromaDB 的纯 Python 实现，无需额外服务：
- 自动持久化到本地磁盘
- 支持文本 Embedding（调用 DashScope API）
- 支持菜谱文档的增删改查
- 支持语义相似度检索
- 延迟初始化：第一次使用时才加载
"""

import os
from typing import List, Dict, Optional, Any
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.core.config import settings
from app.common.logger import logger


class DashScopeEmbeddings(Embeddings):
    """
    DashScope Embedding 适配器

    兼容 LangChain 的 Embeddings 接口，调用通义千问 text-embedding-v3
    """

    def __init__(self):
        self.api_key = settings.EMBEDDING_API_KEY or settings.LLM_API_KEY
        self.base_url = settings.EMBEDDING_BASE_URL or settings.LLM_BASE_URL
        self.model = settings.EMBEDDING_MODEL
        self.dimension = settings.EMBEDDING_DIMENSION

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量文本嵌入"""
        import openai
        client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
        try:
            resp = client.embeddings.create(
                model=self.model,
                input=texts,
                dimensions=self.dimension,
            )
            return [item.embedding for item in resp.data]
        except Exception as e:
            logger.error(f"[DashScopeEmbeddings] embed_documents 失败: {e}")
            raise

    def embed_query(self, text: str) -> List[float]:
        """单条文本嵌入"""
        result = self.embed_documents([text])
        return result[0]


class VectorStoreManager:
    """
    ChromaDB 向量存储管理器

    自动处理：
    - 目录创建与持久化
    - Embedding 模型初始化
    - 文档的增删查
    - 延迟初始化（第一次使用时才加载）
    """

    def __init__(self):
        self.collection_name = settings.CHROMA_COLLECTION_NAME
        self.persist_dir = str(settings.chroma_db_path)
        self.embeddings = DashScopeEmbeddings()
        self.vector_store: Optional[Chroma] = None
        self._initialized = False

    def _ensure_initialized(self):
        """确保向量存储已初始化（延迟加载）"""
        if self._initialized and self.vector_store:
            return

        os.makedirs(self.persist_dir, exist_ok=True)

        try:
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_dir,
            )
            self._initialized = True
            count = self.vector_store._collection.count()
            logger.info(f"[VectorStoreManager] ChromaDB 加载成功，当前文档数: {count}")
        except Exception as e:
            logger.error(f"[VectorStoreManager] ChromaDB 初始化失败: {e}")
            raise

    def add_documents(self, documents: List[Document], batch_size: int = 10) -> List[str]:
        """
        添加文档到向量库（分批处理，避免 API 限制）

        Args:
            documents: LangChain Document 列表
            batch_size: 每批处理的文档数，默认 10（DashScope 限制）

        Returns:
            List[str]: 文档 ID 列表
        """
        self._ensure_initialized()
        all_ids = []

        try:
            # 分批处理
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                batch_ids = self.vector_store.add_documents(batch)
                all_ids.extend(batch_ids)
                logger.info(f"[VectorStoreManager] 成功添加批次 {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}, {len(batch_ids)} 条文档")

            logger.info(f"[VectorStoreManager] 总共成功添加 {len(all_ids)} 条文档")
            return all_ids
        except Exception as e:
            logger.error(f"[VectorStoreManager] 添加文档失败: {e}")
            raise

    def similarity_search(
        self,
        query: str,
        k: int = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        语义相似度检索

        Args:
            query: 查询文本
            k: 返回数量，默认使用配置中的 RAG_TOP_K
            filter_dict: 过滤条件，如 {"cuisine": "川菜"}

        Returns:
            List[Document]: 检索到的文档列表
        """
        self._ensure_initialized()

        k = k or settings.RAG_TOP_K
        try:
            results = self.vector_store.similarity_search(
                query=query,
                k=k,
                filter=filter_dict,
            )
            logger.info(f"[VectorStoreManager] 检索 '{query}' 返回 {len(results)} 条结果")
            return results
        except Exception as e:
            logger.error(f"[VectorStoreManager] 检索失败: {e}")
            return []

    def delete_by_source(self, source: str) -> bool:
        """
        按来源删除文档

        Args:
            source: 文档来源标识
        """
        self._ensure_initialized()
        try:
            self.vector_store.delete(where={"source": source})
            logger.info(f"[VectorStoreManager] 已删除 source={source} 的文档")
            return True
        except Exception as e:
            logger.error(f"[VectorStoreManager] 删除文档失败: {e}")
            return False

    def get_document_count(self) -> int:
        """获取当前文档总数"""
        self._ensure_initialized()
        return self.vector_store._collection.count()

    def clear(self) -> bool:
        """清空所有文档"""
        self._ensure_initialized()
        try:
            self.vector_store.delete_collection()
            self._initialized = False
            self._ensure_initialized()
            logger.info("[VectorStoreManager] 已清空向量库")
            return True
        except Exception as e:
            logger.error(f"[VectorStoreManager] 清空失败: {e}")
            return False


# 全局单例
vector_store = VectorStoreManager()
