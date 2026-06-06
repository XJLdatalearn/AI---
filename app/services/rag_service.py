"""
RAG（检索增强生成）服务

核心流程：
1. 向量检索：根据用户食材/问题，从 ChromaDB 检索相关菜谱
2. Redis 缓存：高频查询命中缓存直接返回
3. 上下文构建：将检索结果格式化为 LLM 可用的上下文
4. 增强生成：LLM 基于检索结果生成推荐

支持两种检索模式：
- RAG 模式：优先查本地向量库，再让 LLM 生成
- Web 搜索模式：Tavily 实时搜索（保留原有能力）
"""

import json
from typing import List, Dict, Optional, Any
from pathlib import Path

from langchain_core.documents import Document

from app.core.config import settings
from app.core.vector_store import vector_store
from app.core.redis_manager import redis_manager
from app.common.logger import logger


class RAGService:
    """
    RAG 服务

    提供菜谱向量检索、缓存管理、上下文构建等功能
    """

    def __init__(self):
        self.top_k = settings.RAG_TOP_K
        self.similarity_threshold = settings.RAG_SIMILARITY_THRESHOLD
        self.enable_rag = settings.ENABLE_RAG

    def retrieve_recipes(
        self,
        query: str,
        cuisine_type: Optional[str] = None,
        top_k: int = None,
    ) -> List[Document]:
        """
        检索相关菜谱

        Args:
            query: 用户查询（食材列表或问题）
            cuisine_type: 菜系过滤，如 "川菜"、"粤菜"
            top_k: 返回数量

        Returns:
            List[Document]: 检索到的菜谱文档
        """
        if not self.enable_rag:
            logger.info("[RAGService] RAG 已禁用，跳过向量检索")
            return []

        # 1. 检查 Redis 缓存
        cached = redis_manager.get_cached_retrieval(query)
        if cached:
            logger.info(f"[RAGService] 命中缓存: {query}")
            # 将缓存数据还原为 Document 对象
            return [Document(page_content=item["content"], metadata=item["metadata"]) for item in cached]

        # 2. 构建过滤条件
        filter_dict = None
        if cuisine_type:
            filter_dict = {"cuisine": cuisine_type}

        # 3. 执行向量检索
        k = top_k or self.top_k
        results = vector_store.similarity_search(query, k=k, filter_dict=filter_dict)

        # 4. 存入缓存
        if results:
            cache_data = [
                {"content": doc.page_content, "metadata": doc.metadata}
                for doc in results
            ]
            redis_manager.cache_retrieval(query, cache_data)

        return results

    def build_rag_context(self, query: str, docs: List[Document]) -> str:
        """
        构建 RAG 上下文

        Args:
            query: 用户查询
            docs: 检索到的菜谱文档

        Returns:
            str: 格式化后的上下文文本
        """
        if not docs:
            return ""

        context_parts = []
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            title = meta.get("title", "未知菜谱")
            cuisine = meta.get("cuisine", "")
            difficulty = meta.get("difficulty", "")
            time_cost = meta.get("time", "")

            part = f"""
【菜谱 {i}】{title}
菜系：{cuisine}
难度：{difficulty}
时间：{time_cost}
{doc.page_content}
"""
            context_parts.append(part)

        return "\n---\n".join(context_parts)

    def search_with_fallback(
        self,
        query: str,
        use_rag: bool = True,
        use_web: bool = True,
    ) -> Dict[str, Any]:
        """
        混合检索：RAG + Web 搜索兜底

        Args:
            query: 用户查询
            use_rag: 是否使用向量检索
            use_web: 是否使用 Web 搜索兜底

        Returns:
            Dict: {
                "rag_results": List[Document],
                "context": str,
                "source": "rag" | "web" | "none"
            }
        """
        rag_docs = []
        context = ""
        source = "none"

        # 1. 优先 RAG
        if use_rag and self.enable_rag:
            rag_docs = self.retrieve_recipes(query)
            if rag_docs:
                context = self.build_rag_context(query, rag_docs)
                source = "rag"
                logger.info(f"[RAGService] RAG 检索命中 {len(rag_docs)} 条菜谱")

        # 2. RAG 无结果，Web 搜索兜底
        if not rag_docs and use_web:
            source = "web"
            logger.info("[RAGService] RAG 无结果，将使用 Web 搜索")

        return {
            "rag_results": rag_docs,
            "context": context,
            "source": source,
        }

    def initialize_recipe_database(self, recipes_file: str = None) -> int:
        """
        初始化菜谱数据库

        从 JSON 文件加载菜谱数据，向量化后存入 ChromaDB

        Args:
            recipes_file: 菜谱 JSON 文件路径，默认使用 app/data/recipes.json

        Returns:
            int: 成功导入的菜谱数量
        """
        if recipes_file is None:
            project_root = Path(__file__).parent.parent.parent
            recipes_file = str(project_root / "app" / "data" / "recipes.json")

        file_path = Path(recipes_file)
        if not file_path.exists():
            logger.warning(f"[RAGService] 菜谱文件不存在: {recipes_file}")
            return 0

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                recipes = json.load(f)
        except Exception as e:
            logger.error(f"[RAGService] 读取菜谱文件失败: {e}")
            return 0

        documents = []
        for recipe in recipes:
            # 构建文档内容
            content = f"""
食材：{', '.join(recipe.get('ingredients', []))}
步骤：{' '.join(recipe.get('steps', []))}
营养：{recipe.get('nutrition', '')}
"""
            metadata = {
                "title": recipe.get("name", "未知"),
                "cuisine": recipe.get("cuisine", ""),
                "difficulty": recipe.get("difficulty", ""),
                "time": recipe.get("time", ""),
                "source": "recipes.json",
            }
            documents.append(Document(page_content=content, metadata=metadata))

        if not documents:
            logger.warning("[RAGService] 菜谱数据为空")
            return 0

        try:
            vector_store.add_documents(documents)
            logger.info(f"[RAGService] 成功导入 {len(documents)} 条菜谱到向量库")
            return len(documents)
        except Exception as e:
            logger.error(f"[RAGService] 导入菜谱失败: {e}")
            return 0


# 全局单例
rag_service = RAGService()
