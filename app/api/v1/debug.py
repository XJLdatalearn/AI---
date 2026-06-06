"""
调试接口路由

用于开发和测试阶段验证各模块功能：
- RAG 向量检索测试
- Redis 缓存测试
- 向量库状态查询
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from app.core.config import settings
from app.core.vector_store import vector_store
from app.core.redis_manager import redis_manager
from app.core.intent_classifier import intent_classifier, IntentType
from app.services.rag_service import rag_service
from app.common.logger import logger

router = APIRouter(prefix="/debug", tags=["调试接口"])


# ==================== 数据模型 ====================

class RAGTestRequest(BaseModel):
    """RAG 测试请求"""
    query: str
    top_k: int = 5


class RAGTestResponse(BaseModel):
    """RAG 测试响应"""
    query: str
    source: str  # "rag" | "cache" | "none"
    results_count: int
    results: List[Dict[str, Any]]
    context: str
    vector_db_count: int
    rag_enabled: bool


class RedisTestResponse(BaseModel):
    """Redis 测试响应"""
    redis_available: bool
    test_key: str
    test_value: str
    get_value: Optional[str]
    memory_mode: bool


class VectorDBStatusResponse(BaseModel):
    """向量库状态响应"""
    chroma_db_path: str
    collection_name: str
    document_count: int
    embedding_model: str
    embedding_dimension: int


# ==================== RAG 调试接口 ====================

@router.get("/rag", response_model=RAGTestResponse)
async def test_rag_retrieval(
    query: str = Query(..., description="查询文本，如：番茄、鸡蛋、牛肉"),
    top_k: int = Query(default=5, description="返回结果数量"),
    use_cache: bool = Query(default=True, description="是否使用缓存"),
):
    """
    测试 RAG 向量检索功能

    示例：
    - GET /api/v1/debug/rag?query=番茄
    - GET /api/v1/debug/rag?query=鸡蛋&top_k=3
    """
    logger.info(f"[Debug] RAG 测试查询: {query}")

    # 检查向量库文档数
    try:
        vector_count = vector_store.get_document_count()
    except Exception as e:
        logger.warning(f"[Debug] 获取向量库文档数失败: {e}")
        vector_count = 0

    # 执行检索
    try:
        if use_cache:
            result = rag_service.search_with_fallback(query, use_rag=True, use_web=False)
        else:
            # 跳过缓存，直接检索
            docs = vector_store.similarity_search(query, k=top_k)
            result = {
                "rag_results": docs,
                "context": rag_service.build_rag_context(query, docs),
                "source": "rag" if docs else "none",
            }

        # 格式化结果
        formatted_results = []
        for doc in result.get("rag_results", []):
            formatted_results.append({
                "title": doc.metadata.get("title", "未知"),
                "cuisine": doc.metadata.get("cuisine", ""),
                "difficulty": doc.metadata.get("difficulty", ""),
                "time": doc.metadata.get("time", ""),
                "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            })

        return RAGTestResponse(
            query=query,
            source=result.get("source", "none"),
            results_count=len(formatted_results),
            results=formatted_results,
            context=result.get("context", "")[:500] + "..." if len(result.get("context", "")) > 500 else result.get("context", ""),
            vector_db_count=vector_count,
            rag_enabled=settings.ENABLE_RAG,
        )

    except Exception as e:
        logger.error(f"[Debug] RAG 检索失败: {e}")
        return RAGTestResponse(
            query=query,
            source="error",
            results_count=0,
            results=[],
            context=f"检索失败: {str(e)}",
            vector_db_count=vector_count,
            rag_enabled=settings.ENABLE_RAG,
        )


@router.post("/rag", response_model=RAGTestResponse)
async def test_rag_retrieval_post(request: RAGTestRequest):
    """POST 方式测试 RAG 检索"""
    return await test_rag_retrieval(query=request.query, top_k=request.top_k)


# ==================== Redis 调试接口 ====================

@router.get("/redis", response_model=RedisTestResponse)
async def test_redis():
    """
    测试 Redis 连接和缓存功能

    返回 Redis 是否可用、测试读写是否成功
    """
    test_key = "debug:test_key"
    test_value = "Hello from AI Chef!"

    # 写入测试
    set_success = redis_manager.set(test_key, test_value, expiry=60)

    # 读取测试
    get_value = redis_manager.get(test_key) if set_success else None

    # 检查是否是内存模式
    is_memory_mode = not redis_manager.is_available()

    return RedisTestResponse(
        redis_available=redis_manager.is_available(),
        test_key=test_key,
        test_value=test_value,
        get_value=get_value,
        memory_mode=is_memory_mode,
    )


@router.get("/redis/clear")
async def clear_redis_cache():
    """清空 Redis 缓存（仅调试使用）"""
    # 简单实现：删除所有以 cache: 和 conversation: 开头的键
    # 注意：生产环境慎用
    return {"message": "缓存清理功能待实现", "success": True}


# ==================== 向量库调试接口 ====================

@router.get("/vectordb/status", response_model=VectorDBStatusResponse)
async def get_vector_db_status():
    """
    获取向量库状态

    返回当前文档数量、配置信息等
    """
    try:
        count = vector_store.get_document_count()
    except Exception as e:
        logger.warning(f"[Debug] 获取向量库状态失败: {e}")
        count = 0

    return VectorDBStatusResponse(
        chroma_db_path=str(settings.chroma_db_path),
        collection_name=settings.CHROMA_COLLECTION_NAME,
        document_count=count,
        embedding_model=settings.EMBEDDING_MODEL,
        embedding_dimension=settings.EMBEDDING_DIMENSION,
    )


@router.post("/vectordb/init")
async def init_vector_db():
    """
    手动触发向量库初始化

    从 recipes.json 导入菜谱数据到向量库
    """
    try:
        count = rag_service.initialize_recipe_database()
        return {
            "success": True,
            "imported_count": count,
            "total_count": vector_store.get_document_count(),
            "message": f"成功导入 {count} 条菜谱",
        }
    except Exception as e:
        logger.error(f"[Debug] 向量库初始化失败: {e}")
        return {
            "success": False,
            "imported_count": 0,
            "total_count": 0,
            "message": f"初始化失败: {str(e)}",
        }


@router.get("/vectordb/clear")
async def clear_vector_db():
    """清空向量库（仅调试使用）"""
    try:
        success = vector_store.clear()
        return {
            "success": success,
            "message": "向量库已清空" if success else "清空失败",
        }
    except Exception as e:
        return {
            "success": False,
            "message": f"清空失败: {str(e)}",
        }


# ==================== 综合状态接口 ====================

# ==================== 意图识别调试接口 ====================

class IntentTestResponse(BaseModel):
    """意图识别测试响应"""
    query: str
    intent: str
    confidence: float
    reason: str
    entities: Dict[str, Any]


@router.get("/intent", response_model=IntentTestResponse)
async def test_intent_classification(
    query: str = Query(..., description="用户输入，如：番茄炒蛋有什么营养"),
):
    """
    测试意图识别功能

    示例：
    - GET /api/v1/debug/intent?query=番茄炒蛋有什么营养
    - GET /api/v1/debug/intent?query=没有牛肉用什么代替
    - GET /api/v1/debug/intent?query=怎么切土豆丝
    """
    result = intent_classifier.classify(query)

    return IntentTestResponse(
        query=query,
        intent=result.intent.value,
        confidence=result.confidence,
        reason=result.reason,
        entities=result.entities,
    )


# ==================== 综合状态接口 ====================

@router.get("/status")
async def get_system_status():
    """
    获取系统整体状态

    汇总各模块状态信息
    """
    return {
        "rag_enabled": settings.ENABLE_RAG,
        "rag": {
            "document_count": vector_store.get_document_count(),
            "chroma_db_path": str(settings.chroma_db_path),
        },
        "redis": {
            "available": redis_manager.is_available(),
            "memory_mode": not redis_manager.is_available(),
        },
        "config": {
            "llm_model": settings.LLM_MODEL,
            "embedding_model": settings.EMBEDDING_MODEL,
            "rag_top_k": settings.RAG_TOP_K,
        },
    }
