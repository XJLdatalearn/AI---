from langchain_core.messages import AIMessageChunk

from app.common.logger import logger
from app.core.config import settings
from app.core.redis_manager import redis_manager
from app.services.rag_service import rag_service
from app.services.intent_service import intent_service
from langchain_tavily import TavilySearch
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.agents import create_agent
from langchain.messages import HumanMessage, SystemMessage, AIMessage
import sqlite3


# ==================== 1. 配置校验 ====================
missing = settings.check_required()
if missing:
    logger.warning(f"[配置缺失] 以下必填项未设置: {missing}")


# ==================== 2. 定义工具 ====================
web_search = TavilySearch(
    api_key=settings.TAVILY_API_KEY,
)


# ==================== 3. 初始化模型 LLM ====================
llm = init_chat_model(
    model=settings.LLM_MODEL,
    model_provider=settings.LLM_MODEL_PROVIDER,
    api_key=settings.LLM_API_KEY,
    base_url=settings.LLM_BASE_URL,
    temperature=settings.LLM_TEMPERATURE,
)


# ==================== 4. 初始化 Checkpointer ====================
db_path = settings.database_path
connection = sqlite3.connect(str(db_path), check_same_thread=False)
checkpointer = SqliteSaver(connection)
checkpointer.setup()


# ==================== 5. 初始化智能体 ====================
system_prompt = """
你是一名私人厨师。收到用户提供的食材照片或清单后，请按以下流程操作：
1.识别和评估食材：若用户提供照片，首先辨识所有可见食材。基于食材的外观状态，评估其新鲜度与可用量，整理出一份"当前可用食材清单"。
2.智能食谱检索：优先调用 web_search 工具，以"可用食材清单"为核心关键词，查找可行菜谱。
3.多维度评估与排序：从营养价值和制作难度两个维度对检索到的候选食谱进行量化打分，并根据得分排序，制作简单且营养丰富的排名靠前。
4.结构化方案输出：把排序后的食谱整理为一份结构清晰的建议报告，要包含食谱信息、得分、推荐理由、食谱的参考图片，帮助用户快速做出决策。

请严格按照流程，优先调用 web_search 工具搜索食谱，搜索不到的情况下才能自己发挥。
"""

agent = create_agent(
    model=llm,
    tools=[web_search],
    checkpointer=checkpointer,
    system_prompt=system_prompt,
)


# ==================== 6. 延迟初始化 RAG 向量库 ====================
_rag_initialized = False

def _ensure_rag_initialized():
    """延迟初始化 RAG 向量库（第一次查询时才加载）"""
    global _rag_initialized
    if _rag_initialized:
        return
    try:
        imported_count = rag_service.initialize_recipe_database()
        logger.info(f"[RAG] 向量库初始化完成，导入 {imported_count} 条菜谱")
        _rag_initialized = True
    except Exception as e:
        logger.warning(f"[RAG] 向量库初始化失败: {e}，将仅使用 Web 搜索")


# ==================== 7. 流式对话（集成意图识别 + RAG + Redis） ====================
async def search_recipes(prompt: str, image: str, thread_id: str):
    """
    调用 Agent 搜索食谱（支持意图识别路由）

    流程：
    1. 意图识别
    2. 根据意图路由到不同处理逻辑
    3. 流式返回结果
    """
    logger.info(f"[用户]: {prompt}, image: {image}, thread_id: {thread_id}")

    # 使用意图服务处理（包含意图识别 + 路由）
    async for chunk in intent_service.process(prompt, image, thread_id):
        yield chunk


# ==================== 8. 会话管理 ====================
def clear_messages(thread_id: str):
    """清空会话"""
    logger.info(f"清空历史消息，thread_id: {thread_id}")
    # 同时清理 SQLite 和 Redis
    try:
        checkpointer.delete({"configurable": {"thread_id": thread_id}})
    except Exception:
        pass
    try:
        redis_manager.delete(f"conversation:{thread_id}")
    except Exception:
        pass


def get_messages(thread_id: str) -> list[dict[str, str]]:
    """获取会话历史"""
    logger.info(f"获取历史消息，thread_id: {thread_id}")

    # 优先从 Redis 获取
    cached = redis_manager.get_conversation(thread_id)
    if cached:
        logger.info(f"[Redis] 命中会话缓存: {thread_id}")
        return cached

    # 从 SQLite 获取
    checkpoint = checkpointer.get({"configurable": {"thread_id": thread_id}})
    if not checkpoint:
        return []

    channel_values = checkpoint.get("channel_values")
    if not channel_values:
        return []

    messages = channel_values.get("messages", [])
    if not messages:
        return []

    result = []
    for msg in messages:
        if not msg.content:
            continue
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})

    # 缓存到 Redis
    redis_manager.cache_conversation(thread_id, result)
    return result
