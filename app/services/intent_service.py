"""
意图处理服务

根据识别到的意图，调用不同的处理逻辑：
- 推荐菜谱 → RAG 检索 + LLM 生成
- 营养分析 → 查询营养数据库 + 分析
- 食材替换 → 替换建议
- 烹饪技巧 → 技巧问答
- 闲聊 → 友好回复
"""

from typing import Dict, Any, AsyncGenerator

from app.core.intent_classifier import IntentClassifier, IntentResult, IntentType
from app.core.redis_manager import redis_manager
from app.services.rag_service import rag_service
from app.common.logger import logger


class IntentService:
    """
    意图处理服务

    根据意图类型路由到不同的处理函数
    """

    def __init__(self):
        self.classifier = IntentClassifier()

    async def process(
        self,
        query: str,
        image: str,
        thread_id: str,
        context: str = ""
    ) -> AsyncGenerator[str, None]:
        """
        处理用户请求（主入口）

        Args:
            query: 用户输入
            image: 图片 URL
            thread_id: 会话 ID
            context: 对话上下文

        Yields:
            str: 流式输出内容
        """
        # 1. 意图识别
        intent_result = self.classifier.classify(query, context)
        logger.info(f"[IntentService] 意图识别: {intent_result.intent.value}, 置信度: {intent_result.confidence:.2f}")

        # 2. 根据意图路由
        if intent_result.intent == IntentType.RECIPE_RECOMMENDATION:
            async for chunk in self._handle_recipe_recommendation(query, image, thread_id, intent_result):
                yield chunk

        elif intent_result.intent == IntentType.NUTRITION_ANALYSIS:
            async for chunk in self._handle_nutrition_analysis(query, image, thread_id, intent_result):
                yield chunk

        elif intent_result.intent == IntentType.INGREDIENT_SUBSTITUTE:
            async for chunk in self._handle_ingredient_substitute(query, image, thread_id, intent_result):
                yield chunk

        elif intent_result.intent == IntentType.COOKING_TIPS:
            async for chunk in self._handle_cooking_tips(query, image, thread_id, intent_result):
                yield chunk

        elif intent_result.intent == IntentType.CHITCHAT:
            async for chunk in self._handle_chitchat(query, image, thread_id, intent_result):
                yield chunk

        else:
            # 未知意图，默认走推荐菜谱
            async for chunk in self._handle_recipe_recommendation(query, image, thread_id, intent_result):
                yield chunk

    async def _handle_recipe_recommendation(
        self,
        query: str,
        image: str,
        thread_id: str,
        intent_result: IntentResult
    ) -> AsyncGenerator[str, None]:
        """处理推荐菜谱意图"""
        logger.info(f"[IntentService] 处理推荐菜谱: {query}")

        # 复用原有的 search_recipes 逻辑
        from app.agents.personal_chief import search_recipes as original_search
        async for chunk in original_search(query, image, thread_id):
            yield chunk

    async def _handle_nutrition_analysis(
        self,
        query: str,
        image: str,
        thread_id: str,
        intent_result: IntentResult
    ) -> AsyncGenerator[str, None]:
        """处理营养分析意图"""
        logger.info(f"[IntentService] 处理营养分析: {query}")

        # 先尝试 RAG 检索相关菜谱
        rag_result = rag_service.search_with_fallback(query, use_rag=True, use_web=False)

        # 构建营养分析提示词
        system_prompt = """你是一位专业的营养师。请分析用户询问的食物或菜谱的营养价值。

分析维度：
1. 主要营养成分（蛋白质、碳水、脂肪、维生素等）
2. 热量估算
3. 适合人群（减脂期、增肌期、老人、儿童等）
4. 食用建议

请用简洁易懂的方式回答。"""

        user_prompt = f"用户问题：{query}\n\n"
        if rag_result["context"]:
            user_prompt += f"相关菜谱信息：\n{rag_result['context']}\n\n"
        user_prompt += "请分析这道菜/这些食材的营养价值。"

        # 调用 LLM 生成回答
        from langchain_core.messages import SystemMessage, HumanMessage
        from app.agents.personal_chief import llm

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        try:
            for chunk in llm.stream(messages):
                if chunk.content:
                    yield chunk.content
        except Exception as e:
            logger.error(f"[IntentService] 营养分析失败: {e}")
            yield "抱歉，营养分析暂时无法进行，请稍后再试。"

    async def _handle_ingredient_substitute(
        self,
        query: str,
        image: str,
        thread_id: str,
        intent_result: IntentResult
    ) -> AsyncGenerator[str, None]:
        """处理食材替换意图"""
        logger.info(f"[IntentService] 处理食材替换: {query}")

        system_prompt = """你是一位经验丰富的厨师。用户想要替换菜谱中的某种食材，请给出合适的替代建议。

替代原则：
1. 口感相似性
2. 烹饪方式兼容性
3. 营养价值接近
4. 常见易得

请给出 2-3 个替代方案，并说明理由。"""

        user_prompt = f"用户问题：{query}\n\n请给出食材替换建议。"

        from langchain_core.messages import SystemMessage, HumanMessage
        from app.agents.personal_chief import llm

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        try:
            for chunk in llm.stream(messages):
                if chunk.content:
                    yield chunk.content
        except Exception as e:
            logger.error(f"[IntentService] 食材替换建议失败: {e}")
            yield "抱歉，暂时无法提供替换建议，请稍后再试。"

    async def _handle_cooking_tips(
        self,
        query: str,
        image: str,
        thread_id: str,
        intent_result: IntentResult
    ) -> AsyncGenerator[str, None]:
        """处理烹饪技巧意图"""
        logger.info(f"[IntentService] 处理烹饪技巧: {query}")

        system_prompt = """你是一位厨艺精湛的厨师。请回答用户的烹饪技巧问题。

回答要点：
1. 步骤清晰
2. 关键技巧点出
3. 常见错误提醒
4. 实用小窍门

请用简洁实用的方式回答。"""

        user_prompt = f"用户问题：{query}\n\n请给出烹饪技巧建议。"

        from langchain_core.messages import SystemMessage, HumanMessage
        from app.agents.personal_chief import llm

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        try:
            for chunk in llm.stream(messages):
                if chunk.content:
                    yield chunk.content
        except Exception as e:
            logger.error(f"[IntentService] 烹饪技巧回答失败: {e}")
            yield "抱歉，暂时无法回答这个问题，请稍后再试。"

    async def _handle_chitchat(
        self,
        query: str,
        image: str,
        thread_id: str,
        intent_result: IntentResult
    ) -> AsyncGenerator[str, None]:
        """处理闲聊意图"""
        logger.info(f"[IntentService] 处理闲聊: {query}")

        # 简单的闲聊回复
        chitchat_responses = {
            "你好": "你好！我是你的 AI 私厨，有什么可以帮你的吗？",
            "谢谢": "不客气！有问题随时找我。",
            "再见": "再见！祝你烹饪愉快！",
            "拜拜": "拜拜！期待下次为你服务！",
        }

        # 匹配关键词
        for keyword, response in chitchat_responses.items():
            if keyword in query:
                yield response
                return

        # 默认回复
        yield "你好！我是你的 AI 私厨，可以帮你推荐菜谱、分析营养、解答烹饪问题。今天想做什么菜呢？"


# 全局单例
intent_service = IntentService()
