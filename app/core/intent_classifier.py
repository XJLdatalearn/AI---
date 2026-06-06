"""
意图识别模块

基于 LLM 的意图分类器，支持：
- 推荐菜谱（默认）
- 营养分析
- 食材替换建议
- 烹饪技巧
- 闲聊/其他

支持置信度阈值控制，低置信度时默认走推荐菜谱
"""

import json
from enum import Enum
from typing import Dict, Any, Optional
from dataclasses import dataclass

from app.core.config import settings
from app.common.logger import logger


class IntentType(str, Enum):
    """意图类型枚举"""
    RECIPE_RECOMMENDATION = "recipe_recommendation"  # 推荐菜谱
    NUTRITION_ANALYSIS = "nutrition_analysis"          # 营养分析
    INGREDIENT_SUBSTITUTE = "ingredient_substitute"    # 食材替换
    COOKING_TIPS = "cooking_tips"                      # 烹饪技巧
    CHITCHAT = "chitchat"                              # 闲聊
    UNKNOWN = "unknown"                                # 未知


@dataclass
class IntentResult:
    """意图识别结果"""
    intent: IntentType
    confidence: float
    reason: str
    entities: Dict[str, Any]  # 提取的实体（食材、菜系等）


class IntentClassifier:
    """
    意图分类器

    使用 LLM 进行零样本意图分类（延迟初始化）
    """

    def __init__(self):
        self.confidence_threshold = settings.INTENT_CONFIDENCE_THRESHOLD if hasattr(settings, 'INTENT_CONFIDENCE_THRESHOLD') else 0.7
        self._llm = None
        self._has_llm = None

    def _init_llm(self):
        """延迟初始化 LLM 客户端"""
        if self._has_llm is not None:
            return

        try:
            from langchain.chat_models import init_chat_model
            self._llm = init_chat_model(
                model=settings.LLM_MODEL,
                model_provider=settings.LLM_MODEL_PROVIDER,
                api_key=settings.LLM_API_KEY,
                base_url=settings.LLM_BASE_URL,
                temperature=0.1,  # 低温度，确定性输出
            )
            self._has_llm = True
            logger.info("[IntentClassifier] LLM 初始化成功")
        except Exception as e:
            logger.warning(f"[IntentClassifier] LLM 初始化失败: {e}，将使用规则匹配")
            self._has_llm = False

    @property
    def llm(self):
        """获取 LLM 实例（延迟加载）"""
        if self._llm is None:
            self._init_llm()
        return self._llm

    def classify(self, query: str, context: str = "") -> IntentResult:
        """
        识别用户意图

        Args:
            query: 用户输入
            context: 对话上下文（可选）

        Returns:
            IntentResult: 意图识别结果
        """
        if self._has_llm:
            return self._classify_with_llm(query, context)
        else:
            return self._classify_with_rules(query)

    def _classify_with_llm(self, query: str, context: str = "") -> IntentResult:
        """使用 LLM 进行意图分类"""
        prompt = f"""请分析以下用户输入的意图，判断用户想要做什么。

【对话上下文】
{context if context else "无"}

【用户输入】
{query}

【意图分类】
1. recipe_recommendation - 推荐菜谱，例如：
   - "我有番茄和鸡蛋，能做什么菜"
   - "推荐几道简单的晚餐"
   - "牛肉怎么做好吃"

2. nutrition_analysis - 营养分析，例如：
   - "番茄炒蛋有什么营养"
   - "这道菜热量高吗"
   - "减脂期能吃这个吗"

3. ingredient_substitute - 食材替换，例如：
   - "没有牛肉用什么代替"
   - "可以用鸡肉替换猪肉吗"
   - "没有淀粉怎么办"

4. cooking_tips - 烹饪技巧，例如：
   - "怎么切土豆丝不会断"
   - "炒鸡蛋怎么更嫩"
   - "红烧肉要炖多久"

5. chitchat - 闲聊，例如：
   - "你好"
   - "谢谢"
   - "今天天气怎么样"

【输出格式】
请直接返回 JSON，不要其他解释：
{{
    "intent": "意图类型",
    "confidence": 0.0-1.0,
    "reason": "判断理由",
    "entities": {{
        "ingredients": ["提取的食材"],
        "cuisine": "菜系",
        "dish": "菜名"
    }}
}}

【你的输出】"""

        try:
            from langchain_core.messages import HumanMessage
            message = HumanMessage(content=prompt)
            response = self.llm.invoke([message])
            content = response.content.strip()

            # 提取 JSON
            if "{" in content and "}" in content:
                json_str = content[content.find("{"):content.rfind("}")+1]
                parsed = json.loads(json_str)

                intent_str = parsed.get("intent", "unknown")
                confidence = float(parsed.get("confidence", 0.5))
                reason = parsed.get("reason", "")
                entities = parsed.get("entities", {})

                # 映射到枚举
                try:
                    intent = IntentType(intent_str)
                except ValueError:
                    intent = IntentType.UNKNOWN

                # 置信度阈值控制
                if confidence < self.confidence_threshold:
                    intent = IntentType.RECIPE_RECOMMENDATION
                    reason = f"置信度{confidence:.2f}低于阈值，默认走推荐菜谱"
                    confidence = 0.5

                return IntentResult(
                    intent=intent,
                    confidence=confidence,
                    reason=reason,
                    entities=entities
                )
            else:
                raise ValueError("LLM 返回格式不正确")

        except Exception as e:
            logger.error(f"[IntentClassifier] LLM 分类失败: {e}")
            return self._classify_with_rules(query)

    def _classify_with_rules(self, query: str) -> IntentResult:
        """基于规则的意图分类（兜底方案）"""
        query_lower = query.lower()

        # 营养分析关键词
        nutrition_keywords = ["营养", "热量", "卡路里", "蛋白质", "脂肪", "维生素", "健康吗", "减脂", "增肌"]
        if any(kw in query_lower for kw in nutrition_keywords):
            return IntentResult(
                intent=IntentType.NUTRITION_ANALYSIS,
                confidence=0.8,
                reason="规则匹配：包含营养相关关键词",
                entities=self._extract_entities(query)
            )

        # 食材替换关键词
        substitute_keywords = ["代替", "替换", "没有", "不用", "换成", "替代"]
        if any(kw in query_lower for kw in substitute_keywords):
            return IntentResult(
                intent=IntentType.INGREDIENT_SUBSTITUTE,
                confidence=0.8,
                reason="规则匹配：包含替换相关关键词",
                entities=self._extract_entities(query)
            )

        # 烹饪技巧关键词
        tips_keywords = ["怎么", "如何", "技巧", "窍门", "方法", "步骤", "时间", "火候", "刀工"]
        if any(kw in query_lower for kw in tips_keywords):
            return IntentResult(
                intent=IntentType.COOKING_TIPS,
                confidence=0.7,
                reason="规则匹配：包含技巧相关关键词",
                entities=self._extract_entities(query)
            )

        # 闲聊关键词
        chitchat_keywords = ["你好", "谢谢", "再见", "拜拜", "天气", "时间", "笑话"]
        if any(kw in query_lower for kw in chitchat_keywords):
            return IntentResult(
                intent=IntentType.CHITCHAT,
                confidence=0.9,
                reason="规则匹配：包含闲聊关键词",
                entities={}
            )

        # 默认：推荐菜谱
        return IntentResult(
            intent=IntentType.RECIPE_RECOMMENDATION,
            confidence=0.6,
            reason="默认分类：推荐菜谱",
            entities=self._extract_entities(query)
        )

    def _extract_entities(self, query: str) -> Dict[str, Any]:
        """简单实体提取"""
        entities = {
            "ingredients": [],
            "cuisine": "",
            "dish": ""
        }

        # 常见食材列表
        common_ingredients = [
            "番茄", "西红柿", "鸡蛋", "土豆", "牛肉", "猪肉", "鸡肉", "鱼", "虾",
            "豆腐", "青菜", "白菜", "黄瓜", "茄子", "胡萝卜", "洋葱", "蒜", "姜",
            "葱", "辣椒", "木耳", "紫菜", "排骨", "鸡翅"
        ]

        for ingredient in common_ingredients:
            if ingredient in query:
                entities["ingredients"].append(ingredient)

        # 常见菜系
        cuisines = ["川菜", "粤菜", "东北菜", "湘菜", "鲁菜", "家常菜", "凉菜"]
        for cuisine in cuisines:
            if cuisine in query:
                entities["cuisine"] = cuisine
                break

        return entities


# 全局单例
intent_classifier = IntentClassifier()
