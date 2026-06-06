"""
统一配置管理模块

基于 Pydantic Settings 实现，支持：
- .env 文件加载
- 环境变量覆盖
- 类型校验与默认值
- 启动时必填项检查
"""

from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field, validator
from dotenv import load_dotenv

# 加载 .env（从项目根目录）
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_path)


class Settings(BaseSettings):
    """
    应用全局配置

    读取优先级：环境变量 > .env 文件 > 默认值
    """

    # ==================== 服务配置 ====================
    HOST: str = Field(default="127.0.0.1", description="服务监听地址")
    PORT: int = Field(default=8001, description="服务监听端口")
    LOG_LEVEL: str = Field(default="INFO", description="日志级别: DEBUG/INFO/WARNING/ERROR")

    # ==================== LLM 配置 ====================
    LLM_MODEL: str = Field(default="qwen3.7-plus", description="主模型名称")
    LLM_MODEL_PROVIDER: str = Field(default="openai", description="模型提供商")
    LLM_API_KEY: str = Field(default="", description="大模型 API Key")
    LLM_BASE_URL: str = Field(default="", description="大模型 Base URL")
    LLM_TEMPERATURE: float = Field(default=0.7, description="采样温度")
    LLM_MAX_TOKENS: int = Field(default=2048, description="最大生成 token 数")
    LLM_TIMEOUT: int = Field(default=30, description="LLM 调用超时(秒)")

    # ==================== Embedding 配置 ====================
    EMBEDDING_API_KEY: str = Field(default="", description="Embedding API Key")
    EMBEDDING_BASE_URL: str = Field(default="", description="Embedding Base URL")
    EMBEDDING_MODEL: str = Field(default="text-embedding-v3", description="Embedding 模型名")
    EMBEDDING_DIMENSION: int = Field(default=1024, description="Embedding 向量维度")

    # ==================== 工具配置 ====================
    TAVILY_API_KEY: str = Field(default="", description="Tavily 搜索 API Key")

    # ==================== OSS 对象存储配置 ====================
    OSS_ACCESS_KEY_ID: str = Field(default="", description="阿里云 OSS AccessKeyId")
    OSS_ACCESS_KEY_SECRET: str = Field(default="", description="阿里云 OSS AccessKeySecret")
    OSS_BUCKET: str = Field(default="", description="OSS Bucket 名称")
    OSS_ENDPOINT: str = Field(default="oss-cn-beijing.aliyuncs.com", description="OSS Endpoint")
    OSS_REGION: str = Field(default="cn-beijing", description="OSS Region")

    # ==================== SQLite 数据库配置 ====================
    DATABASE_DIR: str = Field(default="app/db", description="SQLite 数据库目录（相对项目根目录）")
    DATABASE_NAME: str = Field(default="personal_chief.db", description="SQLite 数据库文件名")

    # ==================== Redis 配置 ====================
    REDIS_HOST: str = Field(default="localhost", description="Redis 主机地址")
    REDIS_PORT: int = Field(default=6379, description="Redis 端口")
    REDIS_DB: int = Field(default=0, description="Redis 默认数据库")
    REDIS_PASSWORD: str = Field(default="", description="Redis 密码")
    REDIS_DECODE_RESPONSES: bool = Field(default=True, description="Redis 是否解码响应")
    REDIS_TIMEOUT: int = Field(default=30, description="Redis 连接超时(秒)")
    CONVERSATION_TIMEOUT: int = Field(default=1800, description="会话超时时间(秒)")

    # ==================== 向量数据库(ChromaDB)配置 ====================
    CHROMA_DB_DIR: str = Field(default="app/db/chroma", description="ChromaDB 持久化目录")
    CHROMA_COLLECTION_NAME: str = Field(default="recipes", description="ChromaDB 集合名称")

    # ==================== RAG 配置 ====================
    RAG_TOP_K: int = Field(default=5, description="向量检索返回的 top_k 数量")
    RAG_SIMILARITY_THRESHOLD: float = Field(default=0.7, description="向量检索相似度阈值")
    ENABLE_RAG: bool = Field(default=True, description="是否启用 RAG 向量检索")

    # ==================== LangSmith 配置（可选） ====================
    LANGSMITH_API_KEY: str = Field(default="", description="LangSmith API Key")
    LANGSMITH_TRACING: bool = Field(default=False, description="是否启用 LangSmith Tracing")
    LANGSMITH_PROJECT: str = Field(default="ai_sichu", description="LangSmith 项目名称")

    @validator("LOG_LEVEL")
    def validate_log_level(cls, v):
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in allowed:
            raise ValueError(f"LOG_LEVEL 必须是 {allowed} 之一，当前值: {v}")
        return v_upper

    @property
    def database_path(self) -> Path:
        """获取 SQLite 数据库完整路径"""
        project_root = Path(__file__).parent.parent.parent
        return project_root / self.DATABASE_DIR / self.DATABASE_NAME

    @property
    def chroma_db_path(self) -> Path:
        """获取 ChromaDB 持久化目录完整路径"""
        project_root = Path(__file__).parent.parent.parent
        return project_root / self.CHROMA_DB_DIR

    def check_required(self) -> list[str]:
        """
        检查必填配置项是否已设置

        Returns:
            list[str]: 缺失的配置项名称列表，为空表示全部就绪
        """
        required = {
            "LLM_API_KEY": self.LLM_API_KEY,
            "TAVILY_API_KEY": self.TAVILY_API_KEY,
            "OSS_ACCESS_KEY_ID": self.OSS_ACCESS_KEY_ID,
            "OSS_ACCESS_KEY_SECRET": self.OSS_ACCESS_KEY_SECRET,
            "OSS_BUCKET": self.OSS_BUCKET,
        }
        missing = [name for name, value in required.items() if not value or not str(value).strip()]
        return missing

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"


# 全局单例
settings = Settings()
