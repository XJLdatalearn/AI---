# 🤖 AI 私人厨师 - 智能菜谱推荐系统

基于 **FastAPI + LangChain/LangGraph + RAG** 的智能菜谱推荐系统，支持多模态输入（文本+图片）、意图识别、向量检索和个性化推荐。

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-orange.svg)](https://python.langchain.com/)

---

## 📋 目录

- [功能特性](#功能特性)
- [技术架构](#技术架构)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [API 文档](#api-文档)
- [核心模块详解](#核心模块详解)
- [部署说明](#部署说明)
- [开发计划](#开发计划)

---

## ✨ 功能特性

### 1. 多模态交互
- **文本输入**：直接描述食材或烹饪需求
- **图片识别**：上传食材照片，AI 自动识别并推荐菜谱

### 2. 智能意图识别
系统自动识别用户意图，提供差异化服务：

| 意图类型 | 示例输入 | 处理方式 |
|---------|---------|---------|
| 🍳 推荐菜谱 | "番茄鸡蛋能做什么菜" | RAG 检索 + LLM 生成 |
| 🥗 营养分析 | "番茄炒蛋有什么营养" | 营养数据库 + 专业分析 |
| 🔄 食材替换 | "没有牛肉用什么代替" | 替换建议 + 理由说明 |
| 👨‍🍳 烹饪技巧 | "怎么切土豆丝" | 技巧问答 |
| 💬 闲聊 | "你好" | 友好回复 |

### 3. RAG 增强检索
- **本地向量库**：ChromaDB 存储菜谱知识库
- **语义检索**：基于 Embedding 的相似度匹配
- **混合检索**：本地检索 + Web 搜索兜底

### 4. 多级缓存策略
- **Redis 高频问题缓存**：缓存热门查询结果
- **检索结果缓存**：缓存 RAG 检索结果
- **会话缓存**：支持对话历史管理
- **自动降级**：Redis 不可用时自动切换内存存储

### 5. 对话管理
- 多会话支持（`thread_id` 隔离）
- 对话历史持久化（SQLite）
- 流式输出（SSE）

---

## 🏗️ 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                        前端层 (Next.js)                      │
│                   上传图片 / 文本输入 / 对话界面              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      API 网关层 (FastAPI)                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  /chat/stream │  │  /oss/presign │  │  /debug/*        │  │
│  │  流式对话     │  │  图片上传     │  │  调试接口        │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      业务逻辑层                              │
│  ┌──────────────────┐  ┌──────────────────┐                │
│  │ Intent Service   │  │ RAG Service      │                │
│  │ 意图识别与路由   │  │ 向量检索服务     │                │
│  └──────────────────┘  └──────────────────┘                │
│  ┌──────────────────┐  ┌──────────────────┐                │
│  │ Personal Chief   │  │ Redis Manager    │                │
│  │ Agent 智能体     │  │ 缓存管理器       │                │
│  └──────────────────┘  └──────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      基础设施层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ ChromaDB     │  │ Redis        │  │ SQLite           │  │
│  │ 向量数据库   │  │ 缓存层       │  │ 对话持久化       │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ DashScope    │  │ Tavily       │  │ 阿里云 OSS       │  │
│  │ Embedding    │  │ Web 搜索     │  │ 图片存储         │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 核心技术栈

| 层级 | 技术选型 | 说明 |
|-----|---------|------|
| Web 框架 | FastAPI | 高性能异步 Web 框架 |
| AI 框架 | LangChain / LangGraph | LLM 应用开发框架 |
| 向量数据库 | ChromaDB | 本地轻量级向量存储 |
| Embedding | DashScope (text-embedding-v3) | 阿里云文本向量模型 |
| LLM | Qwen3.7-plus | 通义千问大模型 |
| 缓存 | Redis / Memory | 多级缓存策略 |
| 对象存储 | 阿里云 OSS | 图片上传存储 |
| 搜索 | Tavily | Web 搜索 API |

---

## 📁 项目结构

```
ai-agent/
├── app/
│   ├── agents/
│   │   └── personal_chief.py      # AI 智能体核心（Agent + 工具）
│   ├── api/
│   │   └── v1/
│   │       ├── chat.py            # 对话接口（流式 SSE）
│   │       ├── debug.py           # 调试接口（状态/测试）
│   │       └── oss.py             # 阿里云 OSS 上传接口
│   ├── common/
│   │   └── logger.py              # 日志配置
│   ├── core/
│   │   ├── config.py              # 统一配置管理（Pydantic Settings）
│   │   ├── intent_classifier.py   # 意图识别模块
│   │   ├── redis_manager.py       # Redis 缓存管理器
│   │   └── vector_store.py        # ChromaDB 向量库管理
│   ├── data/
│   │   └── recipes.json           # 示例菜谱数据（15道）
│   ├── models/
│   │   └── schemas.py             # Pydantic 数据模型
│   ├── services/
│   │   ├── intent_service.py      # 意图处理服务
│   │   └── rag_service.py         # RAG 检索服务
│   ├── static/                    # 前端静态资源（Next.js 构建产物）
│   └── main.py                    # FastAPI 应用入口
├── app/db/                        # 数据存储目录
│   ├── personal_chief.db          # SQLite 对话历史
│   └── chroma/                    # ChromaDB 向量库
├── .env                           # 环境变量配置
├── .env.example                   # 环境变量模板
├── pyproject.toml                 # 项目依赖（uv 管理）
├── README.md                      # 项目文档
└── run.md                         # 运行说明
```

---

## 🚀 快速开始

### 环境要求

- Python 3.12+
- uv（Python 包管理器）
- Redis（可选，Windows 版约 5MB）

### 1. 克隆项目

```bash
git clone <repository-url>
cd ai-agent
```

### 2. 安装依赖

```bash
# 安装 uv（如果未安装）
pip install uv

# 创建虚拟环境并安装依赖
uv sync
```

### 3. 配置环境变量

```bash
# 复制模板
cp .env.example .env

# 编辑 .env，填入你的 API Key
```

必需配置项：

```env
# LLM 配置
LLM_API_KEY=your_dashscope_api_key

# Tavily 搜索（可选，用于 Web 搜索兜底）
TAVILY_API_KEY=your_tavily_api_key

# 阿里云 OSS（可选，用于图片上传）
OSS_ACCESS_KEY_ID=your_oss_key
OSS_ACCESS_KEY_SECRET=your_oss_secret
OSS_BUCKET=your_bucket
OSS_ENDPOINT=oss-cn-hangzhou.aliyuncs.com
```

### 4. 启动服务

```bash
# 方式一：直接启动
uv run python -m app.main

# 方式二：使用 LangGraph CLI（开发模式）
uv run langgraph dev
```

服务启动后访问：
- 前端界面：http://127.0.0.1:8001
- API 文档：http://127.0.0.1:8001/docs

### 5. 初始化向量库（首次运行）

```bash
# 通过调试接口初始化
curl -X POST http://127.0.0.1:8001/api/v1/debug/vectordb/init
```

---

## ⚙️ 配置说明

### 核心配置项（`app/core/config.py`）

| 配置项 | 说明 | 默认值 |
|-------|------|--------|
| `LLM_MODEL` | 大模型名称 | `qwen3.7-plus` |
| `LLM_BASE_URL` | 模型 API 地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `EMBEDDING_MODEL` | Embedding 模型 | `text-embedding-v3` |
| `ENABLE_RAG` | 是否启用 RAG | `true` |
| `RAG_TOP_K` | RAG 检索数量 | `5` |
| `REDIS_URL` | Redis 连接地址 | `redis://localhost:6379/0` |
| `CHROMA_DB_PATH` | 向量库存储路径 | `app/db/chroma` |

### 环境变量优先级

1. 系统环境变量（最高优先级）
2. `.env` 文件
3. 默认值（最低优先级）

---

## 📚 API 文档

### 1. 流式对话

```http
POST /api/v1/chat/stream
Content-Type: application/json

{
  "message": "番茄鸡蛋能做什么菜",
  "image_url": "",
  "thread_id": "user_123"
}
```

**响应**：SSE 流式输出

```
data: 你好！根据你的食材...

data: 我推荐你做番茄炒蛋...
```

### 2. 意图识别测试

```http
GET /api/v1/debug/intent?query=番茄炒蛋有什么营养
```

**响应**：

```json
{
  "query": "番茄炒蛋有什么营养",
  "intent": "nutrition_analysis",
  "confidence": 1.0,
  "reason": "LLM 分类：包含营养相关关键词",
  "entities": {
    "ingredients": ["番茄", "鸡蛋"],
    "cuisine": "",
    "dish": ""
  }
}
```

### 3. RAG 检索测试

```http
GET /api/v1/debug/rag?query=番茄&top_k=3
```

**响应**：

```json
{
  "query": "番茄",
  "results": [...],
  "results_count": 3,
  "source": "rag",
  "vector_db_count": 15
}
```

### 4. 系统状态

```http
GET /api/v1/debug/status
```

### 5. 图片上传

```http
GET /api/v1/oss/presign?filename=image.jpg&content_type=image/jpeg
```

**响应**：

```json
{
  "url": "https://bucket.oss-cn-hangzhou.aliyuncs.com/...",
  "fields": {...}
}
```

---

## 🔧 核心模块详解

### 1. 意图识别（`intent_classifier.py`）

**双模式设计**：
- **LLM 模式**：调用大模型进行零样本分类（高准确率）
- **规则模式**：基于关键词匹配（兜底方案）

**置信度阈值控制**：
```python
if confidence < 0.7:
    intent = IntentType.RECIPE_RECOMMENDATION  # 默认推荐菜谱
```

### 2. RAG 服务（`rag_service.py`）

**检索流程**：
1. 检查 Redis 缓存
2. 向量检索（ChromaDB）
3. 检索失败 → Web 搜索兜底
4. 缓存结果

**混合检索策略**：
```python
result = rag_service.search_with_fallback(
    query="番茄",
    use_rag=True,      # 启用本地向量检索
    use_web=True       # 启用 Web 搜索兜底
)
```

### 3. 向量库管理（`vector_store.py`）

**延迟初始化**：
- 首次查询时才加载 ChromaDB
- 避免启动时阻塞

**分批处理**：
- DashScope Embedding 限制 batch_size ≤ 10
- 自动分批处理大量文档

### 4. Redis 管理器（`redis_manager.py`）

**自动降级**：
```python
if redis_available:
    use_redis()
else:
    use_memory_storage()  # 内存存储 + JSON 持久化
```

**缓存策略**：
- 高频问题缓存（TTL: 1小时）
- 检索结果缓存（TTL: 30分钟）
- 会话缓存（TTL: 24小时）
---

## 🐳 部署说明

### 本地开发

```bash
# 安装依赖
uv sync

# 启动服务
uv run python -m app.main

# 或使用热重载模式
uv run langgraph dev
```

### 生产部署

```bash
# 禁用热重载，多 worker 模式
uv run gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8001
```

### Docker 部署（可选）

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY . .

RUN pip install uv && uv sync

EXPOSE 8001

CMD ["uv", "run", "python", "-m", "app.main"]
```
---

## 📈 开发计划
### 已完成功能 ✅
- [x] FastAPI 基础框架
- [x] 多模态输入（文本+图片）
- [x] 意图识别与路由
- [x] RAG 向量检索（ChromaDB）
- [x] Redis 多级缓存
- [x] 对话历史管理
- [x] 流式输出（SSE）
- [x] 统一配置管理（Pydantic Settings）
### 计划中功能 📋
- [ ] Prompt 管理模块（多角色切换）
- [ ] 用户认证（JWT）
- [ ] 数据库 ORM（SQLAlchemy）
- [ ] 安全护栏（食材安全检测）
- [ ] 用户画像（口味偏好学习）
- [ ] 单元测试（pytest）
---
## 🤝 贡献指南
1. Fork 本项目
2. 创建功能分支 (`git checkout -b feature/xxx`)
3. 提交更改 (`git commit -am 'Add xxx'`)
4. 推送分支 (`git push origin feature/xxx`)
5. 创建 Pull Request
---
## 📄 许可证
MIT License
---
## 🙏 致谢
- [LangChain](https://python.langchain.com/) - LLM 应用框架
- [FastAPI](https://fastapi.tiangolo.com/) - Web 框架
- [ChromaDB](https://www.trychroma.com/) - 向量数据库
- [DashScope](https://dashscope.aliyun.com/) - 阿里云大模型平台
---
## 📧 联系方式
如有问题或建议，欢迎提交 Issue 或 PR。
个人邮箱2385289257@qq.com
