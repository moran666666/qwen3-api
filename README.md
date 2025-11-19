# Qwen3 OpenAI 兼容 API 服务

## 功能说明

本服务实现了一个基于 FastAPI 的 OpenAI 兼容 API 服务，使用 Qwen3-8B 模型提供聊天完成功能。
该服务完全兼容 OpenAI 的 API 格式，可以直接替换 OpenAI 客户端使用。

## 主要特性

### 1. OpenAI 兼容的 API 接口格式
- 支持 `/v1/chat/completions` 端点
- 支持 `/v1/models` 端点
- 响应格式完全符合 OpenAI API 规范

### 2. Qwen3 模型特性支持
- 支持思考模式 (`enable_thinking`)
- 自动解析思考内容和回答内容
- 支持多轮对话

### 3. 生成参数控制
- `temperature`: 控制生成的随机性 (默认: 0.7)
- `top_p`: 核采样参数 (默认: 1.0)
- `max_tokens`: 最大生成 token 数 (默认: 32768)
- `enable_thinking`: 是否启用思考模式 (默认: True)

### 4. 其他功能
- CORS 跨域支持
- Token 使用量统计
- 健康检查端点
- 自动设备管理 (GPU/CPU)

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | API 根路径，返回服务状态 |
| GET | `/v1/models` | 列出可用的模型列表 |
| POST | `/v1/chat/completions` | 创建聊天完成请求 |
| GET | `/health` | 健康检查端点 |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动服务

```bash
# 方式一：直接运行
python api.py

# 方式二：使用 uvicorn
uvicorn api:app --host 0.0.0.0 --port 8000
```

服务启动后，默认监听在 `http://0.0.0.0:8000`

### 3. 测试服务

访问 `http://localhost:8000` 查看服务状态

## 使用示例

### 使用 curl 调用 API

```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b",
    "messages": [{"role": "user", "content": "你好"}],
    "temperature": 0.7,
    "max_tokens": 1000
  }'
```

### 使用 OpenAI Python 客户端

```python
from openai import OpenAI

# 创建客户端，指向本地服务
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"  # 当前版本不需要真实的 API key
)

# 发送请求
response = client.chat.completions.create(
    model="qwen3-8b",
    messages=[
        {"role": "user", "content": "你好"}
    ],
    temperature=0.7,
    max_tokens=1000
)

# 获取回答
print(response.choices[0].message.content)
```

### 使用 Python requests

```python
import requests

url = "http://localhost:8000/v1/chat/completions"
headers = {"Content-Type": "application/json"}
data = {
    "model": "qwen3-8b",
    "messages": [{"role": "user", "content": "你好"}],
    "temperature": 0.7,
    "max_tokens": 1000
}

response = requests.post(url, json=data, headers=headers)
result = response.json()
print(result["choices"][0]["message"]["content"])
```

## 请求参数说明

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `model` | string | 否 | "qwen3-8b" | 模型名称 |
| `messages` | array | 是 | - | 消息列表，每个消息包含 `role` 和 `content` |
| `temperature` | float | 否 | 0.7 | 生成温度，范围 0-2，值越大越随机 |
| `top_p` | float | 否 | 1.0 | 核采样参数，范围 0-1 |
| `max_tokens` | integer | 否 | 32768 | 最大生成 token 数 |
| `stream` | boolean | 否 | false | 是否流式返回（当前版本暂不支持） |
| `enable_thinking` | boolean | 否 | true | 是否启用思考模式 |

### messages 格式

```json
[
  {"role": "user", "content": "用户消息"},
  {"role": "assistant", "content": "助手回复"},
  {"role": "user", "content": "继续对话"}
]
```

## 响应格式

```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "qwen3-8b",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "回答内容"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 20,
    "total_tokens": 30
  }
}
```

### 响应字段说明

- `id`: 本次请求的唯一标识符
- `object`: 对象类型，固定为 "chat.completion"
- `created`: 请求创建时间戳
- `model`: 使用的模型名称
- `choices`: 生成的选择列表
  - `index`: 选择索引
  - `message`: 消息对象
    - `role`: 角色，固定为 "assistant"
    - `content`: 生成的回答内容
  - `finish_reason`: 完成原因，通常为 "stop"
- `usage`: Token 使用统计
  - `prompt_tokens`: 输入 token 数
  - `completion_tokens`: 生成 token 数
  - `total_tokens`: 总 token 数

## 依赖要求

- `fastapi >= 0.104.0`
- `uvicorn[standard] >= 0.24.0`
- `pydantic >= 2.0.0`
- `torch >= 2.0.0`
- `modelscope >= 1.9.0`
- `transformers >= 4.35.0`

## 注意事项

1. **模型加载时间**: 首次运行时会加载模型，可能需要较长时间，请耐心等待
2. **模型路径**: 模型文件路径为 `/root/.cache/modelscope/hub/models/Qwen/Qwen3-8B`，确保该路径下存在模型文件
3. **思考模式**: 如果启用思考模式 (`enable_thinking=True`)，系统会自动解析并过滤思考内容，只返回最终回答
4. **服务端口**: 服务默认监听 `0.0.0.0:8000`，可通过修改代码或 uvicorn 参数调整
5. **设备选择**: 系统会自动选择可用设备（优先使用 GPU，无 GPU 时使用 CPU）
6. **内存要求**: 运行 Qwen3-8B 模型需要足够的系统内存和显存（如果使用 GPU）

## 故障排查

### 模型加载失败
- 检查模型路径是否正确
- 确认模型文件是否完整下载
- 检查磁盘空间是否充足

### 服务无法启动
- 检查端口 8000 是否被占用
- 确认所有依赖包已正确安装
- 查看错误日志获取详细信息

### API 请求失败
- 确认服务已正常启动
- 检查请求格式是否正确
- 查看服务端日志了解错误原因

## 许可证

请参考项目根目录的许可证文件。

