from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import torch
import uuid
from transformers import AutoModelForCausalLM, AutoTokenizer
# from modelscope import AutoModelForCausalLM, AutoTokenizer    # 如果从hanging face下载模型困难时，则使用这个
import time

# 加载模型和分词器
# model_name = "Qwen/Qwen3-8B"
model_name = "/root/.cache/modelscope/hub/models/Qwen/Qwen3-8B"
print("正在加载模型与分词器...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype="auto",
    device_map="auto"    # "auto" - 如果有 CUDA GPU，会优先使用 GPU；没有则使用 CPU
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("模型与分词器加载完成!")

app = FastAPI(title="Qwen3 OpenAI Compatible API")

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OpenAI 兼容的请求模型
class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "qwen3-8b"
    messages: List[Message]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    max_tokens: Optional[int] = 32768
    stream: Optional[bool] = False
    enable_thinking: Optional[bool] = True

# OpenAI 兼容的响应模型
class ChatCompletionMessage(BaseModel):
    role: str
    content: str

class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatCompletionMessage
    finish_reason: str

class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Usage

class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "qwen"

class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelCard]

@app.get("/")
async def root():
    return {"message": "Qwen3 OpenAI Compatible API", "status": "running"}

@app.get("/v1/models", response_model=ModelList)
async def list_models():
    """列出可用的模型"""
    return ModelList(
        data=[
            ModelCard(
                id="qwen3-8b",
                created=int(time.time())
            )
        ]
    )

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(request: ChatCompletionRequest):
    """创建聊天完成"""
    try:
        # 准备消息
        messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        
        # 应用聊天模板
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=request.enable_thinking,
        )
        
        # 编码输入
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        input_ids = model_inputs.input_ids[0]
        
        # 生成参数
        generation_config = {
            "max_new_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "do_sample": request.temperature > 0,
        }
        
        # 生成响应
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                **generation_config
            )
        
        # 提取新生成的 token
        output_ids = generated_ids[0][len(input_ids):].tolist()
        
        # 解析思考内容和回答内容
        thinking_content = ""
        content = ""
        
        if request.enable_thinking:
            try:
                # 查找 </think> token (151668)
                index = len(output_ids) - output_ids[::-1].index(151668)
                thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
                content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
            except ValueError:
                # 如果没有找到思考标记，全部作为内容
                content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
        else:
            content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
        
        # 计算 token 数量
        prompt_tokens = len(input_ids)
        completion_tokens = len(output_ids)
        
        # 构建响应
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        
        response = ChatCompletionResponse(
            id=completion_id,
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content=content
                    ),
                    finish_reason="stop"
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens
            )
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成错误: {str(e)}")

@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

