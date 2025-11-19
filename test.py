# from transformers import AutoModelForCausalLM, AutoTokenizer
from modelscope import AutoModelForCausalLM, AutoTokenizer
import torch

# model_name = "Qwen/Qwen3-8B"
model_name = "/root/.cache/modelscope/hub/models/Qwen/Qwen3-8B" 
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
# print(f"使用设备: {device}")

# 加载分词器和模型
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"    # "auto" - 如果有 CUDA GPU，会优先使用 GPU；没有则使用 CPU
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 准备模型输入
prompt = "给我一个简短的指令，用中文回答"
messages = [
    {"role": "user", "content": prompt},
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True, # 在思考和非思考模式之间切换。默认是True。
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# 进行文本补全
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=32768
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

# 解析思考内容
try:
    # rindex 查找 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

print("思考内容:", thinking_content)
print("回答内容:", content)