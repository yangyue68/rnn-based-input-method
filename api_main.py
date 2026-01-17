# api_main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import torch
import sys
import os

# 添加src目录到路径，确保能导入你的模块
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "src")
sys.path.insert(0, src_dir)

# 现在可以从src导入你的模块
try:
    from model import InputMethodModel
    from tokenizer import JiebaTokenizer
    import config
except ImportError as e:
    print(f"导入失败: {e}")
    print(f"当前Python路径: {sys.path}")
    raise

# 修改config中的路径（因为现在运行目录不同了）
# 在load_model函数中直接指定路径
MODELS_DIR = os.path.join(current_dir, "models")
CONFIG_SEQ_LEN = 5  # 从config.py中获取或硬编码

app = FastAPI(
    title="智能输入法云服务API",
    description="基于RNN的中文智能输入法预测服务",
    version="1.0.0"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 定义请求响应模型
class PredictRequest(BaseModel):
    text_prefix: str
    top_k: int = 5


class PredictResponse(BaseModel):
    candidates: List[str]
    model_info: dict


# 全局变量
tokenizer = None
model = None


def load_model():
    """加载模型和分词器"""
    global tokenizer, model

    print(f"当前目录: {current_dir}")
    print(f"模型目录: {MODELS_DIR}")

    # 检查文件是否存在
    vocab_file = os.path.join(MODELS_DIR, "vocab.txt")
    model_file = os.path.join(MODELS_DIR, "model.pt")

    if not os.path.exists(vocab_file):
        raise FileNotFoundError(f"词表文件不存在: {vocab_file}")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"模型文件不存在: {model_file}")

    print("正在加载分词器...")
    tokenizer = JiebaTokenizer.from_vocab(vocab_file)

    print("正在加载模型...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = InputMethodModel(tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()
    print(f"模型加载完成，词表大小: {tokenizer.vocab_size}，设备: {device}")

    return device


# 存储设备信息
DEVICE = None


@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    global DEVICE
    DEVICE = load_model()


@app.get("/")
async def root():
    """根路径，返回服务信息"""
    return {
        "service": "智能输入法云服务",
        "status": "运行中",
        "model_info": {
            "type": "RNN",
            "vocab_size": tokenizer.vocab_size if tokenizer else "未加载",
            "device": DEVICE if DEVICE else "未加载",
            "seq_len": CONFIG_SEQ_LEN
        },
        "endpoints": {
            "predict": "POST /predict",
            "health": "GET /health",
            "docs": "GET /docs"
        }
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    预测下一个词/字
    """
    if not model or not tokenizer:
        raise HTTPException(status_code=503, detail="模型未加载完成")

    if not request.text_prefix.strip():
        raise HTTPException(status_code=400, detail="输入文本不能为空")

    try:
        # 使用分词器编码
        indexs = tokenizer.encode(request.text_prefix)

        # 处理序列长度
        if len(indexs) < CONFIG_SEQ_LEN:
            # 填充到最小长度
            indexs = [tokenizer.word2index.get("[UNK]", 0)] * (CONFIG_SEQ_LEN - len(indexs)) + indexs
        elif len(indexs) > CONFIG_SEQ_LEN:
            # 截断到最大长度
            indexs = indexs[-CONFIG_SEQ_LEN:]

        # 转换为tensor
        input_tensor = torch.tensor([indexs], dtype=torch.long).to(DEVICE)

        # 模型预测
        with torch.no_grad():
            output = model(input_tensor)
            top_k = min(request.top_k, tokenizer.vocab_size)
            top_k_indices = torch.topk(output, top_k).indices

        # 转换为候选词
        candidates = [tokenizer.index2word[idx.item()] for idx in top_k_indices[0]]

        return PredictResponse(
            candidates=candidates,
            model_info={
                "vocab_size": tokenizer.vocab_size,
                "input_length": len(indexs),
                "device": DEVICE,
                "seq_len_used": CONFIG_SEQ_LEN
            }
        )

    except Exception as e:
        import traceback
        error_detail = f"预测失败: {str(e)}\n{traceback.format_exc()}"
        raise HTTPException(status_code=500, detail=error_detail)


@app.get("/health")
async def health_check():
    """健康检查端点"""
    if model and tokenizer:
        return {"status": "healthy", "model_loaded": True}
    return {"status": "unhealthy", "model_loaded": False}


@app.get("/vocab/size")
async def get_vocab_size():
    """获取词表大小"""
    if tokenizer:
        return {"vocab_size": tokenizer.vocab_size}
    raise HTTPException(status_code=503, detail="分词器未加载")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)