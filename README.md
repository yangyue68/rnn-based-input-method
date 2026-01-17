# 智能输入法项目 (RNN-Based Chinese Input Method)

基于双向循环神经网络（Bidirectional RNN）的中文智能输入法预测系统，能够根据用户输入的历史文本预测下一个最可能的词语。

## 📋 项目简介

本项目实现了一个完整的端到端智能输入法系统，包括：
- 从 HuggingFace 数据集自动下载和处理对话数据
- 基于 Jieba 的中文分词和词表构建
- 双向 RNN 深度学习模型（支持 GPU 加速）
- 完整的训练、评估和预测流程
- FastAPI RESTful API 云服务
- Docker 容器化部署
- TensorBoard 训练可视化

## 🚀 核心特性

- ✅ **双向 RNN 架构**：使用双向 RNN 捕获上下文信息
- ✅ **Top-K 预测**：支持返回多个候选词（Top-1 和 Top-5 准确率评估）
- ✅ **自动词表构建**：从训练数据自动生成词表
- ✅ **滑动窗口训练**：使用固定长度序列（SEQ_LEN=5）进行训练
- ✅ **TensorBoard 可视化**：训练过程实时监控
- ✅ **RESTful API**：易于集成的 Web 服务
- ✅ **Docker 部署**：一键容器化部署

## 🛠️ 技术栈

| 类别 | 技术 | 版本 |
|------|------|------|
| 深度学习框架 | PyTorch | 2.1.0 |
| 分词工具 | Jieba | 0.42.1 |
| Web 框架 | FastAPI | 0.104.1 |
| ASGI 服务器 | Uvicorn | 0.24.0 |
| 数据处理 | Pandas | 2.1.3 |
| 机器学习 | scikit-learn | 1.3.2 |
| 数据验证 | Pydantic | 2.5.0 |
| 容器化 | Docker | - |

## 📁 项目结构

```
.
├── api_main.py              # FastAPI 服务入口
├── Dockerfile               # Docker 镜像配置
├── requirements.txt         # Python 依赖
├── test_simple.py          # 简单测试脚本
├── README.md               # 项目文档
├── data/                   # 数据目录
│   ├── raw/               # 原始数据
│   │   └── synthesized_.jsonl
│   └── processed/         # 处理后的数据
│       ├── train.jsonl    # 训练集
│       └── test.jsonl     # 测试集
├── models/                # 模型文件
│   ├── model.pt          # 训练好的模型权重
│   └── vocab.txt         # 词表文件
├── logs/                 # TensorBoard 日志
└── src/                  # 源代码
    ├── config.py        # 配置文件（超参数）
    ├── tokenizer.py     # Jieba 分词器封装
    ├── dataset.py       # PyTorch 数据集加载
    ├── model.py         # 双向 RNN 模型定义
    ├── process.py       # 数据预处理（下载+处理）
    ├── train.py         # 模型训练脚本
    ├── evaluate.py      # 模型评估（Top-1/Top-5）
    └── predict.py       # 交互式预测
```

## 🎯 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone github.com/yangyue68/rnn-based-input-method.git
cd rnn-based-input-method

# 创建虚拟环境（推荐使用 Anaconda）
conda create -n input_method python=3.9
conda activate input_method

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备与处理

项目会自动从 HuggingFace 下载数据集（`Jax-dan/HundredCV-Chat`）：

```bash
python src/process.py
```

这个脚本会：
1. 从 HuggingFace 下载对话数据集
2. 提取对话内容并清洗
3. 划分训练集和测试集（8:2）
4. 使用 Jieba 构建词表（保存到 `models/vocab.txt`）
5. 生成训练和测试数据（保存到 `data/processed/`）

注意：如果是在autoDL等云服务器平台上运行项目，则可能会因为该平台没有挂梯子而不能从huggingface上下载数据，这时可以把process.py脚本里的下载方式转换为方式一，即使用已经下载好的数据集，存在与data/raw目录下。

**数据格式**：
```json
{"input": [123, 456, 789, 101, 112], "target": 131}
```
- `input`: 长度为 SEQ_LEN 的词索引序列
- `target`: 下一个词的索引

### 3. 模型训练

```bash
python src/train.py
```

**训练配置**（在 `src/config.py` 中）：

- `BATCH_SIZE`: 32
- `SEQ_LEN`: 5（输入序列长度）
- `EMBEDDING_DIM`: 128（词嵌入维度）
- `HIDDEN_DIM`: 256（RNN 隐藏层维度）
- `RNN_LAYERS`: 2（RNN 层数）
- `LEARNING_RATE`: 0.01
- `EPOCHS`: 10

训练过程会：
- 自动选择 GPU（如果可用）或 CPU
- 保存最佳模型到 `models/model.pt`
- 生成 TensorBoard 日志到 `logs/`

### 4. 查看训练日志

```bash
tensorboard --logdir=logs
```

然后在浏览器访问 `http://localhost:6006` 查看训练曲线。

### 5. 模型评估

```bash
python src/evaluate.py
```

输出示例：
```
top1_acc: 0.4523
top5_acc: 0.7891
```

- **Top-1 准确率**：预测的第一个候选词是正确答案的比例
- **Top-5 准确率**：正确答案在前 5 个候选词中的比例

### 6. 交互式预测

```bash
python src/predict.py
```

使用示例：
```
请输入信息（输入q、quit或exit退出）
> 今天天气
['很好', '不错', '真好', '怎么样', '非常']
> 很好
['，', '的', '。', '！', '啊']
```

## 🌐 API 服务

### 启动服务

```bash
# 方式 1: 直接运行
python api_main.py

# 方式 2: 使用 uvicorn（推荐）
uvicorn api_main:app --host 0.0.0.0 --port 8000 --reload
```

服务启动后访问：
- **API 交互文档**: http://localhost:8000/docs
- **服务信息**: http://localhost:8000/
- **健康检查**: http://localhost:8000/health

### API 端点

#### 1. 获取服务信息
```http
GET /
```

**响应示例**：
```json
{
  "service": "智能输入法云服务",
  "status": "运行中",
  "model_info": {
    "type": "RNN",
    "vocab_size": 5000,
    "device": "cuda",
    "seq_len": 5
  },
  "endpoints": {
    "predict": "POST /predict",
    "health": "GET /health",
    "docs": "GET /docs"
  }
}
```

#### 2. 预测下一个词（核心接口）
```http
POST /predict
Content-Type: application/json
```

**请求体**：

```json
{
  "text_prefix": "今天天气",
  "top_k": 5
}
```

**响应示例**：

```json
{
  "candidates": ["很好", "不错", "晴朗", "真好", "怎么样"],
  "model_info": {
    "vocab_size": 5000,
    "input_length": 5,
    "device": "cuda",
    "seq_len_used": 5
  }
}
```

#### 3. 健康检查
```http
GET /health
```

**响应示例**：

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

#### 4. 获取词表大小
```http
GET /vocab/size
```

**响应示例**：
```json
{
  "vocab_size": 5000
}
```

### 使用 curl 测试

```bash
# 测试预测接口
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text_prefix": "今天天气", "top_k": 5}'

# 健康检查
curl http://localhost:8000/health

# 获取词表大小
curl http://localhost:8000/vocab/size
```

### 使用 Python requests 测试

```python
import requests

# 预测接口
response = requests.post(
    "http://localhost:8000/predict",
    json={"text_prefix": "今天天气", "top_k": 5}
)
print(response.json())
```

## 🐳 Docker 部署

### 构建镜像

```bash
docker build -t input-method-api .
```

### 运行容器

```bash
docker run -d \
  -p 8000:8000 \
  --name input-method \
  input-method-api
```

### 查看日志

```bash
docker logs -f input-method
```

### 停止和删除容器

```bash
docker stop input-method
docker rm input-method
```

## ⚙️ 配置说明

主要配置在 `src/config.py` 中：

| 参数 | 说明 | 默认值 | 备注 |
|------|------|--------|------|
| `BATCH_SIZE` | 批次大小 | 32 | 可根据显存调整 |
| `NUM_WORKERS` | 数据加载线程数 | 4 | - |
| `SEQ_LEN` | 输入序列长度 | 5 | 用于预测的历史词数 |
| `EMBEDDING_DIM` | 词嵌入维度 | 128 | - |
| `HIDDEN_DIM` | RNN 隐藏层维度 | 256 | 双向 RNN 实际输出 512 |
| `RNN_LAYERS` | RNN 层数 | 2 | - |
| `LEARNING_RATE` | 学习率 | 0.01 | - |
| `EPOCHS` | 训练轮数 | 10 | - |
| `DEVICE` | 计算设备 | cuda/cpu | 自动检测 |

## 🏗️ 模型架构

```
InputMethodModel (双向 RNN)
├── Embedding Layer
│   └── vocab_size → 128
├── Bidirectional RNN Layer
│   ├── Input: 128
│   ├── Hidden: 256
│   ├── Layers: 2
│   └── Output: 512 (256 * 2 directions)
└── Linear Layer
    └── 512 → vocab_size
```

**关键特性**：
- 使用双向 RNN（`bidirectional=True`）捕获前后文信息
- 只使用最后一个时间步的输出进行预测
- 输出层使用 Softmax 生成词表上的概率分布

## 📊 数据处理流程

1. **数据下载**：从 HuggingFace 下载 `Jax-dan/HundredCV-Chat` 数据集
2. **文本提取**：从对话中提取句子（格式：`角色：内容`）
3. **数据划分**：80% 训练集，20% 测试集
4. **词表构建**：使用 Jieba 分词，构建词表（包含 `[UNK]` 标记）
5. **序列生成**：使用滑动窗口生成训练样本
   - 输入：连续 5 个词的索引
   - 目标：第 6 个词的索引
6. **数据保存**：保存为 JSONL 格式

**示例**：
```
原始句子: "今天天气很好啊"
分词结果: ["今天", "天气", "很", "好", "啊"]
生成样本: 
  - input: [今天], target: 天气  (不足 SEQ_LEN，跳过)
  - input: [今天, 天气, 很, 好, 啊], target: <下一个词>
```

## 🔧 开发指南

### 调整模型参数

修改 `src/config.py` 中的超参数，然后重新训练：

```python
# 增加模型容量
HIDDEN_DIM = 512
RNN_LAYERS = 3

# 调整训练参数
LEARNING_RATE = 0.001
EPOCHS = 20
```

### 使用自定义数据集

修改 `src/process.py` 中的数据加载部分：

```python
# 从本地文件读取
df = pd.read_json("your_data.jsonl", lines=True)

# 或从其他 HuggingFace 数据集
df = pd.read_json("hf://datasets/your-dataset/data.jsonl", lines=True)
```

### 扩展分词器

修改 `src/tokenizer.py` 中的 `JiebaTokenizer` 类：

```python
@classmethod
def tokenize(cls, text):
    # 添加自定义词典
    jieba.load_userdict("custom_dict.txt")
    return jieba.lcut(text)
```

### 更换模型架构

修改 `src/model.py`，例如使用 LSTM：

```python
self.rnn = nn.LSTM(
    config.EMBEDDING_DIM,
    config.HIDDEN_DIM,
    num_layers=config.RNN_LAYERS,
    batch_first=True,
    bidirectional=True
)
```

## 🐛 常见问题

### 1. CUDA out of memory

**解决方案**：
- 减小 `BATCH_SIZE`（如改为 16 或 8）
- 减小 `HIDDEN_DIM` 或 `EMBEDDING_DIM`
- 减少 `RNN_LAYERS`

```python
# src/config.py
BATCH_SIZE = 16
HIDDEN_DIM = 128
```

### 2. 词表太大导致训练慢

**解决方案**：
- 在 `src/tokenizer.py` 中限制词表大小
- 过滤低频词

```python
# 只保留出现次数 >= 5 的词
from collections import Counter
word_counts = Counter(all_tokens)
vocab_list = [word for word, count in word_counts.items() if count >= 5]
```

### 3. API 服务启动失败

**检查清单**：
- ✅ 确认 `models/model.pt` 存在
- ✅ 确认 `models/vocab.txt` 存在
- ✅ 确认端口 8000 未被占用
- ✅ 检查 Python 路径配置

```bash
# 检查文件
ls -la models/

# 检查端口
netstat -ano | findstr :8000  # Windows
lsof -i :8000                 # Linux/Mac
```

### 4. 数据下载失败

**解决方案**：
- 检查网络连接
- 使用代理或镜像
- 手动下载数据到 `data/raw/` 目录

```python
# 使用本地数据
df = pd.read_json(config.RAW_DIR/"synthesized_.jsonl", orient="records", lines=True)
```

### 5. 预测结果不理想

**优化建议**：
- 增加训练数据量
- 增加训练轮数（EPOCHS）
- 调整学习率
- 尝试不同的模型架构（LSTM、GRU）
- 增加模型容量（HIDDEN_DIM、RNN_LAYERS）

## 🚀 性能优化建议

### 数据层面
1. **数据增强**：增加训练数据量和多样性
2. **数据清洗**：去除噪声和低质量样本
3. **词表优化**：使用 BPE 或 WordPiece 分词

### 模型层面
1. **模型架构**：尝试 LSTM、GRU 或 Transformer
2. **注意力机制**：添加 Attention 层
3. **预训练模型**：使用预训练的中文词向量

### 训练层面
1. **学习率调度**：使用学习率衰减
2. **正则化**：添加 Dropout 防止过拟合
3. **梯度裁剪**：防止梯度爆炸

### 推理层面
1. **模型量化**：使用 INT8 量化加速
2. **批量预测**：支持批量输入提高吞吐量
3. **模型导出**：使用 ONNX 或 TorchScript
4. **缓存机制**：缓存常见输入的预测结果

## 📈 未来改进方向

- [ ] 支持更多的模型架构（Transformer、BERT）
- [ ] 添加拼音输入支持
- [ ] 实现个性化推荐（用户历史学习）
- [ ] 支持多语言输入法
- [ ] 添加前端界面
- [ ] 实现分布式训练
- [ ] 添加 A/B 测试框架
- [ ] 性能监控和日志分析



## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

[1433987634@qq.com]

---

**注意**：本项目仅供学习和研究使用。
