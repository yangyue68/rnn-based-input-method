# 使用Python 3.9
FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 复制依赖文件
COPY requirements.txt .

# 安装依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制整个项目
COPY . .

# 创建必要的目录（如果不存在）
RUN mkdir -p models data/raw data/processed logs

# 暴露端口
EXPOSE 8000

# 运行命令
CMD ["uvicorn", "api_main:app", "--host", "0.0.0.0", "--port", "8000"]