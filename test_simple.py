import requests
import json

url = "https://u808973-81ec-2e2b11b2.bjb1.seetacloud.com:8443/predict"
data = {"text_prefix": "北京大学", "top_k": 5}

try:
    response = requests.post(url, json=data, verify=False)
    print("状态码:", response.status_code)
    print("响应内容:")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
except Exception as e:
    print("错误:", str(e))