import pandas as pd
import config
from tokenizer import JiebaTokenizer
from sklearn.model_selection import train_test_split


def build_dataset(sentences, tokenizer):
    result=[]
    for sentence in sentences:
        indexs=tokenizer.encode(sentence)
        if(len(indexs)>config.SEQ_LEN):
            for i in range(len(indexs)-config.SEQ_LEN):
                input=indexs[i:i+config.SEQ_LEN]
                target=indexs[i+config.SEQ_LEN]
                result.append({"input":input, "target":target})
    return result


def process():
    #1、读取原始数据
    #方法一：先将数据下载到本地的data/raw目录下，然后在从本地读取
    # df=pd.read_json(config.RAW_DIR/"synthesized_.jsonl",orient="records",lines=True).dropna()

    #方法二：直接从huggingface读取
    df = pd.read_json("hf://datasets/Jax-dan/HundredCV-Chat/synthesized_.jsonl", lines=True)
    print("从huggingface下载数据成功")


    #2、获取句子
    sentences=[]
    for dialog in df["dialog"]:
        for sentence in dialog:
            sentences.append(sentence.split("：")[1])#注意这个冒号是中文状态的，英文的会报错


    # 3、划分数据集
    train_sentences,test_sentences=train_test_split(sentences,test_size=0.2,random_state=42)

    print(train_sentences[0:10])

    # 4、生成词表
    JiebaTokenizer.build_vocab(train_sentences,config.MODELS_DIR/"vocab.txt")
    tokenizer=JiebaTokenizer.from_vocab(config.MODELS_DIR/"vocab.txt")
    #5、生成训练集
    train_dataset=build_dataset(train_sentences,tokenizer)
    #6、保存训练集
    pd.DataFrame(train_dataset).to_json(config.PROCESSED_DIR/"train.jsonl",orient="records",lines=True)
    #7、生成测试集
    test_dataset=build_dataset(test_sentences,tokenizer)

    #8、保存测试集
    pd.DataFrame(test_dataset).to_json(config.PROCESSED_DIR/"test.jsonl",orient="records",lines=True)




if __name__ == '__main__':
    process()