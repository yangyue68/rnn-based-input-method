from model import InputMethodModel
from tokenizer import JiebaTokenizer
import config
import torch


def predcit(tokenizer, mymodel, history_input):
    indexs=tokenizer.encode(history_input)
    indexs = torch.tensor([indexs])
    indexs = indexs.to(config.DEVICE)
    output = mymodel(indexs)
    top5_indexs=torch.topk(output, 5).indices
    tokens=[tokenizer.index2word[index.item()] for index in top5_indexs[0]]
    return tokens


def run_predict():
    #分词器
    tokenizer=JiebaTokenizer.from_vocab(config.MODELS_DIR/"vocab.txt")
    #模型
    mymodel=InputMethodModel(tokenizer.vocab_size).to(config.DEVICE)
    mymodel.load_state_dict(torch.load(config.MODELS_DIR/"model.pt",map_location=config.DEVICE))
    mymodel.eval()

    history_input=""
    while True:
        print("请输入信息（输入q、quit或exit退出）")
        user_input=input(">")

        if user_input.strip()=="":
            continue
        if user_input.strip() in ["exit","quit","q"]:
            print("感谢使用，欢迎下次再来")
            break

        history_input=history_input+user_input
        top5_tokens=predcit(tokenizer,mymodel,history_input)
        print(top5_tokens)


if __name__ == '__main__':
    run_predict()