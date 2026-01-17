import torch


from dataset import get_dataloader
from model import InputMethodModel
from tokenizer import JiebaTokenizer
import config


def evaluate(test_loader, my_model):
    top1_acc_count=0
    top5_acc_count=0
    total_count=0
    for inputs, labels in test_loader:
        inputs = inputs.to(config.DEVICE)
        labels = labels.to(config.DEVICE) #shape:[batch_size]
        outputs = my_model(inputs)
        top5_indexs=torch.topk(outputs,5).indices #shape:[batch_size,5]

        for label,index in zip(labels,top5_indexs):
            if label==index[0]:
                top1_acc_count+=1
            if label in index:
                top5_acc_count+=1
            total_count+=1
    return top1_acc_count/total_count,top5_acc_count/total_count



def run_evaulate():
    #分词器
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR/"vocab.txt")
    #模型
    my_model = InputMethodModel(tokenizer.vocab_size).to(config.DEVICE)
    my_model.load_state_dict(torch.load(config.MODELS_DIR/"model.pt",map_location=config.DEVICE))
    my_model.eval()

    #读取测试集
    test_loader=get_dataloader(train=False)

    top1_acc,top5_acc=evaluate(test_loader,my_model)
    print("top1_acc:",top1_acc)
    print("top5_acc:",top5_acc)


if __name__ == '__main__':
    run_evaulate()