from torch import nn, optim
import time
import config
from model import InputMethodModel
from tokenizer import JiebaTokenizer
import torch
from torch.utils.tensorboard import SummaryWriter
import dataset

def train_one_epoch(mymodel, optimizer, loss_fn,train_dataset):
    total_loss=0
    for input, target in train_dataset:
        input,target=input.to(config.DEVICE),target.to(config.DEVICE)
        # input.shape:[batch_size,seq_len]
        #target.shape:[batch_size]
        optimizer.zero_grad()
        output=mymodel(input)
        loss=loss_fn(output,target)
        loss.backward()
        optimizer.step()
        total_loss+=loss.item()

    return total_loss/len(train_dataset)


def train():
    #1、分词器
    tokenizer=JiebaTokenizer.from_vocab(config.MODELS_DIR/"vocab.txt")

    #2、模型
    mymodel=InputMethodModel(tokenizer.vocab_size).to(config.DEVICE)
    mymodel.train()

    #3、损失函数
    loss_fn=nn.CrossEntropyLoss()

    #4、优化器
    optimizer=optim.Adam(mymodel.parameters(),lr=config.LEARNING_RATE)

    #5、数据
    train_dataset=dataset.get_dataloader()

    best_loss=float("inf")
    writer=SummaryWriter(config.LOG_DIR/time.strftime("%Y_%m_%d_%H_%M_%S"))
    for epoch in range(1,1+config.EPOCHS):
        print(f"==================EPOCH {epoch}==================")
        loss=train_one_epoch(mymodel,optimizer,loss_fn,train_dataset)
        writer.add_scalar("loss",loss,epoch)
        if loss<best_loss:
            best_loss=loss
            torch.save(mymodel.state_dict(),config.MODELS_DIR/"model.pt")
if __name__ == '__main__':
    train()
