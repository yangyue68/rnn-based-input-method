from torch import nn
import config

class InputMethodModel(nn.Module):
    def __init__(self,vocab_size):
        super(InputMethodModel,self).__init__()
        self.embedding=nn.Embedding(vocab_size,config.EMBEDDING_DIM)
        self.rnn=nn.RNN(config.EMBEDDING_DIM,config.HIDDEN_DIM,num_layers=config.RNN_LAYERS,batch_first=True,bidirectional=True)
        self.linear=nn.Linear(config.HIDDEN_DIM*2,vocab_size)

    def forward(self,x):
        #x.shape:[batch_size,seq_len]
        embed=self.embedding(x)
        #embed.shape:[batch_size,seq_len,embedding_dim]
        output,_=self.rnn(embed)
        #output.shape:[batch_size,seq_len,hidden_dim*num_direction]
        result=self.linear(output[:,-1,:])#只用最后一个时间步的输出作为linear层的输入
        return result