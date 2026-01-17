import jieba
import config
from tqdm import tqdm


class JiebaTokenizer:
    unk_token="[UNK]"

    @classmethod
    def tokenize(cls,text):
        return jieba.lcut(text)

    @classmethod
    def from_vocab(cls,vocab_file):
        with open(vocab_file,'r',encoding='utf-8') as f:
            vocab_list=[line.strip() for line in f.readlines()]
            return cls(vocab_list)

    @classmethod
    def build_vocab(cls,sentences,vocab_file):
        vocab_list=set()
        for sentence in tqdm(sentences,desc="Building vocabulary..."):
            tokens=cls.tokenize(sentence)
            for token in tokens:
                if token.strip()!='':
                    vocab_list.add(token)
        vocab_list=[cls.unk_token]+list(vocab_list)

        with open(vocab_file,'w',encoding='utf-8') as f:
            for token in vocab_list:
                f.write(token+'\n')


    def __init__(self,vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size= len(self.vocab_list)
        self.index2word={index:word for index,word in enumerate(self.vocab_list)}
        self.word2index={word:index for index,word in enumerate(self.vocab_list)}
        self.unk_token_index=self.word2index[self.unk_token]


    def encode(self,text):
        tokens = self.tokenize(text)
        indexs=[self.word2index.get(token,self.unk_token_index) for token in tokens]
        return indexs

if __name__ == '__main__':
    pass