from torch.utils.data import Dataset,DataLoader
import pandas as pd
import torch
import config

class MyDataset(Dataset):
    def __init__(self,filename):
        self.data=pd.read_json(filename,orient='record',lines=True).to_dict(orient='records')
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        input_tensor=torch.tensor(self.data[index]["input"],dtype=torch.long)
        target_tensor=torch.tensor(self.data[index]["target"],dtype=torch.long)
        return input_tensor,target_tensor

def get_dataloader(train=True):
    filename = config.PROCESSED_DIR/"train.jsonl" if train else config.PROCESSED_DIR/"test.jsonl"
    return DataLoader(MyDataset(filename),batch_size=config.BATCH_SIZE,shuffle=train,num_workers=config.NUM_WORKERS)
