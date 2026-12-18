import os
import torch
from zipfile import ZipFile

import pandas as pd
from torch_geometric.data import Dataset, download_url


class NetlistGraphDataset(Dataset):
    def __init__(self, root, filePath,transform=None, pre_transform=None):
        self.filePath = os.path.join(root, filePath)
        super(NetlistGraphDataset, self).__init__(root, transform, pre_transform)

    @property
    def processed_file_names(self):
        fileDF = pd.read_csv(self.filePath)
        return fileDF['fileName'].tolist()

    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        filePathArchive = os.path.join(self.processed_dir, self.processed_file_names[idx])
        data = torch.load(filePathArchive,weights_only=False)
        return data

