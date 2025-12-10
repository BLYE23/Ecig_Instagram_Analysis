from __future__ import division
import os
import PIL
from PIL import Image, ImageFile
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from skimage import io, transform
import pandas as pd

ImageFile.LOAD_TRUNCATED_IMAGES = True


class VapingDataset(Dataset):
    """Vaping dataset."""

    def __init__(self, csv_file, root_dir, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.data = pd.read_csv(csv_file).fillna(1)
        self.root_dir = root_dir
        self.transform = transform
        self.category = {0:0,1:1}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.root_dir,
                                self.data.iloc[idx, 0]) + '.jpg'
        
       #print(img_name)
        image = Image.open(img_name).convert('RGB')

        label = self.category[self.data.iloc[idx, 1]]
        #print(label)
        # label = np.array(label).reshape(-1)
        # label = np.eye(2)[label]

        if self.transform:
            image = self.transform(image)

       # print(image.size(), label, self.data.iloc[idx, 1])
        return image, label
        
    def get_labels(self):
        df = self.data
        return df[df.columns[1]].to_list()


