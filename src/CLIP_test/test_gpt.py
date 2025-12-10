from curses import tparm
import os
from telnetlib import TN3270E
import clip
import pickle

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.linear_model import LogisticRegression

import torch
from torchvision import transforms
from torchsampler import ImbalancedDatasetSampler

from bidataloader import VapingDataset

if not os.path.exists("pickle"):
    os.mkdir("pickle")

num_epochs = 30
batch_size=100
k_folds=5
feature_names = ['Edu', 'Media', 'Advertisement', 'Car', 'Language',
                 'Organs', 'Person_vaping', 'People', 'Man', 'Woman',
                 'Young', 'Old', 'Product', 'Sign', 'Text',
                 'Cartoon', 'statistics']

feature_names_origin = ['Educational/warning', 'Media information&news', 'Advertisement', 'Car', 
                        'Language(eng:1, or 0)', 'Organs', 'Person_vaping', 'People',
                        'Man', 'Woman', 'Young', 'Old', 'Product',	
                        'Sign', 'Text', 'Cartoon', 'statistics']

feature_names_r = ['Educational.warning', 'Media.information.news', 'Advertisement', 'Car',
                    'Language.eng.1..or.0.', 'Organs', 'Person_vaping', 'People',	
                    'Man', 'Woman', 'Young', 'Old', 	
                    'Product', 'Sign', 'Text', 'Cartoon', 'statistics']

csv_file = "2200_byhand_final.csv"
data = pd.read_csv(csv_file)

for i in range(len(feature_names)):
    df = pd.DataFrame(data, columns = ['image_id', feature_names[i]])
    df['image_id'] = '2000_pictures/' + df['image_id'].astype(str)
    df.to_csv('data/'+feature_names[i]+'_train.csv', index=False)

def get_features(dataset):
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=ImbalancedDatasetSampler(dataset), num_workers=8)):

            features = model.encode_image(images.to(device))
            all_features.append(features)
            all_labels.append(labels)

    return torch.cat(all_features).cpu().numpy(), torch.cat(all_labels).cpu().numpy()

def get_features_test(dataset):
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=8)):

            features = model.encode_image(images.to(device))
            all_features.append(features)
            all_labels.append(labels)

    return torch.cat(all_features).cpu().numpy(), torch.cat(all_labels).cpu().numpy()

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

model, preprocess = clip.load('ViT-B/32', device)

accs_df = pd.DataFrame(index = range(k_folds), columns = feature_names)
precisions_df = pd.DataFrame(index = range(k_folds), columns = feature_names)
recalls_df = pd.DataFrame(index = range(k_folds), columns = feature_names)
f1s_df = pd.DataFrame(index = range(k_folds), columns = feature_names)
best_accs_df = pd.DataFrame(index = range(k_folds), columns = feature_names)
best_precisions_df = pd.DataFrame(index = range(k_folds), columns = feature_names)
best_recalls_df = pd.DataFrame(index = range(k_folds), columns = feature_names)
best_f1s_df = pd.DataFrame(index = range(k_folds), columns = feature_names)

normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

for feature_name in feature_names:

    dataset_full = VapingDataset(csv_file='data/'+feature_name+'_train.csv',
                         root_dir='data/',
                         transform=None)
    
    kfold = KFold(n_splits=k_folds,shuffle=True)
    list_predictions = []

    # Directly read train and test files for each fold
    for fold in range(1, 6):  # Use fold 1 to 5
        print(f'------------ Using fold {fold} ----------------')
        train_file = f'data/train_fold_{fold}.csv'
        test_file = f'data/test_fold_{fold}.csv'
        df_train = pd.read_csv(train_file)
        df_test = pd.read_csv(test_file)
        train_dataset = VapingDataset(csv_file=train_file, root_dir='data/', transform=transforms.Compose([
            transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize]))
        val_dataset = VapingDataset(csv_file=test_file, root_dir='data/', transform=transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize]))
        # Initialize metrics dictionary to store final evaluation result for each fold
        metrics = {'Accuracy': 0, 'Precision': 0, 'Recall': 0, 'F1-Score': 0}
