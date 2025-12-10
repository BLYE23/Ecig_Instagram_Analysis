from curses import tparm
import os
from telnetlib import TN3270E
import clip
import pickle

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import KFold
from sklearn.model_selection import KFold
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

    for fold,(train_idx,test_idx) in enumerate(kfold.split(dataset_full)):
    
        print('------------fold no---------{}----------------------'.format(fold))
        df = pd.read_csv('data/'+feature_name+'_train.csv')
        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]
        df_train.to_csv('temp_train.csv', index=False)
        df_test.to_csv('temp_test.csv', index=False)

        train_dataset = VapingDataset(csv_file='temp_train.csv',
                             root_dir='data/',
                             transform=transforms.Compose([
                                 transforms.RandomResizedCrop(224),
                                 transforms.RandomHorizontalFlip(),
                                 transforms.ToTensor(),
                                 normalize,
                                 ]))
        
        val_dataset = VapingDataset(csv_file='temp_test.csv',
                             root_dir='data/',
                             transform=transforms.Compose([transforms.Resize(256),
                                                        transforms.CenterCrop(224),
                                                        transforms.ToTensor(),
                                                        normalize]))
        
        test_dataset = VapingDataset(csv_file='8k_no_duplicates_test.csv', root_dir='data/',
                            transform=transforms.Compose([transforms.Resize(256),
                                                            transforms.CenterCrop(224),
                                                            transforms.ToTensor(),
                                                            normalize]))
        
        classifier = LogisticRegression(random_state=0, C=0.316, max_iter=1000, verbose=1)
        best_acc = 0
        best_precision = 0
        best_recall = 0
        best_f1 = 0
        for epoch in range(num_epochs):
            train_features, train_labels = get_features(train_dataset)
            val_features, val_labels = get_features_test(val_dataset)
            classifier.fit(train_features, train_labels)

            # Evaluate using the logistic regression classifier
            predictions = classifier.predict(val_features)
            tp = np.sum(np.logical_and(predictions == 1, val_labels == 1))
            tn = np.sum(np.logical_and(predictions == 0, val_labels == 0))
            fp = np.sum(np.logical_and(predictions == 1, val_labels == 0))
            fn = np.sum(np.logical_and(predictions == 0, val_labels == 1))
            # Confusion matrix
            acc = (tp + tn)/(tp + tn + fp + fn)
            precision = tp/(tp + fp)
            recall = tp/(tp + fn)
            f1 = 2*tp/(2*tp + fp + fn)
            print(feature_name, fold, epoch)
            print(f"Accuracy = {acc:.3f}")
            print(f"Precision = {precision:.3f}")
            print(f"Recall = {recall:.3f}")
            print(f"F1 = {f1:.3f}")
            if acc > best_acc:
                best_acc = acc
                accs_df[feature_name][fold] = acc
                accs_df.to_csv("KFold_Cross_Validation_balanced_best_accs_clip_b32.csv")
                precisions_df[feature_name][fold] = precision
                precisions_df.to_csv("KFold_Cross_Validation_balanced_precisions_clip_b32.csv")
                recalls_df[feature_name][fold] = recall
                recalls_df.to_csv("KFold_Cross_Validation_balanced_recalls_clip_b32.csv")
                f1s_df[feature_name][fold] = f1
                f1s_df.to_csv("KFold_Cross_Validation_balanced_f1s_clip_b32.csv")
                pkl_filename_acc = "pickle/pickle_"+feature_name+"_"+str(fold)+"_acc.pkl"
                with open(pkl_filename_acc, 'wb') as file:
                    pickle.dump(classifier, file)
            if precision > best_precision:
                best_precision = precision
                best_precisions_df[feature_name][fold] = precision
                best_precisions_df.to_csv("KFold_Cross_Validation_balanced_best_precisions_clip_b32.csv")
                pkl_filename_precision = "pickle/pickle_"+feature_name+"_"+str(fold)+"_precision.pkl"
                with open(pkl_filename_precision, 'wb') as file:
                    pickle.dump(classifier, file)
            if recall > best_recall:
                best_recall = recall
                best_recalls_df[feature_name][fold] = recall
                best_recalls_df.to_csv("KFold_Cross_Validation_balanced_best_recalls_clip_b32.csv")
                pkl_filename_recall = "pickle/pickle_"+feature_name+"_"+str(fold)+".pkl"
                with open(pkl_filename_recall, 'wb') as file:
                    pickle.dump(classifier, file)
            if f1 > best_f1:
                best_f1 = f1
                best_f1s_df[feature_name][fold] = f1
                best_f1s_df.to_csv("KFold_Cross_Validation_balanced_best_f1s_clip_b32.csv")
                pkl_filename_f1 = "pickle/pickle_"+feature_name+"_"+str(fold)+".pkl"
                with open(pkl_filename_f1, 'wb') as file:
                    pickle.dump(classifier, file)

        # Prediction using the logistic regression classifier
        with open(pkl_filename_acc, 'rb') as file:
            classifier = pickle.load(file)
        test_features, _ = get_features_test(test_dataset)
        predictions = classifier.predict(test_features)
        list_predictions.append(predictions)
    
    # Save predicted results
    final_predictions = [] #1 if sum(predictions)>=3 else 0 for predictions in list_predictions]
    for i in range(len(predictions)):
        temp = 0
        for j in range(len(list_predictions)):
            temp += list_predictions[j][i]
        if temp >= 3:
            final_predictions.append(1)
        else:
            final_predictions.append(0)

    result_df = pd.read_csv('8k_no_duplicates_test.csv')
    result_df[feature_name] = final_predictions
    result_df.to_csv('data/'+feature_name+'_results_CLIP_b32_linear.csv', index=False)

# Combine results
df_8972 = pd.read_csv("8972_label_final.csv")
df_balanced = df_8972.drop(columns=feature_names_origin)

for i in range(len(feature_names)):
    name = 'data/'+ feature_names[i] + '_results_CLIP_b32_linear.csv'
    df = pd.read_csv(name)
    df_balanced[feature_names_r[i]] = pd.Series(df.loc[:, df.columns[2]])
df_balanced.to_csv("viping_R/ai_8000.csv", index=False)

df_gt = pd.read_csv("2200_byhand_final.csv")
df_ai_2200 = df_balanced[df_balanced['image_id'].isin(df_gt['image_id'])]
df_ai_2200.to_csv("viping_R/ai_2000.csv", index=False)