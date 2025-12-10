from curses import tparm
import os
from telnetlib import TN3270E
import clip

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression

import torch
from torchvision import transforms
from torchsampler import ImbalancedDatasetSampler

from bidataloader import VapingDataset

if not os.path.exists("pickle"):
    os.mkdir("pickle")

num_epochs = 30
batch_size = 100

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

# Ensure the entire fold processing logic is inside the `__main__` block for multiprocessing to work correctly in Windows
if __name__ == '__main__':
    
    # Loop through fold numbers 1 to 5
    for fold_number in range(1, 6):
        print(f"Processing fold {fold_number}...")

        train_csv_file = f"data/fold_{fold_number}/train_fold_{fold_number}.csv"
        test_csv_file = f"data/fold_{fold_number}/test_fold_{fold_number}.csv"
        data_train = pd.read_csv(train_csv_file)
        data_test = pd.read_csv(test_csv_file)

        for i in range(len(feature_names)):
            df_train = pd.DataFrame(data_train, columns = ['image_id', feature_names_origin[i]])
            df_train['image_id'] = '2200_pictures/' + df_train['image_id'].astype(str)
            df_train.to_csv(f'data/fold_{fold_number}/'+feature_names[i]+'_train.csv', index=False)
            df_test = pd.DataFrame(data_test, columns = ['image_id', feature_names_origin[i]])
            df_test['image_id'] = '2200_pictures/' + df_test['image_id'].astype(str)
            df_test.to_csv(f'data/fold_{fold_number}/'+feature_names[i]+'_test.csv', index=False)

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

        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])

        features_with_one_class = []  
        performance_metrics = []  # Initialize the performance_metrics list at the start of each fold

        for feature_name in feature_names:

            dataset_full = VapingDataset(csv_file=f'data/fold_{fold_number}/'+feature_name+'_train.csv',
                                         root_dir=f'data/fold_{fold_number}',
                                         transform=None)
            list_predictions = []

            df_train = pd.read_csv(f'data/fold_{fold_number}/'+feature_name+'_train.csv')
            df_test = pd.read_csv(f'data/fold_{fold_number}/'+feature_name+'_test.csv')
            df_train.to_csv('temp_train.csv', index=False)
            df_test.to_csv('temp_test.csv', index=False)

            train_dataset = VapingDataset(csv_file='temp_train.csv',
                                          root_dir=f'data/fold_{fold_number}',
                                          transform=transforms.Compose([
                                              transforms.RandomResizedCrop(224),
                                              transforms.RandomHorizontalFlip(),
                                              transforms.ToTensor(),
                                              normalize,
                                          ]))

            val_dataset = VapingDataset(csv_file='temp_test.csv',
                                        root_dir=f'data/fold_{fold_number}',
                                        transform=transforms.Compose([transforms.Resize(256),
                                                                      transforms.CenterCrop(224),
                                                                      transforms.ToTensor(),
                                                                      normalize]))

            train_features, train_labels = get_features(train_dataset)
            val_features, val_labels = get_features_test(val_dataset)

            unique_labels = np.unique(train_labels)
            if len(unique_labels) < 2:
                print(f"Feature '{feature_name}' contains only one class: {unique_labels}")
                features_with_one_class.append(feature_name)
                continue  

            classifier = LogisticRegression(random_state=0, C=0.316, max_iter=1000, verbose=1)
            best_acc = 0
            best_precision = 0
            best_recall = 0
            best_f1 = 0

            # Epoch-wise training
            for epoch in range(num_epochs):
                classifier.fit(train_features, train_labels)

                # Evaluate using the logistic regression classifier
                predictions = classifier.predict(val_features)
                tp = np.sum(np.logical_and(predictions == 1, val_labels == 1))
                tn = np.sum(np.logical_and(predictions == 0, val_labels == 0))
                fp = np.sum(np.logical_and(predictions == 1, val_labels == 0))
                fn = np.sum(np.logical_and(predictions == 0, val_labels == 1))

                # Calculate metrics for the current epoch
                acc = (tp + tn) / (tp + tn + fp + fn)
                precision = tp / (tp + fp) if tp + fp > 0 else 0
                recall = tp / (tp + fn) if tp + fn > 0 else 0
                f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0

                # Update the best metrics
                if f1 > best_f1:
                    best_acc = acc
                    best_precision = precision
                    best_recall = recall
                    best_f1 = f1

            print(f"Feature '{feature_name}' - Best Accuracy: {best_acc}, Best Precision: {best_precision}, Best Recall: {best_recall}, Best F1: {best_f1}")

            # After all epochs, store the best metrics for this feature
            performance_metrics.append({
            'Feature': feature_name,
            'Best Accuracy': round(best_acc, 4),
            'Best Precision': round(best_precision, 4),
            'Best Recall': round(best_recall, 4),
            'Best F1': round(best_f1, 4)
        })


        # Save all performance metrics to a CSV file after processing all features
        performance_df = pd.DataFrame(performance_metrics)
        if not os.path.exists('data/performance'):
            os.makedirs('data/performance')
        performance_df.to_csv(f'data/performance/performance_metrics_fold_{fold_number}.csv', index=False)
        print(f"Performance metrics for fold {fold_number} saved to 'performance_metrics_fold_{fold_number}.csv'.")

        # Print features that contained only one class
        if features_with_one_class:
            print("Features with only one class:", features_with_one_class)
        else:
            print("All features contain more than one class.")
