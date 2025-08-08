import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from torch.utils.tensorboard import SummaryWriter

import argparse
import os
import math
import random
import time
import numpy as np
import glob
import shutil
import pandas as pd
from PIL import Image
from dataset.mydataset import WSIDataset
from models.mymodel import WSIClassifier
import utils
from sklearn.metrics import roc_auc_score
import logging
from datetime import datetime

parser = argparse.ArgumentParser(description='ILA Recurrence')
parser.add_argument('--arch', default='WSIClassifier', type=str,
                    help='architecture')
parser.add_argument('--mil', default='att', type=str,
                    help='type of mil')
parser.add_argument('--data', default='WSIDataset', type=str,
                    help='dataset')    
parser.add_argument('--seed', default=7, type=int,
                    help='torch random seed')                
parser.add_argument('--nfold', default=5, type=int,
                    help='number of fold')                         
parser.add_argument('--fold_idx', default=0, type=int,
                    help='fold idx')                    
parser.add_argument('-b', '--batch_size', default=1, type=int,
                    help='batch size')          
parser.add_argument('--epochs', default=100, type=int,
                    help='number of epochs')   
parser.add_argument('--patch_dim', default=1536, type=int,
                    help='patch dim')   
parser.add_argument('--cell_dim', default=1280, type=int,
                    help='cell dim')         
parser.add_argument('--hidden_dim1', default=512, type=int,
                    help='hidden layer dim')        
parser.add_argument('--hidden_dim2', default=256, type=int,
                    help='hidden layer dim')            
parser.add_argument('--hidden_dim3', default=128, type=int,
                    help='hidden layer dim')              
parser.add_argument('--num_classes', default=2, type=int,
                    help='number of classes')                 
parser.add_argument('--nsamples', default=15000, type=int,
                    help='number of samples to pick randomly')     
parser.add_argument('--distance_metric', default='euclidean', type=str, 
                    help='distance metric for spatial bias')  
parser.add_argument('--use_spatial_bias', action='store_true', 
                    default=False, help='use spatial bias')  
parser.add_argument('--use_cell_ratios', action='store_true', 
                    default=False, help='use cell ratios')  
parser.add_argument('--use_patch_embeddings', action='store_true', default=True,
                   help='use patch embeddings in the model') 
parser.add_argument('--patch_embeddings_only', action='store_true', default=False,
                   help='use patch embeddings only in the model')  
parser.add_argument('--use_linearprob', action='store_true', default=False,
                   help='use patches filtered by linear probe')   
parser.add_argument('--tumor_only', action='store_true', default=False,
                   help='use patches from tumor region only')   
parser.add_argument('--use_single_cell', default=-1, type=int, 
                    help='use only one type of cell')    
parser.add_argument('--use_extended_dataset', action='store_true', default=False,
                   help='use extended dataset')                        
parser.add_argument('--code', default='testing', type=str,
                    help='exp code')                        
parser.add_argument('-t', '--threshold', default=0.5, type=float,
                    help='accuracy threshold') 
parser.add_argument('--lr', default=5e-5, type=float, 
                    help='init learning rate')  
parser.add_argument('--dropout', default=0.1, type=float, 
                    help='droupout rate')     
parser.add_argument('--regtype', default='l2', type=str, 
                    help='regularization type l1/l2') 
parser.add_argument('--reg', type=float, default=1e-5,
                    help='weight decay (default: 1e-5)')
parser.add_argument('--weighted_sample', action='store_true', 
                    default=False, help='enable weighted sampling')                    
parser.add_argument('--freq', default=100, type=int, 
                    help='training log display frequency')                              
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                    help='evaluate model on validation set')  
parser.add_argument('--pretrained', default='', type=str, 
                    help='pretrained model for validate')                        
parser.add_argument('--pw', default=1, type=int, 
                    help='factor to multiply ratio of positive class by it')        
parser.add_argument('--patience', default=20, type=int, 
                    help='early stopping patience') 
parser.add_argument('--stop_epoch', default=5, type=int, 
                    help='start epoch to activate early stopping counting') 
parser.add_argument('--monitor', default='auc', type=str, 
                    help='value to monitor for early stopping')                     
parser.add_argument('--num_workers', default=0, type=int, 
                    help='number of workers')                     
parser.add_argument('--projection_dim', default=1, type=int, 
                    help='attention weights projection dimension')                     
parser.add_argument('--aggregation_method', default='norm', type=str, 
                    help='aggregation method')                                          
parser.add_argument('--encoder', default='univ2_all', type=str, 
                    help='patch encoder')                     
parser.add_argument('--t', default=100, type=int, 
                    help='t for keyset')

parser.add_argument('--folds_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/folds_dir/", type=str, help='labels csv file path')
parser.add_argument('--log_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/logs/", type=str, help='directory to store log files')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def setup_logging(args):
    """Set up logging configuration"""
    # Create log directory if it doesn't exist
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir, exist_ok=True)
    
    # Create log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = os.path.join(args.log_dir, f'training_{timestamp}_{args.code}_{args.fold_idx}.log')
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    
    # Log initial setup information
    logging.info(f"Starting new training run at {timestamp}")
    logging.info("Command line arguments:")
    for arg, value in vars(args).items():
        logging.info(f"{arg}: {value}")
    
    return log_filename

def seed_torch(seed=7):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class LoggerProgressMeter(utils.ProgressMeter):
    """Extended ProgressMeter that also logs to file"""
    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
        logging.info('\t'.join(entries))

def extractTopKColumns(matrix):
    '''
    Learn representative negative instances from each normal WSI
    '''
    score  = {}
    rank = np.linalg.matrix_rank(matrix)
    u, s, vh = np.linalg.svd(matrix, full_matrices=True)
    
    for j in range(0, matrix.shape[1]):
        cscore = sum(np.square(vh[0:rank,j]))
        cscore /= rank
        score[j] = min(1, rank*cscore)
        
    prominentColumns = sorted(score, key=score.get, reverse=True)[:rank]
    #Removal of extra dimension\n",
    C = np.squeeze(matrix[:, [prominentColumns]])
    
    return ({"columns": prominentColumns, "matrix": C, "scores": sorted(score.values(), reverse = True)[:rank]})

def run(args):
    # Initialize dataset once
    
    # Store best metrics across all folds
    best_fold_metrics = []
    
    # Run training for each fold
    for fold in range(args.nfold):
        if not fold==args.fold_idx:
            continue

        fold_header = f"\n{'='*20} Fold {fold + 1}/{args.nfold} {'='*20}"
        print(fold_header)
        logging.info(fold_header)

        wsi_dataset_train = pd.read_csv(f"{args.folds_dir}fold{fold+1}_train.csv")
        if args.use_linearprob:
            wsi_dataset_train['embeddings_filename'] = wsi_dataset_train['embeddings_filename'].str.replace(
                'dataset', 'filtered_dataset', regex=False
            )
            wsi_dataset_train = wsi_dataset_train[wsi_dataset_train['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        elif args.tumor_only:
            wsi_dataset_train['embeddings_filename'] = wsi_dataset_train['embeddings_filename'].str.replace(
                'dataset', 'dataset_with_tumor_cells', regex=False
            )
            wsi_dataset_train = wsi_dataset_train[wsi_dataset_train['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        else:
            wsi_dataset_train['embeddings_filename'] = wsi_dataset_train['embeddings_filename'].str.replace(
                'dataset', f'dataset_{args.encoder}', regex=False
            )
            wsi_dataset_train = wsi_dataset_train[wsi_dataset_train['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        # else:
        #     wsi_dataset_train['embeddings_filename'] = wsi_dataset_train['embeddings_filename'].str.replace(
        #         'dataset', 'dataset_4perpatch_512', regex=False
        #     )
        #     wsi_dataset_train = wsi_dataset_train[wsi_dataset_train['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        wsi_paths_train = wsi_dataset_train["embeddings_filename"]
        wsi_labels_train = wsi_dataset_train["recurrence"]

        pos_count_train = (wsi_dataset_train["recurrence"] == 1).sum()
        neg_count_train = (wsi_dataset_train["recurrence"] == 0).sum()

        stats = f"\nSplit: train, Fold: {fold}\n"
        stats += f"Total slides: {len(wsi_dataset_train)}\n"
        stats += f"Positive slides: {pos_count_train}\n"
        stats += f"Negative slides: {neg_count_train}\n"
        print(stats)
        logging.info(stats)

        # Calculate pos_weight for BCEWithLogitsLoss
        pos_weight = torch.tensor([args.pw * (neg_count_train / pos_count_train)], dtype=torch.float32).cuda()

        wsi_dataset_val = pd.read_csv(f"{args.folds_dir}fold{fold+1}_val.csv")
        if args.use_linearprob:
            wsi_dataset_val['embeddings_filename'] = wsi_dataset_val['embeddings_filename'].str.replace(
                'dataset', 'filtered_dataset', regex=False
            )
            wsi_dataset_val = wsi_dataset_val[wsi_dataset_val['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        elif args.tumor_only:
            wsi_dataset_val['embeddings_filename'] = wsi_dataset_val['embeddings_filename'].str.replace(
                'dataset', 'dataset_with_tumor_cells', regex=False
            )
            wsi_dataset_val = wsi_dataset_val[wsi_dataset_val['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        else:
            wsi_dataset_val['embeddings_filename'] = wsi_dataset_val['embeddings_filename'].str.replace(
                'dataset', f'dataset_{args.encoder}', regex=False
            )
            wsi_dataset_val = wsi_dataset_val[wsi_dataset_val['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        # else:
        #     wsi_dataset_val['embeddings_filename'] = wsi_dataset_val['embeddings_filename'].str.replace(
        #         'dataset', 'dataset_4perpatch_512', regex=False
        #     )
        #     wsi_dataset_val = wsi_dataset_val[wsi_dataset_val['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        wsi_paths_val = wsi_dataset_val["embeddings_filename"]
        wsi_labels_val = wsi_dataset_val["recurrence"]

        pos_count_val = (wsi_dataset_val["recurrence"] == 1).sum()
        neg_count_val = (wsi_dataset_val["recurrence"] == 0).sum()

        stats = f"\nSplit: val, Fold: {fold}\n"
        stats += f"Total slides: {len(wsi_dataset_val)}\n"
        stats += f"Positive slides: {pos_count_val}\n"
        stats += f"Negative slides: {neg_count_val}\n"
        print(stats)
        logging.info(stats)

        wsi_dataset_test = pd.read_csv(f"{args.folds_dir}fold{fold+1}_test.csv")
        if args.use_linearprob:
            wsi_dataset_test['embeddings_filename'] = wsi_dataset_test['embeddings_filename'].str.replace(
                'dataset', 'filtered_dataset', regex=False
            )
            wsi_dataset_test = wsi_dataset_test[wsi_dataset_test['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        elif args.tumor_only:
            wsi_dataset_test['embeddings_filename'] = wsi_dataset_test['embeddings_filename'].str.replace(
                'dataset', 'dataset_with_tumor_cells', regex=False
            )
            wsi_dataset_test = wsi_dataset_test[wsi_dataset_test['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        else:
            wsi_dataset_test['embeddings_filename'] = wsi_dataset_test['embeddings_filename'].str.replace(
                'dataset', f'dataset_{args.encoder}', regex=False
            )
            wsi_dataset_test = wsi_dataset_test[wsi_dataset_test['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        # else:
        #     wsi_dataset_test['embeddings_filename'] = wsi_dataset_test['embeddings_filename'].str.replace(
        #         'dataset', 'dataset_4perpatch_512', regex=False
        #     )
        #     wsi_dataset_test = wsi_dataset_test[wsi_dataset_test['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)
        wsi_paths_test = wsi_dataset_test["embeddings_filename"]
        wsi_labels_test = wsi_dataset_test["recurrence"]

        pos_count_test = (wsi_dataset_test["recurrence"] == 1).sum()
        neg_count_test = (wsi_dataset_test["recurrence"] == 0).sum()

        stats = f"\nSplit: test, Fold: {fold}\n"
        stats += f"Total slides: {len(wsi_dataset_test)}\n"
        stats += f"Positive slides: {pos_count_test}\n"
        stats += f"Negative slides: {neg_count_test}\n"
        print(stats)
        logging.info(stats)

        
        lowkeyset = np.ones((1, 4000, args.hidden_dim1))
        highkeyset = np.ones((1, 4000, args.hidden_dim1))

        
        # Initialize model, loss, and optimizer
        net = WSIClassifier(
            patch_dim=args.patch_dim,
            cell_dim=args.cell_dim,
            hidden_dim1=args.hidden_dim1,
            hidden_dim2=args.hidden_dim2,
            hidden_dim3=args.hidden_dim3,
            num_classes=args.num_classes,
            distance_metric=args.distance_metric,
            use_spatial_bias=args.use_spatial_bias,
            use_cell_ratios=args.use_cell_ratios,
            dropout=args.dropout,
            projection_dim=args.projection_dim,
            aggregation_method=args.aggregation_method,
            use_patch_embeddings=args.use_patch_embeddings,
            patch_embeddings_only=args.patch_embeddings_only,
            mil=args.mil,
            lowkeysetlength=lowkeyset.shape[1],
            highkeysetlength=highkeyset.shape[1]
        )
        criterions = [nn.BCEWithLogitsLoss(pos_weight=pos_weight).cuda(), nn.CrossEntropyLoss().cuda()]
        parameters = list(filter(lambda p: p.requires_grad, net.parameters()))
        if args.regtype == "l2":
            optimizer = torch.optim.Adam(parameters, lr=args.lr, weight_decay=args.reg)
        else:
            optimizer = torch.optim.Adam(parameters, lr=args.lr, weight_decay=0)
        
        net.cuda()
        writer = SummaryWriter(os.path.join(args.save, f"fold_{fold}", 
                             time.strftime("%Y-%m-%d-%H:%M:%S", time.gmtime())))
        
        # Set up early stopping
        EarlyStopping = utils.EarlyStopping(
            save_dir=os.path.join(args.save, f"fold_{fold}"), args=args)
        monitor_values = {'acc': 0, 'auc': 1, 'loss': 4, 'f1_score': 5, 'y_index': 6}
        monitor_idx = monitor_values[args.monitor]

        # Training set
        train_dataset = WSIDataset(wsi_paths_train, wsi_labels_train, device, args.use_cell_ratios, args.use_single_cell, args.seed, args.nsamples, 'train')
        val_dataset = WSIDataset(wsi_paths_val, wsi_labels_val, device, args.use_cell_ratios, args.use_single_cell, args.seed, args.nsamples, 'val')
        test_dataset = WSIDataset(wsi_paths_test, wsi_labels_test, device, args.use_cell_ratios, args.use_single_cell, args.seed, args.nsamples, 'test')
        if args.weighted_sample:
            weights = dataset.get_weights()
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=args.batch_size, 
                sampler=torch.utils.data.WeightedRandomSampler(weights, len(weights)),
                num_workers=args.num_workers, pin_memory=False)
        else:
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=args.batch_size, shuffle=True,
                num_workers=args.num_workers, pin_memory=False)

        # Validation set
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=False)

        # Test set
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=False)

        best_epoch = 0
        for epoch in range(args.epochs):
            logging.info(f"\nStarting epoch {epoch}/{args.epochs}")

            # Train for one epoch
            lowkeyset_temp, highkeyset_temp = train(train_loader, net, criterions, optimizer, epoch, args, writer, lowkeyset, highkeyset)

            # Evaluate on validation set
            metrics = validate(val_loader, net, epoch, criterions, args, writer, 'val', lowkeyset, highkeyset)
            
            # Early stopping
            EarlyStopping(epoch, metrics[monitor_idx], net, optimizer)
            
            # Evaluate on testing set
            if EarlyStopping.early_stop:
                _ = validate(test_loader, net, epoch, criterions, args, writer, 'test', lowkeyset, highkeyset)
                early_stop_msg = f'****Early stop at epoch:{epoch-args.patience}'
                print(early_stop_msg)
                logging.info(early_stop_msg)
                break
            else:
                if EarlyStopping.counter == 0:
                    best_metrics = validate(test_loader, net, epoch, criterions, args, writer, 'test', lowkeyset, highkeyset)
                    best_epoch = epoch
                else:
                    _ = validate(test_loader, net, epoch, criterions, args, writer, 'test', lowkeyset, highkeyset)

            lowkeyset, highkeyset = lowkeyset_temp, highkeyset_temp
        
        best_fold_metrics.append(best_metrics)
        fold_result = (f'Fold {fold + 1} best testing result:\n'
                      f'Epoch: {best_epoch}, Acc: {best_metrics[0]:.3f}, AUC: {best_metrics[1]:.3f}, '
                      f'Sen: {best_metrics[2]:.3f}, Spe: {best_metrics[3]:.3f}, Loss: {best_metrics[4]:.3f}, F1 Score: {best_metrics[5]:.3f}, Y Index: {best_metrics[6]:.3f}')
        print(fold_result)
        logging.info(fold_result)
    
    # Calculate and print average metrics across folds
    avg_metrics = np.mean(best_fold_metrics, axis=0)
    std_metrics = np.std(best_fold_metrics, axis=0)
    final_results = '\nAverage performance across folds:'
    final_results += f'\nAcc: {avg_metrics[0]:.3f}±{std_metrics[0]:.3f}'
    final_results += f'\nAUC: {avg_metrics[1]:.3f}±{std_metrics[1]:.3f}'
    final_results += f'\nSen: {avg_metrics[2]:.3f}±{std_metrics[2]:.3f}'
    final_results += f'\nSpe: {avg_metrics[3]:.3f}±{std_metrics[3]:.3f}'
    final_results += f'\nLoss: {avg_metrics[4]:.3f}±{std_metrics[4]:.3f}'
    final_results += f'\nF1 Score: {avg_metrics[5]:.3f}±{std_metrics[5]:.3f}'
    final_results += f'\nY Index: {avg_metrics[6]:.3f}±{std_metrics[6]:.3f}'
    print(final_results)
    logging.info(final_results)

def train(train_loader, model, criterions, optimizer, epoch, args, writer, lowkeyset, highkeyset):
    lowkeyset, highkeyset = torch.from_numpy(lowkeyset).float().cuda(), torch.from_numpy(highkeyset).float().cuda()
    criterion, criterion_q = criterions
    losses = utils.AverageMeter('Loss', ':.4e')

    progress = LoggerProgressMeter(
        len(train_loader),
        [losses],
        prefix="Epoch: [{}]".format(epoch))

    model.train()

    highkeys = np.empty((0, args.hidden_dim1))
    lowkeys = np.empty((0, args.hidden_dim1))

    for i, data in enumerate(train_loader):
        images, target = data
        low = True if target == 0 else False
        if args.mil == "casii":
            target = target.cuda()
            Y_hat, output, As, patch_embeddings = model((images, lowkeyset, highkeyset))
        elif args.mil == "att":
            target = target.cuda().float()
            output, attention_weights, slide_embeddings, W_matrix, samples, patch_embeddings, cellpatchattn = model(images)
            output = output.view(-1).float()
        else:
            target = target.cuda().float()
            output, attention_weights, slide_embeddings, W_matrix, samples, patch_embeddings, cellpatchattn = model(images)
            output = output.view(-1).float()
        
        if i == 0:
            outputs = output
            targets = target
        else:
            outputs = torch.cat((outputs, output), 0)
            targets = torch.cat((targets, target), 0)

        if args.mil == "casii":
            patch_embeddings_npy = patch_embeddings.squeeze(0).cpu().detach().numpy().T
            res = extractTopKColumns(patch_embeddings_npy)
            cols = res["columns"]
            keys = np.transpose(np.squeeze(patch_embeddings_npy[:, cols])) #back to n x dim
            
            length = keys.shape[0]

            try:
                if length <= args.t:
                    if low:
                        lowkeys = np.vstack([lowkeys, keys])
                    else:
                        highkeys = np.vstack([highkeys, keys])
                else:
                    if low:
                        lowkeys = np.vstack([lowkeys, keys[:args.t]])
                    else:
                        highkeys = np.vstack([highkeys, keys[:args.t]])
            except:
                print(keys.shape)
                print(lowkeys.shape)
                print(highkeys.shape)
                print(keys[:10].shape)
        

        # Calculate the standard loss
        if args.mil == "casii":
            loss = criterion_q(output, target)
        else:
            loss = criterion(output, target)
        
        # Add L1 regularization
        if args.regtype == "l1" and args.reg > 0:
            l1_loss = 0
            for param in model.parameters():
                l1_loss += torch.sum(torch.abs(param))
            loss += args.reg * l1_loss

        
        losses.update(loss.item(), args.batch_size)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % args.freq == 0:
            progress.display(i)

    acc, sen, spe, auc, f1_score, y_index = utils.accuracy(outputs, targets, args.threshold, False, mil=args.mil)

    train_metrics = (f'Training metrics - Epoch [{epoch}] '
                    f'Acc: {acc:.3f}, Sen: {sen:.3f}, Spe: {spe:.3f}, AUC: {auc:.3f}, Loss: {losses.avg:.3f}, F1 Score: {f1_score:.3f}, Y Index: {y_index:.3f}')
    logging.info(train_metrics)

    if writer:
        writer.add_scalar("Loss/train", losses.avg, epoch)
        writer.add_scalar("Accuracy/train", acc, epoch)
        writer.add_scalar("sen/train", sen, epoch)
        writer.add_scalar("spe/train", spe, epoch)
        writer.add_scalar("auc/train", auc, epoch)
        writer.add_scalar("F1 Score/train", f1_score, epoch)
        writer.add_scalar("Y Index/train", y_index, epoch)

    return lowkeys, highkeys


def validate(val_loader, model, epoch, criterions, args, writer, val='val', lowkeyset=None, highkeyset=None):
    lowkeyset, highkeyset = torch.from_numpy(lowkeyset).float().cuda(), torch.from_numpy(highkeyset).float().cuda()
    criterion, criterion_q = criterions
    losses = utils.AverageMeter('Loss', ':.4e')

    model.eval()
    with torch.no_grad():
        for i, data in enumerate(val_loader):    
            images, target = data
            target = target.cuda().float()
            if args.mil == "casii":
                Y_hat, output, As, patch_embeddings = model((images, lowkeyset, highkeyset))
            elif args.mil == "att":
                output, attention_weights, slide_embeddings, W_matrix, samples, patch_embeddings, cellpatchattn = model(images)
            else:
                output, attention_weights, slide_embeddings, W_matrix, samples, patch_embeddings, cellpatchattn = model(images)
            output = output.view(-1).float()

            if i == 0:
                outputs = output
                targets = target
            else:
                outputs = torch.cat((outputs, output), 0)
                targets = torch.cat((targets, target), 0)

            loss = criterion(output, target)
            losses.update(loss.item(), args.batch_size)

    acc, sen, spe, auc, f1_score, y_index = utils.accuracy(outputs, targets, args.threshold, mil=args.mil)

    if val == 'val':
        metrics_msg = (f' **Validation Acc {acc:.3f} sen {sen:.3f} spe {spe:.3f} '
                      f'AUC {auc:.3f} LOSS {losses.avg:.3f} F1 Score {f1_score:.3f} Y Index {y_index:.3f}')
    else:
        metrics_msg = (f' ***Testing Acc {acc:.3f} sen {sen:.3f} spe {spe:.3f} '
                      f'AUC {auc:.3f} LOSS {losses.avg:.3f} F1 Score {f1_score:.3f}  Y Index {y_index:.3f}')

    print(metrics_msg)
    logging.info(metrics_msg)

    if writer:
        writer.add_scalar("Loss/"+val, losses.avg, epoch)
        writer.add_scalar("Accuracy/"+val, acc, epoch)
        writer.add_scalar("sen/"+val, sen, epoch)
        writer.add_scalar("spe/"+val, spe, epoch)
        writer.add_scalar("auc/"+val, auc, epoch)
        writer.add_scalar("F1 Score/"+val, f1_score, epoch)
        writer.add_scalar("Y Index/"+val, y_index, epoch)

    return acc, auc, sen, spe, losses.avg, f1_score, y_index

if __name__ == '__main__':
    args = parser.parse_args()
    
    save_dir = "/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/results/{}/runs/{}_s{}".format(
        args.code, args.code, args.seed)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)    
    
    seed_torch(args.seed)
    args.save = save_dir

    # Setup logging before starting the run
    log_file = setup_logging(args)
    logging.info(f"Log file created at: {log_file}")

    run(args)