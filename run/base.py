import os,pickle, sys,re
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, ShuffleSplit
from sklearn.metrics import r2_score
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torchvision import transforms
from torch.utils.data import random_split

GIT_HUB = os.environ["GIT_HUB"] if "GIT_HUB" in os.environ else "/home/dkoh2/Github/"
print("GIT_HUB read from: " + GIT_HUB)
sys.path.insert(0, GIT_HUB)
from Preliminary.model.common_model import *
from Preliminary.model.GNN_gate2node import *
from Preliminary.model.GNN_pin2node import *
from Preliminary.model.netlistDataset import NetlistGraphDataset
from Preliminary.utils.utils import *

datasetDict =  {
    'train_1' : ["train1.csv","test1.csv"],
    'area_1' : ["area_train1.csv","area_test1.csv"],
    'cpath_1' : ["cpath_train1.csv","cpath_test1.csv"],
    'cpath_cv' : ["cpath_test1.csv","cpath_test1.csv"],
    'pleak_1' : ["pleak_train1.csv","pleak_test1.csv"],
    'cv_1' : ['cv1.csv','cv1.csv'],
    'vga_lcd_cpath_2' : ['vga_lcd_cpath_train_2.csv','vga_lcd_cpath_test_2.csv'],
    'ethernet_cpath_2' : ['ethernet_cpath_train_2.csv','ethernet_cpath_test_2.csv'],
    'pci_cpath_2' : ['pci_cpath_train_2.csv','pci_cpath_test_2.csv'],
    'spi_cpath_2' : ['spi_cpath_train_2.csv','spi_cpath_test_2.csv'],
    'ac97_ctrl_cpath_2' : ['ac97_ctrl_cpath_train_2.csv','ac97_ctrl_cpath_test_2.csv'],
    'fpu_cpath_2' : ['fpu_cpath_train_2.csv','fpu_cpath_test_2.csv'],
    'tv80_cpath_2' : ['tv80_cpath_train_2.csv','tv80_cpath_test_2.csv'],
    'mem_ctrl_cpath_2' : ['mem_ctrl_cpath_train_2.csv','mem_ctrl_cpath_test_2.csv'],
    'vga_lcd_cpath_1' : ['vga_lcd_cpath_test_1.csv','vga_lcd_cpath_test_1.csv'],
    'ethernet_cpath_1' : ['ethernet_cpath_test_1.csv','ethernet_cpath_test_1.csv'],
    'pci_cpath_1' : ['pci_cpath_test_1.csv','pci_cpath_test_1.csv'],
    'spi_cpath_1' : ['spi_cpath_test_1.csv','spi_cpath_test_1.csv'],
    'ac97_ctrl_cpath_1' : ['ac97_ctrl_cpath_test_1.csv','ac97_ctrl_cpath_test_1.csv'],
    'fpu_cpath_1' : ['fpu_cpath_test_1.csv','fpu_cpath_test_1.csv'],
    'tv80_cpath_1' : ['tv80_cpath_test_1.csv','tv80_cpath_test_1.csv'],
    'mem_ctrl_cpath_1' : ['mem_ctrl_cpath_test_1.csv','mem_ctrl_cpath_test_1.csv'],
    'cv_2' : ['cv2.csv','cv2.csv'],
    'cpath_2' : ["cpath_train2.csv","cpath_test2.csv"]
}

class Base(object):
    def __init__(self,args):
        self.args = args
        self.node_type = self.args.node_type
        self.model_phase = self.args.model_phase
        
        # Define Directory path
        self.DATA_DIR = os.path.join('/home/dkoh2/Github/Preliminary/dataset/pyG_data/',self.node_type)
        if self.model_phase=='retrain':
            self.DUMP_DIR = os.path.join('/home/dkoh2/Github/Preliminary/results/',self.node_type,self.args.model_type,self.args.dataset,self.args.retrain_dataset)
            self.LOAD_DIR = os.path.join('/home/dkoh2/Github/Preliminary/results/',self.node_type,self.args.model_type,self.args.dataset)
            self.dataset = self.args.retrain_dataset
        else:
            self.DUMP_DIR = os.path.join('/home/dkoh2/Github/Preliminary/results/',self.node_type,self.args.model_type,self.args.dataset)
            self.dataset = self.args.dataset
        
        # Generate necessary Directory
        if not os.path.exists(self.DUMP_DIR):
            os.mkdir(self.DUMP_DIR)
        if not os.path.exists(self.DUMP_DIR+'/Statistics'):
            os.mkdir(self.DUMP_DIR+'/Statistics')
        if not os.path.exists(self.DUMP_DIR+'/Model'):
            os.mkdir(self.DUMP_DIR+'/Model')
        if not os.path.exists(self.DUMP_DIR+'/Plot'):
            os.mkdir(self.DUMP_DIR+'/Plot')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_train'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_train')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_test'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_test')
        
        if not self.args.crossvalidation == "False":
            self.save_model_name = 'Model_' + str(self.dataset)
            # self.save_model_name = 'Model_'+str(self.dataset)+'_'+str(self.args.model_type) +'_'+str(self.node_type)
            if not os.path.exists(self.DUMP_DIR+'/Plot/Hist'):
                os.mkdir(self.DUMP_DIR+'/Plot/Hist')
            if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_train'):
                os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_train')
            if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_test'):
                os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_test')
            if not os.path.exists(self.DUMP_DIR+'/csv'):
                os.mkdir(self.DUMP_DIR+'/csv')
        
        # Define Stats needed for training
        if self.node_type == 'gate2node':
            self.nodeEmbeddingDim = 3
        elif self.node_type == 'pin2node':
            pin_setting = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary','dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
            pin_setting=pin_setting.iloc[0].to_list()
            self.nodeEmbeddingDim = max(pin_setting)+1
            self.edge_feat_num = 4
        elif self.node_type == 'pin2node_LUT_slew':
            pin_setting = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary','dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
            pin_setting=pin_setting.iloc[0].to_list()
            self.nodeEmbeddingDim = max(pin_setting)+1
            self.edge_feat_num = 1
        elif self.node_type == 'pin2node_Lopera':
            pin_setting = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary','dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
            pin_setting=pin_setting.iloc[0].to_list()
            self.nodeEmbeddingDim = max(pin_setting)+1
            self.edge_feat_num = 2
        else:
            print("\nnode_type error")
            exit(0)

        # Define Hyperparameters
        self.batchSize = self.args.batch
        self.num_epochs = self.args.epochs
        self.learning_rate = self.args.lr
        self.IS_STATS_AVAILABLE = True
    
    def load_stats(self):
        if self.IS_STATS_AVAILABLE:
            with open(os.path.join(self.DATA_DIR,'mongoDB_Statistics.pickle'),'rb') as f:
                targetStatsDict = pickle.load(f)
            with open(os.path.join(self.DATA_DIR,'mongoDB_meanDict.pickle'),'rb') as f:
                meanDict = pickle.load(f)
            with open(os.path.join(self.DATA_DIR,'mongoDB_stdDict.pickle'),'rb') as f:
                stdDict = pickle.load(f)
        else:
            print("\nNo file found for number of gates")
            exit(0)
        
        return targetStatsDict,meanDict,stdDict
    
    def define_model(self,num_classes):
        if self.node_type == 'gate2node':
            node_encoder = NodeEncoder_gate2node(emb_dim=self.nodeEmbeddingDim)
            if self.args.model_type == 'GCN':
                gnn_node = GCN_node_gate2node(node_encoder=node_encoder,node_enc_out_dim=self.nodeEmbeddingDim)
            elif self.args.model_type == 'GAT':
                gnn_node = GAT_node_gate2node(node_encoder=node_encoder,node_enc_out_dim=self.nodeEmbeddingDim)
        elif self.node_type == 'pin2node' or self.node_type == 'pin2node_LUT_slew' or self.node_type == 'pin2node_Lopera':
            node_encoder = NodeEncoder_pin2node(emb_dim=self.nodeEmbeddingDim)
            if self.args.model_type == 'GCN':
                gnn_node = GCN_node_pin2node(node_encoder=node_encoder,node_enc_out_dim=self.nodeEmbeddingDim)
            elif self.args.model_type == 'GAT':
                gnn_node = GAT_node_pin2node(node_encoder=node_encoder,node_enc_out_dim=self.nodeEmbeddingDim)
        
        model = GNN(node_encoder=node_encoder,gnn_node=gnn_node,n_class=num_classes)

        return model

    def train(self,model,device,dataloader,optimizer,loss_fn,num_classes,phase):
        epochLoss = 0
        if phase == 'train':
            model.train()
            for batch in tqdm(dataloader, desc="Iteration",file=sys.stdout):
                batch = batch.to(device)
                lbl = batch.target.reshape(-1, num_classes)
                optimizer.zero_grad()
                pred = model(batch)
                
                loss = loss_fn(pred,lbl)
                epochLoss += loss.detach().item()
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        else:
            model.eval()
            with torch.no_grad():
                for batch in tqdm(dataloader, desc="Iteration",file=sys.stdout):
                    batch = batch.to(device)
                    lbl = batch.target.reshape(-1, num_classes)
                    optimizer.zero_grad()
                    pred = model(batch)
                    
                    loss = loss_fn(pred,lbl)
                    epochLoss += loss.detach().item()
                    
                    optimizer.zero_grad()
            
        return epochLoss

    def test(self,model, device, dataloader, loss_fn, num_classes,meanDict,stdDict):
        model.eval()
        # testLoss = 0
        actualNorm,predictionNorm,actualDenorm,predictionDenorm,desnameList=[],[],[],[],[]
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Iteration",file=sys.stdout):
                batch = batch.to(device)
                pred = model(batch)
                lbl = batch.target.reshape(-1, num_classes)
                
                actualNorm.append(lbl.detach().cpu())
                predictionNorm.append(pred.detach().cpu())
                actualDenorm.append(denormalizeTargets(lbl.detach().cpu(),batch.desname,meanDict,stdDict))
                predictionDenorm.append(denormalizeTargets(pred.detach().cpu(),batch.desname,meanDict,stdDict))
                desnameList += batch.desname
                # mseVal = loss_fn(pred, lbl)
                # testLoss += mseVal
                
        actualNorm=torch.stack(actualNorm,dim=0)
        predictionNorm=torch.stack(predictionNorm,dim=0)
        actualDenorm=torch.stack(actualDenorm,dim=0)
        predictionDenorm=torch.stack(predictionDenorm,dim=0)
                
        actualNorm = actualNorm.reshape(-1, num_classes)
        predictionNorm = predictionNorm.reshape(-1, num_classes)
        actualDenorm = actualDenorm.reshape(-1, num_classes)
        predictionDenorm = predictionDenorm.reshape(-1, num_classes)
        
        test_loss = loss_fn(predictionNorm, actualNorm).item()
        absPctErr = torch.abs((actualDenorm-predictionDenorm)/actualDenorm)
        # mapeScore = torch.mean(absPctErr)
        # maxapeScore = absPctErr.max()
        # r2 = r2_score(actualDenorm.detach().cpu().numpy(),predictionDenorm.detach().cpu().numpy(),multioutput='raw_values')
        return test_loss, desnameList, actualDenorm, predictionDenorm, absPctErr.detach().cpu()

    def trainModel(self):
        # Setup device
        device = "cuda:"+self.args.cuda_idx if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # Load data statistics
        targetStatsDict,meanDict,stdDict = self.load_stats()
        
        # Load train and test datasets
        trainDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.dataset][0])
        testDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.dataset][1])
        trainDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
        testDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
        
        # Initialize the dataloaders
        # valid_dl = DataLoader(valid_DS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        train_dl = DataLoader(trainDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        test_dl = DataLoader(testDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        
        # Setup 
        num_classes = 12
        
        # Define the model
        print("Defining the model...")
        model = self.define_model(num_classes)
        optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, 'min')
        loss_fn = torch.nn.MSELoss()
        
        # Load the model
        if self.model_phase == 'retrain':
            print("Loading the model...")
            model.load_state_dict(torch.load(os.path.join(self.LOAD_DIR,'Model',self.args.load_former_model)))
            for param in model.gnn_node.parameters():
                param.requires_grad = False   
        model = model.to(device)
        
        # Train or Retrain Data
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            # Monitor the loss parameters
            valid_curve,train_loss = [],[]

            for ep in range(1, self.num_epochs + 1):
                print("\nEpoch [{}/{}]".format(ep, self.num_epochs))
                print("\nTraining..")
                trainLoss = self.train(model, device, train_dl, optimizer, loss_fn, num_classes, 'train')

                print("\nEvaluation..")
                validLoss = self.train(model, device, train_dl,optimizer, loss_fn, num_classes, 'valid')
                scheduler.step(validLoss)
                print({'Train loss': trainLoss,'Validation loss': validLoss})
                
                current_lr = optimizer.param_groups[0]['lr']
                valid_curve.append(validLoss)
                train_loss.append(trainLoss)
                # if len(valid_curve) == 0 or min(valid_curve) > validLoss:
                if len(valid_curve) == 0 or current_lr < self.learning_rate:
                    # triggertimes += 1
                    # print('Trigger Times:', triggertimes)
                    # if triggertimes >= patience:
                    #     print('Early Stopping Triggered!')
                    torch.save(model.state_dict(), os.path.join(self.DUMP_DIR,'Model', '{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.dataset, ep, validLoss)))
                    validLoss_end = validLoss
                    trainLoss_end = trainLoss
                    Epoch_end = ep
                    break
                
        
        # Load model for Test
        if self.model_phase == 'evaluate':
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',self.args.load_former_model)))
        else:
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model','{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.dataset, Epoch_end, validLoss_end))))
        train_test_loss, train_desnameList, train_actualDenorm, train_predictionDenorm, train_absPctErr = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
        test_loss, desnameList, actualDenorm, predictionDenorm, absPctErr = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)
        print("\nTest loss.. :"+str(test_loss))
    
        # Save Statistics
        # Stats (Graph)
        dictionary = {}
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            dictionary['Epochs'] = Epoch_end
            
        dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.dataset][1])))
        
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            dictionary['Train loss end Graph'] = trainLoss_end
            dictionary['Validation loss end Graph'] = validLoss_end
        else:
            dictionary['Train Test loss end Graph'] = train_test_loss
            
        dictionary['Test loss end Graph'] = test_loss
        
        # Generate Stats
        dictionary = save_stats(dictionary,train_absPctErr,train_desnameList,train_actualDenorm, train_predictionDenorm,'Train','Graph')
        dictionary = save_stats(dictionary,absPctErr,desnameList,actualDenorm, predictionDenorm,'Test','Graph')
        
        # Save Stats
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph'+str(self.model_phase)+'_Statistics.csv',index=True)
        
        # Plot loss
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve))],valid_curve,
                    Epoch_end,validLoss_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end",
                    'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(0,Epoch_end,validLoss_end,test_loss,torch.mean(absPctErr)))
            plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss))],train_loss,
                    Epoch_end,trainLoss_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end",
                    'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(0,Epoch_end,trainLoss_end,test_loss,torch.mean(absPctErr)))
            
        # Evaluate on train data
        doScatterPlot(train_desnameList,train_actualDenorm,train_predictionDenorm,self.DUMP_DIR,str(self.model_phase)+'_train','0')
        
        # Evaluate on test data
        doScatterPlot(desnameList,actualDenorm,predictionDenorm,self.DUMP_DIR,str(self.model_phase)+'_test','0')            

    def trainModel_CV(self):
        # Setup device
        device = "cuda:"+self.args.cuda_idx if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # Load data statistics
        targetStatsDict,meanDict,stdDict = self.load_stats()
        
        # Setup 
        num_classes = 12
        
        # Load overall dataset
        crossvalDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.dataset][0])        
        csvdata = pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.dataset][0]))
        datalength = len(csvdata)
        if self.args.crossvalidation == 'CV':
            # crossvalIter = ShuffleSplit(n_splits=self.args.num_splits, test_size=47/48, random_state=self.args.random_seed)
            # crossvalIter = ShuffleSplit(n_splits=self.args.num_splits, test_size=383/384, random_state=self.args.random_seed)
            crossvalIter = ShuffleSplit(n_splits=self.args.num_splits, test_size=380/960)
            y = None
        elif self.args.crossvalidation == 'SK':
            crossvalIter = StratifiedKFold(n_splits = self.args.num_splits)
            # y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            y = np.zeros(datalength,dtype=np.int8)

        torch.manual_seed(self.args.random_seed)

        split = list(crossvalIter.split(crossvalDS,y)) 
        data_lengths = { 'train':len(split[0][0]), 'valid':len(split[0][1]) }
        print(f"Data split: training {data_lengths['train']} valid {data_lengths['valid']}")
        # load_model_list = [
        #     'cv_1_0-epoch-100-val_loss-143.655.pt','cv_1_1-epoch-99-val_loss-119394.668.pt','cv_1_2-epoch-16-val_loss-488586.696.pt','cv_1_3-epoch-100-val_loss-138.504.pt'
        # ]
        # load_model_list = [
        #     'cv_1_0-epoch-51-val_loss-234.903.pt','cv_1_1-epoch-33-val_loss-92467.342.pt','cv_1_2-epoch-47-val_loss-28510.000.pt','cv_1_3-epoch-55-val_loss-828.025.pt','cv_1_4-epoch-32-val_loss-103206.962.pt','cv_1_5-epoch-23-val_loss-31133.388.pt','cv_1_6-epoch-96-val_loss-140.709.pt','cv_1_7-epoch-59-val_loss-55504.191.pt','cv_1_8-epoch-75-val_loss-2185.938.pt','cv_1_9-epoch-70-val_loss-136.926.pt','cv_1_10-epoch-80-val_loss-138.915.pt','cv_1_11-epoch-47-val_loss-66157.599.pt','cv_1_12-epoch-92-val_loss-141.351.pt','cv_1_13-epoch-71-val_loss-5345.374.pt','cv_1_14-epoch-68-val_loss-140.548.pt','cv_1_15-epoch-99-val_loss-261.199.pt','cv_1_16-epoch-77-val_loss-144.704.pt','cv_1_17-epoch-25-val_loss-50466.150.pt','cv_1_18-epoch-49-val_loss-214.812.pt','cv_1_19-epoch-89-val_loss-136.172.pt','cv_1_20-epoch-85-val_loss-46843.404.pt','cv_1_21-epoch-60-val_loss-141.678.pt','cv_1_22-epoch-100-val_loss-137.403.pt','cv_1_23-epoch-19-val_loss-394.586.pt','cv_1_24-epoch-96-val_loss-739.948.pt','cv_1_25-epoch-45-val_loss-48478.914.pt','cv_1_26-epoch-100-val_loss-137.509.pt','cv_1_27-epoch-70-val_loss-1694.284.pt','cv_1_28-epoch-100-val_loss-143.757.pt','cv_1_29-epoch-55-val_loss-145.166.pt','cv_1_30-epoch-98-val_loss-142.082.pt','cv_1_31-epoch-99-val_loss-141.883.pt','cv_1_32-epoch-31-val_loss-108260.490.pt','cv_1_33-epoch-93-val_loss-137.829.pt','cv_1_34-epoch-60-val_loss-151.400.pt','cv_1_35-epoch-100-val_loss-140.878.pt','cv_1_36-epoch-25-val_loss-199479.578.pt','cv_1_37-epoch-31-val_loss-21548.254.pt','cv_1_38-epoch-24-val_loss-227288.604.pt','cv_1_39-epoch-97-val_loss-142.310.pt'
        # ]
        load_model_list,details = pick_highest_epoch_per_split(os.path.join(self.DUMP_DIR,'Model'))
        print("Selected per-split checkpoints:")
        print(load_model_list)
        for s in sorted(details):
            b = details[s]
            print(f"split {s}: epoch={b['epoch']} -> {os.path.basename(b['file'])}")
        # start_split = 211
        # start_split = 73
        
        for split, (trainID,testID) in enumerate(crossvalIter.split(crossvalDS,y)):
            # if split < start_split:
            #     continue
            if self.model_phase == 'train' or self.model_phase == 'retrain':
                # Data track
                traindict,testdict = {},{}
                train_data,test_data = [],[]
                
                # Make csv from index of split
                for i in trainID:
                    train_data.append(csvdata['fileName'][i])
                for i in testID:
                    test_data.append(csvdata['fileName'][i])
                
                traindict['fileName'] = train_data
                testdict['fileName'] = test_data
                
                trainframe = pd.DataFrame(traindict) 
                trainframe.to_csv(self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv')
                
                testframe = pd.DataFrame(testdict) 
                testframe.to_csv(self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv')
            
            else:
                os.rename(self.DUMP_DIR+'/csv/'+self.save_model_name + '_train_' + str(split)+'.csv',self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv')
                os.rename(self.DUMP_DIR+'/csv/'+self.save_model_name + '_test_' + str(split)+'.csv',self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv')
        
            
            # Load train and test datasets
            trainSS = NetlistGraphDataset(root=self.DATA_DIR,filePath=self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv')
            testSS = NetlistGraphDataset(root=self.DATA_DIR,filePath=self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv')
            trainSS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
            testSS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
            # Split the training data into training and validation dataset
            # training_validation_samples = [int(0.8*len(trainDS)),len(trainDS)-int(0.8*len(trainDS))]
            # train_DS,valid_DS = random_split(trainDS,training_validation_samples)

            # Initialize the dataloaders
            # trainDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,numGatesAndLPStats,meanDict,self.targets)])
            # testDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,numGatesAndLPStats,meanDict,self.targets)])
            # train_dl = DataLoader(train_DS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
            # valid_dl = DataLoader(valid_DS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)        
            train_dl = DataLoader(trainSS,batch_size=self.batchSize,pin_memory=True,num_workers=4)
            test_dl = DataLoader(testSS,batch_size=self.batchSize,pin_memory=True,num_workers=4)
            
            # Define the model
            model = self.define_model(num_classes)
            optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
            scheduler = ReduceLROnPlateau(optimizer, 'min')
            loss_fn = torch.nn.MSELoss()
            
            # Load the model
            if self.model_phase == 'retrain':
                print("Loading the model...")
                model.load_state_dict(torch.load(os.path.join(self.LOAD_DIR,'Model',self.args.load_former_model)))
                for param in model.gnn_node.parameters():
                    param.requires_grad = False   
            model = model.to(device)

            # Train or Retrain Data
            if self.model_phase == 'train' or self.model_phase == 'retrain':

                # Monitor the loss parameters
                valid_curve,train_loss,ape05Conf,ape95Conf = [],[],[],[]
                validLoss_end = 0
                trainLoss_end = 0
                Epoch_end = 0

                for ep in range(1, self.num_epochs + 1):
                    print("\nEpoch [{}/{}]".format(ep, self.num_epochs))
                    print("\nTraining..")
                    trainLoss = self.train(model, device, train_dl, optimizer, loss_fn, num_classes, 'train')

                    print("\nEvaluation..")
                    validLoss = self.train(model, device, train_dl,optimizer, loss_fn, num_classes, 'valid')
                    scheduler.step(validLoss)
                    print({'Train loss': trainLoss,'Validation loss': validLoss})

                    current_lr = optimizer.param_groups[0]['lr']
                    # valid_curve.append(validLoss)
                    # train_loss.append(trainLoss)
                    if len(valid_curve) == 0 or min(valid_curve) > validLoss:
                    # if len(valid_curve) == 0 or current_lr < self.learning_rate:
                        # triggertimes += 1
                        # print('Trigger Times:', triggertimes)
                        # if triggertimes >= patience:
                        #     print('Early Stopping Triggered!')
                        torch.save(model.state_dict(), os.path.join(self.DUMP_DIR,'Model', '{}_{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.dataset, str(split) ,ep, validLoss)))
                        validLoss_end = validLoss
                        trainLoss_end = trainLoss
                        Epoch_end = ep
                        # break
                    valid_curve.append(validLoss)
                    train_loss.append(trainLoss)
            
            # Load model for Test
            if self.model_phase == 'evaluate':
                model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',load_model_list[int(split)]),weights_only=False))
            else:
                model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model','{}_{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.dataset, str(split) ,Epoch_end, validLoss_end)),weights_only=False))

                
            train_test_loss, train_desnameList, train_actualDenorm, train_predictionDenorm, train_absPctErr = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
            test_loss, desnameList, actualDenorm, predictionDenorm, absPctErr = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)
            # test_loss, mapeScore, maxapeScore, absPctErr = self.test(model, device, test_dl,loss_fn,num_classes,meanDict,stdDict)
            if self.model_phase == 'train' or self.model_phase == 'retrain':
                print(f"Split {split} TL/VL {trainLoss/validLoss:.4e} Test loss: log nMSE {test_loss:>4f} dnMAPE {torch.mean(absPctErr):>8f} dnMaxAPE {absPctErr.max():>8f}")
            else:
                print(f"Split {split} Test loss: log nMSE {test_loss:>4f} dnMAPE {torch.mean(absPctErr):>8f} dnMaxAPE {absPctErr.max():>8f}")
            
            # Plot Histogram for Graph
            # train_minapeScore = train_absPctErr.min()
            train_ape05Conf,train_pct1 = confidencePercentile(train_absPctErr,0.05,num_classes)
            train_ape95Conf,train_pct2 = confidencePercentile(train_absPctErr,0.95,num_classes)
            plotHistogram(train_absPctErr.numpy(),train_absPctErr.min(),train_absPctErr.max(),train_ape05Conf,train_ape95Conf,self.DUMP_DIR,split,num_classes,str(self.model_phase)+"_train")            
            # minapeScore = absPctErr.min()
            ape05Conf,pct1 = confidencePercentile(absPctErr,0.05,num_classes)
            ape95Conf,pct2 = confidencePercentile(absPctErr,0.95,num_classes)
            plotHistogram(absPctErr.numpy(),absPctErr.min(),absPctErr.max(),ape05Conf,ape95Conf,self.DUMP_DIR,split,num_classes,str(self.model_phase)+"_test")
            
            # Save Statistics
            # Stats (Graph)
            dictionary = {}
            
            if self.model_phase == 'train' or self.model_phase == 'retrain':
                dictionary['Epochs'] = Epoch_end
            
            dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv')))
            dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv')))
        
            if self.model_phase == 'train' or self.model_phase == 'retrain':
                dictionary['Train loss end Graph'] = trainLoss_end
                dictionary['Validation loss end Graph'] = validLoss_end
            else:
                dictionary['Train loss end Graph'] = train_test_loss
            
            dictionary['Test loss end Graph'] = test_loss
            
            dictionary = save_stats(dictionary,train_absPctErr,train_desnameList,train_actualDenorm, train_predictionDenorm,'Train','Graph')
            dictionary = save_stats(dictionary,absPctErr,desnameList,actualDenorm, predictionDenorm,'Test','Graph')
            
            dataframe = pd.DataFrame(dictionary,index=[int(split)]) 
            graph_file_exists = os.path.isfile(os.path.join(self.DUMP_DIR+'/Statistics/Graph_'+str(self.model_phase)+'_Statistics.csv'))
            if graph_file_exists:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph_'+str(self.model_phase)+'_Statistics.csv',mode='a',header=False,index=True)
            else:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph_'+str(self.model_phase)+'_Statistics.csv',index=True)
            
            # Plot loss
            if self.model_phase == 'train' or self.model_phase == 'retrain':
                plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve))],valid_curve,
                            Epoch_end,validLoss_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end",
                        'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(split,Epoch_end,validLoss_end,test_loss,torch.mean(absPctErr)))
                plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss))],train_loss,
                            Epoch_end,trainLoss_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end",
                            'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(split,Epoch_end,trainLoss_end,test_loss,torch.mean(absPctErr)))
            
            # Evaluate on train data
            doScatterPlot(train_desnameList,train_actualDenorm,train_predictionDenorm,self.DUMP_DIR,str(self.model_phase)+'_train',split)
            
            # Evaluate on test data
            doScatterPlot(desnameList,actualDenorm,predictionDenorm,self.DUMP_DIR,str(self.model_phase)+'_test',split)            
            
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_train_' + str(split)+'.csv')
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_test_' + str(split)+'.csv')
        