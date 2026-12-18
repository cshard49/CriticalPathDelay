import os,pickle, sys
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
    'cpath_2' : ["cpath_test1.csv","cpath_test1.csv"],
    'cpath_cv' : ["cpath_test1.csv","cpath_test1.csv"],
    'pleak_1' : ["pleak_train1.csv","pleak_test1.csv"],
    'cv_1' : ['cv1.csv','cv1.csv'],
    'cv_2' : ['cv2.csv','cv2.csv'],
    'cpath_2' : ["cpath_train2.csv","cpath_test2.csv"]
}

class Base_EGAT(object):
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
        
        if not os.path.exists(self.DUMP_DIR):
            os.mkdir(self.DUMP_DIR)
        if not os.path.exists(self.DUMP_DIR+'/Statistics'):
            os.mkdir(self.DUMP_DIR+'/Statistics')
        if not os.path.exists(self.DUMP_DIR+'/Model'):
            os.mkdir(self.DUMP_DIR+'/Model')
        if not os.path.exists(self.DUMP_DIR+'/Plot'):
            os.mkdir(self.DUMP_DIR+'/Plot')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_train_x'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_train_x')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_train_y'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_train_y')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_test_x'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_test_x')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_test_y'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_'+str(self.model_phase)+'_test_y')    
        
        if not self.args.crossvalidation == "False":
            self.save_model_name = 'Model_' + str(self.dataset)
            if not os.path.exists(self.DUMP_DIR+'/Plot/Hist'):
                os.mkdir(self.DUMP_DIR+'/Plot/Hist')
            if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_train_x'):
                os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_train_x')
            if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_train_y'):
                os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_train_y')
            if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_test_x'):
                os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_test_x')
            if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_test_y'):
                os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_'+str(self.model_phase)+'_test_y')
            if not os.path.exists(self.DUMP_DIR+'/csv'):
                os.mkdir(self.DUMP_DIR+'/csv')
        
        if self.node_type == 'pin2node_Lopera':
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
        node_encoder = NodeEncoder_pin2node(emb_dim=self.nodeEmbeddingDim)
        gnn_node = EGAT_node_pin2node(node_encoder=node_encoder,node_enc_out_dim=self.nodeEmbeddingDim, edge_feat_num=self.edge_feat_num)
        model = GNN_EGAT(node_encoder=node_encoder,gnn_node=gnn_node,n_class=num_classes,edge_dim=self.edge_feat_num)

        return model

    def train(self,model,device,dataloader,optimizer,loss_fn,num_classes,phase):
        epochLoss_x = 0
        epochLoss_y = 0
        if phase == 'train':
            model.train()

            for batch in tqdm(dataloader, desc="Iteration",file=sys.stdout):
                batch = batch.to(device)
                # print(batch.shape)
                # print(batch.edge_index.max())
                lbl_x = batch.target.reshape(-1, num_classes)
                lbl_y = batch.edge_label
                optimizer.zero_grad()
                pred_x, pred_y = model(batch)
                
                loss_x = loss_fn(pred_x,lbl_x)
                loss_y = loss_fn(pred_y,lbl_y)
                epochLoss_x += loss_x.detach().item()
                epochLoss_y += loss_y.detach().item()
                loss = loss_x + loss_y
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        else:
            model.eval()
            with torch.no_grad():
                for batch in tqdm(dataloader, desc="Iteration",file=sys.stdout):
                    batch = batch.to(device)
                    # print(batch.shape)
                    # print(batch.edge_index.max())
                    lbl_x = batch.target.reshape(-1, num_classes)
                    lbl_y = batch.edge_label
                    optimizer.zero_grad()
                    pred_x, pred_y = model(batch)
                    
                    loss_x = loss_fn(pred_x,lbl_x)
                    loss_y = loss_fn(pred_y,lbl_y)
                    epochLoss_x += loss_x.detach().item()
                    epochLoss_y += loss_y.detach().item()
                    loss = loss_x + loss_y
                    
                    optimizer.zero_grad()
            
        return epochLoss_x,epochLoss_y

    def test(self,model, device, dataloader, loss_fn, num_classes,meanDict,stdDict):
        model.eval()
        actualNorm_x=[]
        predictionNorm_x=[]
        actualDenorm_x=[]
        predictionDenorm_x=[]
        
        actualNorm_y=[]
        predictionNorm_y=[]
        desnameList = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Iteration",file=sys.stdout):
                batch = batch.to(device)
                pred_x, pred_y = model(batch)
                lbl_x = batch.target.reshape(-1, num_classes)
                lbl_y = batch.edge_label
                lbl_x.desname = batch.desname
                pred_x.desname = batch.desname
                
                actualNorm_x.append(lbl_x.detach().cpu())
                predictionNorm_x.append(pred_x.detach().cpu())
                actualDenorm_x.append(denormalizeTargets_EGAT(lbl_x.detach().cpu(),batch.desname,meanDict,stdDict))
                predictionDenorm_x.append(denormalizeTargets_EGAT(pred_x.detach().cpu(),batch.desname,meanDict,stdDict))
                
                actualNorm_y.append(lbl_y.detach().cpu())
                predictionNorm_y.append(pred_y.detach().cpu())
                desnameList += batch.desname
                # mseVal = loss_fn(pred, lbl)
                # testLoss += mseVal
        
        # Get Graph Stats
        actualNorm_x=torch.stack(actualNorm_x,dim=0)
        predictionNorm_x=torch.stack(predictionNorm_x,dim=0)
        actualDenorm_x=torch.stack(actualDenorm_x,dim=0)
        predictionDenorm_x=torch.stack(predictionDenorm_x,dim=0)
        
        actualNorm_x = actualNorm_x.reshape(-1, num_classes)
        predictionNorm_x = predictionNorm_x.reshape(-1, num_classes)
        actualDenorm_x = actualDenorm_x.reshape(-1, num_classes)
        predictionDenorm_x = predictionDenorm_x.reshape(-1, num_classes)
        
        test_loss_x = loss_fn(predictionNorm_x, actualNorm_x).item()
        absPctErr_x = torch.abs((actualDenorm_x-predictionDenorm_x)/actualDenorm_x)
        mapeScore_x = torch.mean(absPctErr_x)
        maxapeScore_x = absPctErr_x.max()
        r2_x = r2_score(actualDenorm_x,predictionDenorm_x,multioutput='raw_values')
        
        # Get Edge Stats
        # absPctErr_y = [(a - b)/a for a,b in zip(actualNorm_y,predictionNorm_y)]
        # absPctErr_y = torch.cat(absPctErr_y)
        # absPctErr_y = torch.abs((actualNorm_y-predictionNorm_y)/actualNorm_y)
        epsilon = 1e-8          # Avoid dividing 0 in APE
        absPctErr_y = torch.abs(torch.cat([(a - b)/(a + epsilon) for a,b in zip(actualNorm_y,predictionNorm_y)]))
        # Filter out Nan and Inf
        mask = torch.isfinite(absPctErr_y).all(dim=1)
        absPctErr_y = absPctErr_y[mask]
        mapeScore_y = torch.mean(absPctErr_y)
        maxapeScore_y = absPctErr_y.max()

        actualNorm_y=torch.cat(actualNorm_y,dim=0)
        predictionNorm_y=torch.cat(predictionNorm_y,dim=0)
        test_loss_y = loss_fn(predictionNorm_y, actualNorm_y).item()
        r2_y = r2_score(actualNorm_y,predictionNorm_y,multioutput='raw_values')
        
        return test_loss_x,test_loss_y,desnameList,actualDenorm_x,predictionDenorm_x,mapeScore_x.detach().cpu().numpy(),maxapeScore_x.detach().cpu().numpy(),absPctErr_x.detach().cpu(),actualNorm_y,predictionNorm_y,mapeScore_y.detach().cpu().numpy(),maxapeScore_y.detach().cpu().numpy(),absPctErr_y.detach().cpu(),r2_x,r2_y

    def trainModel(self):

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
            valid_curve_x,valid_curve_y,train_loss_x,train_loss_y = [],[],[],[]

            for ep in range(1, self.num_epochs + 1):
                print("\nEpoch [{}/{}]".format(ep, self.num_epochs))
                print("\nTraining..")
                trainLoss_x , trainLoss_y = self.train(model, device, train_dl, optimizer, loss_fn, num_classes, 'train')

                print("\nEvaluation..")
                validLoss_x, validLoss_y = self.train(model, device, train_dl,optimizer, loss_fn, num_classes, 'test')
                scheduler.step(validLoss_x+validLoss_y)
                print({'Train loss': trainLoss_x + trainLoss_y,'Validation loss': validLoss_x + validLoss_y})
                valid_sum_list = [x + y for x, y in zip(valid_curve_x, valid_curve_y)]

                if len(valid_curve_x) == 0 or min(valid_sum_list) > validLoss_x+validLoss_y:
                    # triggertimes += 1
                    # print('Trigger Times:', triggertimes)
                    # if triggertimes >= patience:
                    #     print('Early Stopping Triggered!')
                    torch.save(model.state_dict(), os.path.join(self.DUMP_DIR,'Model', '{}-epoch-{}-val_loss_graph-{:.3f}-val_loss_edge-{:.3f}.pt'.format(self.dataset, ep, validLoss_x,validLoss_y)))
                    # epochs_stop = t+1
                    # valid_loss_stop = validLoss
                    # train_loss_stop = trainLoss
                    validLoss_x_end = validLoss_x
                    validLoss_y_end = validLoss_y
                    trainLoss_x_end = trainLoss_x
                    trainLoss_y_end = trainLoss_y
                    Epoch_end = ep
                # elif ep == self.num_epochs :
                #     torch.save(model.state_dict(), os.path.join(self.DUMP_DIR, 'gcn-epoch-{}-val_loss-{:.3f}.pt'.format(ep, validLoss)))
                #     Epoch_end = ep
                valid_curve_x.append(validLoss_x)
                valid_curve_y.append(validLoss_y)
                train_loss_x.append(trainLoss_x)
                train_loss_y.append(trainLoss_y)
        if self.model_phase == 'evaluate':
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',self.args.load_former_model)))
        else:
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model','{}-epoch-{}-val_loss_graph-{:.3f}-val_loss_edge-{:.3f}.pt'.format(self.dataset, Epoch_end, validLoss_x_end,validLoss_y_end))))
        train_test_loss_x, train_test_loss_y, train_desnameList, train_actualDenorm_x, train_predictionDenorm_x, train_mapeScore_x, train_maxapeScore_x, train_absPctErr_x, train_actualNorm_y, train_predictionNorm_y,train_mapeScore_y,train_maxapeScore_y,train_absPctErr_y, train_r2_x, train_r2_y = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
        test_loss_x, test_loss_y, desnameList, actualDenorm_x, predictionDenorm_x, mapeScore_x, maxapeScore_x, absPctErr_x, actualNorm_y, predictionNorm_y,mapeScore_y,maxapeScore_y,absPctErr_y, r2_x, r2_y = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)
        
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            print("\nTrain Test loss.. :"+str(trainLoss_x_end+trainLoss_y_end))
        print("\nTest loss.. :"+str(test_loss_x+test_loss_y))
        
        # Save Statistics
        # Stats (Graph)
        dictionary = {}
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            dictionary['Epochs'] = Epoch_end
        
        dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.dataset][1])))
        
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            dictionary['Train loss end Graph'] = trainLoss_x_end
            dictionary['Validation loss end Graph'] = validLoss_x_end
        else:
            dictionary['Train loss end graph'] = train_test_loss_x
        
        dictionary['Test loss end Graph'] = test_loss_x
        
        dictionary = save_stats(dictionary,train_absPctErr_x,train_desnameList,train_actualDenorm_x, train_predictionDenorm_x,'Train','Graph')
        dictionary = save_stats(dictionary,absPctErr_x,desnameList,actualDenorm_x, predictionDenorm_x,'Test','Graph')
        
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph'+str(self.model_phase)+'_Statistics.csv',index=True)
        
        # Stats (Edge)
        dictionary = {}
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            dictionary['Epochs'] = Epoch_end
        
        dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.dataset][1])))
        
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            dictionary['Train loss end Edge'] = trainLoss_y_end
            dictionary['Validation loss end Edge'] = validLoss_y_end
        else:
            dictionary['Train loss end edge'] = train_test_loss_y
        
        dictionary['Test loss end Edge'] = test_loss_y
        
        dictionary = save_stats(dictionary,train_absPctErr_y,train_desnameList,train_actualNorm_y, train_predictionNorm_y,'Train','Edge')
        dictionary = save_stats(dictionary,absPctErr_y,desnameList,actualNorm_y, predictionNorm_y,'Test','Edge')
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/'+'Edge_'+str(self.model_phase)+'_Statistics.csv')
        
        # self.save_stats(dictionary,train_mapeScore_x,train_maxapeScore_x,train_absPctErr_x,train_mapeScore_y,train_maxapeScore_y,train_r2_x,train_r2_y,
        #                 mapeScore_x,maxapeScore_x,absPctErr_x,mapeScore_y,maxapeScore_y,r2_x,r2_y,'Train')
        
        # Plot loss
        if self.model_phase == 'train' or self.model_phase == 'retrain':
            plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve_x))],valid_curve_x,
                        Epoch_end,validLoss_x_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end",
                        'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(0,Epoch_end,validLoss_x_end,test_loss_x,mapeScore_x))
            plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve_y))],valid_curve_y,
                        Epoch_end,validLoss_y_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end",
                        'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(0,Epoch_end,validLoss_y_end,test_loss_y,mapeScore_y))
            plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss_x))],train_loss_x,
                        Epoch_end,trainLoss_x_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end",
                        'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(0,Epoch_end,trainLoss_x_end,test_loss_x,mapeScore_x))
            plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss_y))],train_loss_y,
                        Epoch_end,trainLoss_y_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end",
                        'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(0,Epoch_end,trainLoss_y_end,test_loss_y,mapeScore_y))
            
        # Evaluate on train data
        doScatterPlot(train_desnameList,train_actualDenorm_x,train_predictionDenorm_x,self.DUMP_DIR,str(self.model_phase)+'_train_x',0)
        doScatterPlot_Edge(train_actualNorm_y,train_predictionNorm_y,self.DUMP_DIR,str(self.model_phase)+'_train_y',0)
        
        # Evaluate on test data
        doScatterPlot(desnameList,actualDenorm_x,predictionDenorm_x,self.DUMP_DIR,str(self.model_phase)+'_test_x',0)
        doScatterPlot_Edge(actualNorm_y,predictionNorm_y,self.DUMP_DIR,str(self.model_phase)+'_test_y',0)
        

    def trainModel_CV(self):
        # Setup device
        device = "cuda" if torch.cuda.is_available() else "cpu"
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
            # crossvalIter = ShuffleSplit(n_splits=self.args.num_splits, test_size=383/384, random_state=self.args.random_seed)
            crossvalIter = ShuffleSplit(n_splits=self.args.num_splits, test_size=380/960)
            y = None
        elif self.args.crossvalidation == 'SK':
            crossvalIter = StratifiedKFold(n_splits = self.args.num_splits)
            # y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            y = np.zeros(datalength,dtype=np.int8)

        torch.manual_seed(self.args.random_seed)
        # load_model_list = [
        #     'cv_1_0-epoch-67-val_loss_graph-36.055-val_loss_edge-2.213.pt','cv_1_1-epoch-93-val_loss_graph-135.559-val_loss_edge-1.145.pt','cv_1_2-epoch-72-val_loss_graph-37.653-val_loss_edge-2.592.pt','cv_1_3-epoch-28-val_loss_graph-132.975-val_loss_edge-1.148.pt','cv_1_4-epoch-82-val_loss_graph-30.691-val_loss_edge-2.519.pt','cv_1_5-epoch-56-val_loss_graph-45.078-val_loss_edge-1.974.pt','cv_1_6-epoch-67-val_loss_graph-43.192-val_loss_edge-2.167.pt','cv_1_7-epoch-100-val_loss_graph-145.048-val_loss_edge-1.262.pt'
        # ]
        load_model_list,details = pick_highest_epoch_per_split(os.path.join(self.DUMP_DIR,'Model'))
        print("Selected per-split checkpoints:")
        print(load_model_list)
        for s in sorted(details):
            b = details[s]
            print(f"split {s}: epoch={b['epoch']} -> {os.path.basename(b['file'])}")
            
        split = list(crossvalIter.split(crossvalDS)) 
        # split = list(crossvalIter.split(crossvalDS,y)) 
        # data_lengths = { 'train':len(split[0][0]), 'valid':len(split[0][1]) }
        data_lengths = { 'train':len(split[0]), 'valid':len(split[1]) }
        print(f"Data split: training {data_lengths['train']} valid {data_lengths['valid']}")
        
        start_split = 20

        for split, (trainID,testID) in enumerate(crossvalIter.split(crossvalDS,y)):
            if split < start_split:
                continue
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
                os.rename(self.DUMP_DIR+'/csv/'+self.save_model_name + '_train_' + str(split)+'.csv', self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv')
                os.rename(self.DUMP_DIR+'/csv/'+self.save_model_name + '_test_' + str(split)+'.csv', self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv')
            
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
                valid_curve_x,valid_curve_y= [],[]
                train_loss_x,train_loss_y = [],[]
                validLoss_x_end,validLoss_y_end = 0,0
                trainLoss_x_end,trainLoss_y_end = 0,0
                Epoch_end = 0


                for ep in range(1, self.num_epochs + 1):
                    print("\nEpoch [{}/{}]".format(ep, self.num_epochs))
                    print("\nTraining..")
                    trainLoss_x , trainLoss_y = self.train(model, device, train_dl, optimizer, loss_fn, num_classes, 'train')

                    print("\nEvaluation..")
                    validLoss_x, validLoss_y = self.train(model, device, train_dl,optimizer, loss_fn, num_classes, 'test')
                    scheduler.step(validLoss_x+validLoss_y)
                    print({'Train loss': trainLoss_x + trainLoss_y,'Validation loss': validLoss_x + validLoss_y})
                    
                    valid_sum_list = [x + y for x, y in zip(valid_curve_x, valid_curve_y)]

                    if len(valid_curve_x) == 0 or min(valid_sum_list) > validLoss_x+validLoss_y:
                        # triggertimes += 1
                        # print('Trigger Times:', triggertimes)
                        # if triggertimes >= patience:
                        #     print('Early Stopping Triggered!')
                        torch.save(model.state_dict(), os.path.join(self.DUMP_DIR,'Model', '{}_{}-epoch-{}-val_loss_graph-{:.3f}-val_loss_edge-{:.3f}.pt'.format(self.dataset, str(split), ep, validLoss_x,validLoss_y)))
                        validLoss_x_end = validLoss_x
                        validLoss_y_end = validLoss_y
                        trainLoss_x_end = trainLoss_x
                        trainLoss_y_end = trainLoss_y
                        Epoch_end = ep
                    valid_curve_x.append(validLoss_x)
                    valid_curve_y.append(validLoss_y)
                    train_loss_x.append(trainLoss_x)
                    train_loss_y.append(trainLoss_y)
                
            # Load model for Test
            if self.model_phase == 'evaluate':
                model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',load_model_list[int(split)]),weights_only=False))
            else:
                model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model','{}_{}-epoch-{}-val_loss_graph-{:.3f}-val_loss_edge-{:.3f}.pt'.format(self.dataset, str(split), Epoch_end, validLoss_x_end,validLoss_y_end))))
            train_test_loss_x, train_test_loss_y, train_desnameList, train_actualDenorm_x, train_predictionDenorm_x, train_mapeScore_x, train_maxapeScore_x, train_absPctErr_x, train_actualNorm_y, train_predictionNorm_y,train_mapeScore_y,train_maxapeScore_y,train_absPctErr_y, train_r2_x, train_r2_y = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
            test_loss_x, test_loss_y, desnameList, actualDenorm_x, predictionDenorm_x, mapeScore_x, maxapeScore_x, absPctErr_x, actualNorm_y, predictionNorm_y,mapeScore_y,maxapeScore_y,absPctErr_y, r2_x, r2_y = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)

            if self.model_phase == 'train' or self.model_phase == 'retrain':
                print(f"Split {split} TL/VL {(trainLoss_x+trainLoss_y)/(validLoss_x+validLoss_y):.4e} Test loss: log nMSE {test_loss_x+test_loss_y:>4f} dnMAPE Graph {mapeScore_x:>8f} dnMaxAPE Graph {maxapeScore_x:>8f} MAPE Edge {mapeScore_y:>8f} MaxAPE Edge {maxapeScore_y:>8f}")
            else:
                print(f"Split {split} Test loss: log nMSE {test_loss_x+test_loss_y:>4f} dnMAPE Graph {mapeScore_x:>8f} dnMaxAPE Graph {maxapeScore_x:>8f} MAPE Edge {mapeScore_y:>8f} MaxAPE Edge {maxapeScore_y:>8f}")

            # Plot Histogram for Graph
            # train_minapeScore = train_absPctErr_x.min()
            train_ape05Conf,train_pct1 = confidencePercentile(train_absPctErr_x,0.05,num_classes)
            train_ape95Conf,train_pct2 = confidencePercentile(train_absPctErr_x,0.95,num_classes)
            plotHistogram(train_absPctErr_x.numpy(),train_absPctErr_x.min(),train_maxapeScore_x,train_ape05Conf,train_ape95Conf,self.DUMP_DIR,split,num_classes,str(self.model_phase)+"_train_x")
            
            # minapeScore = absPctErr_x.min()
            ape05Conf,pct1 = confidencePercentile(absPctErr_x,0.05,num_classes)
            ape95Conf,pct2 = confidencePercentile(absPctErr_x,0.95,num_classes)
            plotHistogram(absPctErr_x.numpy(),absPctErr_x.min(),maxapeScore_x,ape05Conf,ape95Conf,self.DUMP_DIR,split,num_classes,str(self.model_phase)+"_test_x")
            
            # Plot Histogram for Edge
            # train_minapeScore = train_absPctErr_y.min()
            # train_ape05Conf,train_pct1 = confidencePercentile_Edge(train_absPctErr_y,0.05)
            # train_ape95Conf,train_pct2 = confidencePercentile_Edge(train_absPctErr_y,0.95)
            # plotHistogram_Edge(train_absPctErr_y.numpy(),train_minapeScore,train_maxapeScore_x,train_ape05Conf,train_ape95Conf,self.DUMP_DIR,split,str(self.model_phase)+"_train_y")
            
            # minapeScore = absPctErr_y.min()
            # ape05Conf,pct1 = confidencePercentile_Edge(absPctErr_y,0.05)
            # ape95Conf,pct2 = confidencePercentile_Edge(absPctErr_y,0.95)
            # plotHistogram_Edge(absPctErr_y.numpy(),minapeScore,maxapeScore_x,ape05Conf,ape95Conf,self.DUMP_DIR,split,str(self.model_phase)+"_test_y")
            
            # Save Statistics
            # Stats (Graph)
            dictionary = {}
            
            if self.model_phase == 'train' or self.model_phase == 'retrain':
                dictionary['Epochs'] = Epoch_end
            
            dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv')))
            dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv')))

            if self.model_phase == 'train' or self.model_phase == 'retrain':
                dictionary['Train loss end Graph'] = trainLoss_x_end
                dictionary['Validation loss end Graph'] = validLoss_x_end
            else:
                dictionary['Train loss end Graph'] = train_test_loss_x
            
            dictionary['Test loss end Graph'] = test_loss_x
            
            dictionary = save_stats(dictionary,train_absPctErr_x,train_desnameList,train_actualDenorm_x, train_predictionDenorm_x,'Train','Graph')
            dictionary = save_stats(dictionary,absPctErr_x,desnameList,actualDenorm_x, predictionDenorm_x,'Test','Graph')
            
            dataframe = pd.DataFrame(dictionary,index=[int(split)]) 
            graph_file_exists = os.path.isfile(os.path.join(self.DUMP_DIR+'/Statistics/Graph_'+str(self.model_phase)+'_Statistics.csv'))
            if graph_file_exists:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph_'+str(self.model_phase)+'_Statistics.csv',mode='a',header=False,index=True)
            else:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph_'+str(self.model_phase)+'_Statistics.csv',index=True)
            
            # Stats (Edge)
            dictionary = {}
            if self.model_phase == 'train' or self.model_phase == 'retrain':
                dictionary['Epochs'] = Epoch_end
                
            dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv')))
            dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv')))

            if self.model_phase == 'train' or self.model_phase == 'retrain':
                dictionary['Train loss end Edge'] = trainLoss_y_end
                dictionary['Validation loss end Edge'] = validLoss_y_end
            else:
                dictionary['Train loss end Edge'] = train_test_loss_y
                
            dictionary['Test loss end Edge'] = test_loss_y
            
            dictionary = save_stats(dictionary,train_absPctErr_y,train_desnameList,train_actualNorm_y, train_predictionNorm_y,'Train','Edge')
            dictionary = save_stats(dictionary,absPctErr_y,desnameList,actualNorm_y, predictionNorm_y,'Test','Edge')
            
            dataframe = pd.DataFrame(dictionary,index=[int(split)])
            
            edge_file_exists = os.path.isfile(os.path.join(self.DUMP_DIR+'/Statistics/Edge_'+str(self.model_phase)+'_Statistics.csv'))
            if edge_file_exists:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Edge_'+str(self.model_phase)+'_Statistics.csv',mode='a',header=False,index=True)
            else:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Edge_'+str(self.model_phase)+'_Statistics.csv',index=True)           
            
            # Plot loss
            if self.model_phase == 'train' or self.model_phase == 'retrain':
                plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve_x))],valid_curve_x,
                            Epoch_end,validLoss_x_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end",
                        'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(split,Epoch_end,validLoss_x_end,test_loss_x,mapeScore_x))
                plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve_y))],valid_curve_y,
                            Epoch_end,validLoss_y_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end",
                            'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(split,Epoch_end,validLoss_y_end,test_loss_y,mapeScore_y))
                plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss_x))],train_loss_x,
                            Epoch_end,trainLoss_x_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end",
                            'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(split,Epoch_end,trainLoss_x_end,test_loss_x,mapeScore_x))
                plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss_y))],train_loss_y,
                            Epoch_end,trainLoss_y_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end",
                            'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(split,Epoch_end,trainLoss_y_end,test_loss_y,mapeScore_y))
                
            # Evaluate on train data
            doScatterPlot(train_desnameList,train_actualDenorm_x,train_predictionDenorm_x,self.DUMP_DIR,str(self.model_phase)+'_train_x',split)
            doScatterPlot_Edge(train_actualNorm_y,train_predictionNorm_y,self.DUMP_DIR,str(self.model_phase)+'_train_y',split)
            
            # Evaluate on test data
            doScatterPlot(desnameList,actualDenorm_x,predictionDenorm_x,self.DUMP_DIR,str(self.model_phase)+'_test_x',split)
            doScatterPlot_Edge(actualNorm_y,predictionNorm_y,self.DUMP_DIR,str(self.model_phase)+'_test_y',split)
            
            
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'_'+ self.args.model_type +'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_train_' + str(split)+'.csv')
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'_'+ self.args.model_type +'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_test_' + str(split)+'.csv')
        
            # torch.cuda.empty_cache()
        
        