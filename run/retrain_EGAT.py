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
    'pleak_1' : ["pleak_train1.csv","pleak_test1.csv"],
    'cv_1' : ['cv1.csv','cv1.csv']
}

class Base_EGAT(object):
    def __init__(self,args):
        self.args = args
        self.node_type = self.args.node_type
        
        self.DUMP_DIR = os.path.join('/home/dkoh2/Github/Preliminary/results/',self.node_type,self.args.model_type,self.args.dataset)
        self.save_model_name = 'Model_' + str(self.args.dataset) +'_'+self.args.model_type+'_'+self.node_type
        # Uncomment when testing regen slew pin2node data
        self.DATA_DIR = os.path.join('/home/dkoh2/Github/Preliminary/dataset/pyG_data/',self.node_type)
        
        if not os.path.exists(self.DUMP_DIR):
            os.mkdir(self.DUMP_DIR)
        if not os.path.exists(self.DUMP_DIR+'/Statistics'):
            os.mkdir(self.DUMP_DIR+'/Statistics')
        if not os.path.exists(self.DUMP_DIR+'/Model'):
            os.mkdir(self.DUMP_DIR+'/Model')
        if not os.path.exists(self.DUMP_DIR+'/Plot'):
            os.mkdir(self.DUMP_DIR+'/Plot')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_retrain_train_x'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_retrain_train_x')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_retrain_test_x'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_retrain_test_x')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_retrain_train_y'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_retrain_train_y')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_retrain_test_y'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_retrain_test_y')
        
        if self.node_type == 'pin2node_Lopera':
            pin_setting = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary','dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
            pin_setting=pin_setting.iloc[0].to_list()
            self.nodeEmbeddingDim = max(pin_setting)+1
            self.edge_feat_num = 2
        else:
            print("\nnode_type error")
            exit(0)
        
        # Get designs
        # design = [d for d in design_set if d == self.args.name_design]
        
        # Hyperparameters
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
    
    def define_model(self,num_classes,device):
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
        # testLoss = 0
        # actualNorm_x=torch.Tensor()
        # predictionNorm_x=torch.Tensor()
        # actualDenorm_x=torch.Tensor()
        # predictionDenorm_x=torch.Tensor()
        # r2_x=torch.Tensor()

        # actualNorm_y=torch.Tensor()
        # predictionNorm_y=torch.Tensor()
        # r2_y=torch.Tensor()
        actualNorm_x=[]
        predictionNorm_x=[]
        actualDenorm_x=[]
        predictionDenorm_x=[]
        # r2_x=torch.Tensor()
        
        actualNorm_y=[]
        predictionNorm_y=[]
        # r2_y=torch.Tensor()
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

        actualNorm_x=torch.stack(actualNorm_x,dim=0)
        predictionNorm_x=torch.stack(predictionNorm_x,dim=0)
        actualDenorm_x=torch.stack(actualDenorm_x,dim=0)
        predictionDenorm_x=torch.stack(predictionDenorm_x,dim=0)
        
        actualNorm_y=torch.cat(actualNorm_y,dim=0)
        predictionNorm_y=torch.cat(predictionNorm_y,dim=0)
                
        actualNorm_x = actualNorm_x.reshape(-1, num_classes)
        predictionNorm_x = predictionNorm_x.reshape(-1, num_classes)
        actualDenorm_x = actualDenorm_x.reshape(-1, num_classes)
        predictionDenorm_x = predictionDenorm_x.reshape(-1, num_classes)
        
        actualNorm_y=actualNorm_y.reshape(-1,self.edge_feat_num)
        predictionNorm_y = predictionNorm_y.reshape(-1,self.edge_feat_num)
        
        test_loss_x = loss_fn(predictionNorm_x, actualNorm_x).item()
        absPctErr_x = torch.abs((actualDenorm_x-predictionDenorm_x)/actualDenorm_x)
        mapeScore_x = torch.mean(absPctErr_x)
        maxapeScore_x = absPctErr_x.max()
        r2_x = r2_score(actualDenorm_x,predictionDenorm_x,multioutput='raw_values')
        
        test_loss_y = loss_fn(predictionNorm_y, actualNorm_y).item()
        absPctErr_y = torch.abs((actualNorm_y-predictionNorm_y)/actualNorm_y)
        mapeScore_y = torch.mean(absPctErr_y)
        maxapeScore_y = absPctErr_y.max()
        r2_y = r2_score(actualNorm_y,predictionNorm_y,multioutput='raw_values')
        
        # return test_loss_x,test_loss_y,desnameList,actualDenorm_x.detach().cpu(),predictionDenorm_x.detach().cpu(),mapeScore_x.detach().cpu().numpy(),maxapeScore_x.detach().cpu().numpy(),absPctErr_x.detach().cpu(),actualNorm_y.detach().cpu(),predictionNorm_y.detach().cpu(),mapeScore_y.detach().cpu().numpy(),maxapeScore_y.detach().cpu().numpy(),absPctErr_y.detach().cpu(),r2_x,r2_y
        return test_loss_x,test_loss_y,desnameList,actualDenorm_x,predictionDenorm_x,mapeScore_x.detach().cpu().numpy(),maxapeScore_x.detach().cpu().numpy(),absPctErr_x.detach().cpu(),actualNorm_y,predictionNorm_y,mapeScore_y.detach().cpu().numpy(),maxapeScore_y.detach().cpu().numpy(),absPctErr_y.detach().cpu(),r2_x,r2_y

    def trainModel(self):

        device = "cuda:"+self.args.cuda_idx if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # Load data statistics
        targetStatsDict,meanDict,stdDict = self.load_stats()
        
        # Load train and test datasets
        trainDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][0])
        testDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][1])
        trainDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
        testDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
        
        num_classes = 12

        # Define the model
        model = self.define_model(num_classes)
        optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, 'min',verbose=True)
        loss_fn = torch.nn.MSELoss()
        
        # Load the model
        model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',self.args.load_former_model)))
        for param in model.gnn_node.parameters():
            param.requires_grad = False   
        model = model.to(device)

        # Split the training data into training and validation dataset
        # training_validation_samples = [int(0.8*len(trainDS)),len(trainDS)-int(0.8*len(trainDS))]
        # train_DS,valid_DS = random_split(trainDS,training_validation_samples)

        # Initialize the dataloaders
        # valid_dl = DataLoader(valid_DS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        train_dl = DataLoader(trainDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        test_dl = DataLoader(testDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        
        # Monitor the loss parameters
        valid_curve_x = []
        valid_curve_y = []
        train_loss_x = []
        train_loss_y = []

        for ep in range(1, self.num_epochs + 1):
            print("\nEpoch [{}/{}]".format(ep, self.num_epochs))
            print("\nTraining..")
            trainLoss_x , trainLoss_y = self.train(model, device, train_dl, optimizer, loss_fn, num_classes, 'train')

            print("\nEvaluation..")
            validLoss_x, validLoss_y = self.train(model, device, train_dl,optimizer, loss_fn, num_classes, 'test')
            scheduler.step(validLoss_x+validLoss_y)
            print({'Train loss': trainLoss_x + trainLoss_y,'Validation loss': validLoss_x + validLoss_y})
            
            if len(valid_curve_x) == 0 or min(valid_curve_x+valid_curve_y) > validLoss_x+validLoss_y:
                # triggertimes += 1
                # print('Trigger Times:', triggertimes)
                # if triggertimes >= patience:
                #     print('Early Stopping Triggered!')
                torch.save(model.state_dict(), os.path.join(self.DUMP_DIR,'Model', '{}-epoch-{}-val_loss_graph-{:.3f}-val_loss_edge-{:.3f}.pt'.format(self.args.dataset, ep, validLoss_x,validLoss_y)))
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
        
        model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model','{}-epoch-{}-val_loss_graph-{:.3f}-val_loss_edge-{:.3f}.pt'.format(self.args.dataset, ep, validLoss_x,validLoss_y))))
        # best_val_epoch = np.argmax(np.array(valid_curve))
        train_test_loss_x, train_test_loss_y, train_desnameList, train_actualDenorm_x, train_predictionDenorm_x, train_mapeScore_x, train_maxapeScore_x, train_absPctErr_x, train_actualNorm_y, train_predictionNorm_y,train_mapeScore_y,train_maxapeScore_y,train_absPctErr_y, train_r2_x, train_r2_y = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
        test_loss_x, test_loss_y, desnameList, actualDenorm_x, predictionDenorm_x, mapeScore_x, maxapeScore_x, absPctErr_x, actualNorm_y, predictionNorm_y,mapeScore_y,maxapeScore_y,absPctErr_y, r2_x, r2_y = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)
        # test_loss_x, test_loss_y, desnameList, actualDenorm, predictionDenorm, mapeScore, maxapeScore, absPctErr, r2
        # test_loss = self.test(model, device, test_dl,loss_fn,num_classes)
        print("\nTrain Test loss.. :"+str(trainLoss_x_end+trainLoss_y_end))
        print("\nTest loss.. :"+str(test_loss_x+test_loss_y))
        
        # Save Statistics
        # Stats (Graph)
        dictionary = {}
        dictionary['Epochs'] = Epoch_end
        dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][1])))
        dictionary['Train loss end Graph'] = trainLoss_x_end
        dictionary['Validation loss end Graph'] = validLoss_x_end
        dictionary['Test loss end Graph'] = test_loss_x
        
        dictionary = save_stats(dictionary,train_mapeScore_x,train_maxapeScore_x,train_absPctErr_x,train_r2_x,'Train','Graph')
        dictionary = save_stats(dictionary,mapeScore_x,maxapeScore_x,absPctErr_x,r2_x,'Test','Graph')
        
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/'+'Graph_Statistics.csv')
        
        # Stats (Edge)
        dictionary = {}
        dictionary['Epochs'] = Epoch_end
        dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][1])))
        dictionary['Train loss end Edge'] = trainLoss_y_end
        dictionary['Validation loss end Edge'] = validLoss_y_end
        dictionary['Test loss end Edge'] = test_loss_y
        
        dictionary = save_stats(dictionary,train_mapeScore_y,train_maxapeScore_y,train_absPctErr_y,train_r2_y,'Train','Edge')
        dictionary = save_stats(dictionary,mapeScore_y,maxapeScore_y,absPctErr_y,r2_y,'Test','Edge')
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/'+'Edge_Statistics.csv')
        
        # self.save_stats(dictionary,train_mapeScore_x,train_maxapeScore_x,train_absPctErr_x,train_mapeScore_y,train_maxapeScore_y,train_r2_x,train_r2_y,
        #                 mapeScore_x,maxapeScore_x,absPctErr_x,mapeScore_y,maxapeScore_y,r2_x,r2_y,'Train')
        
        # Plot Chart
        plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve_x))],valid_curve_x,Epoch_end,validLoss_x_end,"# Epochs","Loss (log10 nMSE)",
                       "valid_loss","valid_loss_end",'{}-epoch-{}-val_loss-{:.3f}_Validation loss Graph'.format(self.args.dataset, Epoch_end, validLoss_x_end))
        plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve_y))],valid_curve_y,Epoch_end,validLoss_y_end,"# Epochs","Loss (log10 nMSE)",
                       "valid_loss","valid_loss_end",'{}-epoch-{}-val_loss-{:.3f}_Validation loss Edge'.format(self.args.dataset, Epoch_end, validLoss_y_end))
        plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss_x))],train_loss_x,Epoch_end,trainLoss_x_end,"# Epochs","Loss (log10 nMSE)",
                       "train_loss","train_loss_end",'{}-epoch-{}-val_loss-{:.3f}_Training loss Graph'.format(self.args.dataset, Epoch_end, trainLoss_x_end))
        plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss_y))],train_loss_y,Epoch_end,trainLoss_y_end,"# Epochs","Loss (log10 nMSE)",
                       "train_loss","train_loss_end",'{}-epoch-{}-val_loss-{:.3f}_Training loss Edge'.format(self.args.dataset, Epoch_end, trainLoss_y_end))

        # Evaluate on train and test data
        doScatterPlot(train_desnameList,train_actualDenorm_x,train_predictionDenorm_x,self.DUMP_DIR,"retrain_train_x",'0')
        doScatterPlot(train_desnameList,train_actualNorm_y,train_predictionNorm_y,self.DUMP_DIR,"retrain_train_y",'0')
        doScatterPlot(desnameList,actualDenorm_x,predictionDenorm_x,self.DUMP_DIR,"retrain_test_x",'0')
        doScatterPlot(desnameList,actualNorm_y,predictionNorm_y,self.DUMP_DIR,"retrain_test_y",'0')
        
    def evaluateModel(self):
        device = "cuda:"+self.args.cuda_idx if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # Load data statistics
        targetStatsDict,meanDict,stdDict = self.load_stats()
        
        # Load train and test datasets
        trainDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][0])
        testDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][1])
        trainDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
        testDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
        
        num_classes = 12

        # Define the model
        model = self.define_model(num_classes)
        model = model.to(device)
        # optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
        # scheduler = ReduceLROnPlateau(optimizer, 'min',verbose=True)
        loss_fn = torch.nn.MSELoss()
        model = model.to(device)
        
        # Load the model
        print("Loading the model...")
        model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',self.args.load_former_model), map_location=torch.device('cpu')))
        for param in model.parameters():
            param.requires_grad = False  
        
        train_dl = DataLoader(trainDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        test_dl = DataLoader(testDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        
        # best_val_epoch = np.argmax(np.array(valid_curve))
        train_test_loss_x, train_test_loss_y, train_desnameList, train_actualDenorm_x, train_predictionDenorm_x, train_mapeScore_x, train_maxapeScore_x, train_absPctErr_x, train_actualNorm_y, train_predictionNorm_y,train_mapeScore_y,train_maxapeScore_y,train_absPctErr_y, train_r2_x, train_r2_y = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
        test_loss_x, test_loss_y, desnameList, actualDenorm_x, predictionDenorm_x, mapeScore_x, maxapeScore_x, absPctErr_x, actualNorm_y, predictionNorm_y,mapeScore_y,maxapeScore_y,absPctErr_y, r2_x, r2_y = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)
        # test_loss_x, test_loss_y, desnameList, actualDenorm, predictionDenorm, mapeScore, maxapeScore, absPctErr, r2
        # test_loss = self.test(model, device, test_dl,loss_fn,num_classes)
        print("\nTrain Test loss.. :"+str(train_test_loss_x+train_test_loss_y))
        print("\nTest loss.. :"+str(test_loss_x+test_loss_y))
        
        # Save Statistics
        # Stats (Graph)
        dictionary = {}
        dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][1])))
        dictionary['Train loss end graph'] = train_test_loss_x
        dictionary['Test loss end graph'] = test_loss_x
        
        dictionary = save_stats(dictionary,train_mapeScore_x,train_maxapeScore_x,train_absPctErr_x,train_r2_x,'Train','Graph')
        dictionary = save_stats(dictionary,mapeScore_x,maxapeScore_x,absPctErr_x,r2_x,'Test','Graph')
        
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/'+'Graph_Statistics.csv')
        
        # Stats (Edge)
        dictionary = {}
        dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][1])))
        dictionary['Train loss end edge'] = train_test_loss_y
        dictionary['Test loss end edge'] = test_loss_y
        
        dictionary = save_stats(dictionary,train_mapeScore_y,train_maxapeScore_y,train_absPctErr_y,train_r2_y,'Train','Edge')
        dictionary = save_stats(dictionary,mapeScore_y,maxapeScore_y,absPctErr_y,r2_y,'Test','Edge')
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/'+'Edge_Statistics.csv')
        
        # Evaluate on train and test data
        doScatterPlot(train_desnameList,train_actualDenorm_x,train_predictionDenorm_x,self.DUMP_DIR,"retrain_train_x",'0')
        doScatterPlot(train_desnameList,train_actualNorm_y,train_predictionNorm_y,self.DUMP_DIR,"retrain_train_y",'0')
        doScatterPlot(desnameList,actualDenorm_x,predictionDenorm_x,self.DUMP_DIR,"retrain_test_x",'0')
        doScatterPlot(desnameList,actualNorm_y,predictionNorm_y,self.DUMP_DIR,"retrain_test_y",'0')