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

class Base_EGAT_CV(object):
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
        if not os.path.exists(self.DUMP_DIR+'/Plot/Hist'):
            os.mkdir(self.DUMP_DIR+'/Plot/Hist')
        if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_train_x'):
            os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_train_x')
        if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_test_x'):
            os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_test_x')
        if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_train_y'):
            os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_train_y')
        if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_test_y'):
            os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_test_y')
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
        # Setup device
        device = "cuda:"+self.args.cuda_idx if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # Load data statistics
        targetStatsDict,meanDict,stdDict = self.load_stats()
        
        # Setup 
        num_classes = 12
        
        # Load overall dataset
        crossvalDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][0])
        # crossvalDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,numGatesAndLPStats,meanDict,self.targets)])
        
        csvdata = pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][0]))
        datalength = len(csvdata)
        if self.args.crossvalidation == 'CV':
            crossvalIter = ShuffleSplit(n_splits=self.args.num_splits, test_size=380/960, random_state=self.args.random_seed)
            y = None
        elif self.args.crossvalidation == 'SK':
            crossvalIter = StratifiedKFold(n_splits = self.args.num_splits)
            # y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            y = np.zeros(datalength,dtype=np.int8)

        torch.manual_seed(self.args.random_seed)

        split = list(crossvalIter.split(crossvalDS,y)) 
        data_lengths = { 'train':len(split[0][0]), 'valid':len(split[0][1]) }
        print(f"Data split: training {data_lengths['train']} valid {data_lengths['valid']}")
        
        for split, (trainID,testID) in enumerate(crossvalIter.split(crossvalDS,y)):
            traindict = {}
            testdict = {}
            train_data = []
            test_data = []
            # Make csv from index of split
            for i in trainID:
                train_data.append(csvdata['fileName'][i])
            for i in testID:
                test_data.append(csvdata['fileName'][i])
            
            traindict['fileName'] = train_data
            testdict['fileName'] = test_data
            
            trainframe = pd.DataFrame(traindict) 
            trainframe.to_csv(self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'.csv')
            
            testframe = pd.DataFrame(testdict) 
            testframe.to_csv(self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'.csv')
            
            # Load train and test datasets
            trainSS = NetlistGraphDataset(root=self.DATA_DIR,filePath=self.save_model_name + '_train_' + str(split)+'.csv')
            testSS = NetlistGraphDataset(root=self.DATA_DIR,filePath=self.save_model_name + '_test_' + str(split)+'.csv')
            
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
            model = self.define_model(num_classes,device)
            optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
            scheduler = ReduceLROnPlateau(optimizer, 'min')
            loss_fn = torch.nn.MSELoss()
            
            # Load the model
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',self.args.load_former_model)))
            for param in model.gnn_node.parameters():
                param.requires_grad = False   
            model = model.to(device)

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
                
                if len(valid_curve_x) == 0 or min(valid_curve_x+valid_curve_y) > validLoss_x+validLoss_y:
                    # triggertimes += 1
                    # print('Trigger Times:', triggertimes)
                    # if triggertimes >= patience:
                    #     print('Early Stopping Triggered!')
                    torch.save(model.state_dict(), os.path.join(self.DUMP_DIR,'Model', '{}_{}-epoch-{}-val_loss_graph-{:.3f}-val_loss_edge-{:.3f}.pt'.format(self.args.dataset, str(split), ep, validLoss_x,validLoss_y)))
                    validLoss_x_end = validLoss_x
                    validLoss_y_end = validLoss_y
                    trainLoss_x_end = trainLoss_x
                    trainLoss_y_end = trainLoss_y
                    Epoch_end = ep
                valid_curve_x.append(validLoss_x)
                valid_curve_y.append(validLoss_y)
                train_loss_x.append(trainLoss_x)
                train_loss_y.append(trainLoss_y)
            
            
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model','{}_{}-epoch-{}-val_loss_graph-{:.3f}-val_loss_edge-{:.3f}.pt'.format(self.args.dataset, str(split), Epoch_end, validLoss_x_end,validLoss_y_end))))
            train_test_loss_x, train_test_loss_y, train_desnameList, train_actualDenorm_x, train_predictionDenorm_x, train_mapeScore_x, train_maxapeScore_x, train_absPctErr_x, train_actualNorm_y, train_predictionNorm_y,train_mapeScore_y,train_maxapeScore_y,train_absPctErr_y, train_r2_x, train_r2_y = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
            test_loss_x, test_loss_y, desnameList, actualDenorm_x, predictionDenorm_x, mapeScore_x, maxapeScore_x, absPctErr_x, actualNorm_y, predictionNorm_y,mapeScore_y,maxapeScore_y,absPctErr_y, r2_x, r2_y = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)
        
            # test_loss, mapeScore, maxapeScore, absPctErr = self.test(model, device, test_dl,loss_fn,num_classes,meanDict,stdDict)
            print(f"Split {split} TL/VL {(trainLoss_x+trainLoss_y)/(validLoss_x+validLoss_y):.4e} Test loss: log nMSE {test_loss_x+test_loss_y:>4f} dnMAPE Graph {mapeScore_x:>8f} dnMaxAPE Graph {maxapeScore_x:>8f} MAPE Edge {mapeScore_y:>8f} MaxAPE Edge {maxapeScore_y:>8f}")
            
            # Plot Histogram for Graph
            train_minapeScore = train_absPctErr_x.min()
            train_ape05Conf,train_pct1 = confidencePercentile(train_absPctErr_x,0.05,num_classes)
            train_ape95Conf,train_pct2 = confidencePercentile(train_absPctErr_x,0.95,num_classes)
            plotHistogram(train_absPctErr_x.numpy(),train_minapeScore,train_maxapeScore_x,train_ape05Conf,train_ape95Conf,self.DUMP_DIR,split,num_classes,"retrain_train_x")
            
            minapeScore = absPctErr_x.min()
            ape05Conf,pct1 = confidencePercentile(absPctErr_x,0.05,num_classes)
            ape95Conf,pct2 = confidencePercentile(absPctErr_x,0.95,num_classes)
            plotHistogram(absPctErr_x.numpy(),minapeScore,maxapeScore_x,ape05Conf,ape95Conf,self.DUMP_DIR,split,num_classes,"retrain_test_x")
            
            # Plot Histogram for Edge
            train_minapeScore = train_absPctErr_y.min()
            train_ape05Conf,train_pct1 = confidencePercentile(train_absPctErr_y,0.05,num_classes)
            train_ape95Conf,train_pct2 = confidencePercentile(train_absPctErr_y,0.95,num_classes)
            plotHistogram(train_absPctErr_y.numpy(),train_minapeScore,train_maxapeScore_x,train_ape05Conf,train_ape95Conf,self.DUMP_DIR,split,num_classes,"retrain_train_y")
            
            minapeScore = absPctErr_y.min()
            ape05Conf,pct1 = confidencePercentile(absPctErr_y,0.05,num_classes)
            ape95Conf,pct2 = confidencePercentile(absPctErr_y,0.95,num_classes)
            plotHistogram(absPctErr_y.numpy(),minapeScore,maxapeScore_x,ape05Conf,ape95Conf,self.DUMP_DIR,split,num_classes,"retrain_test_y")
            
            # Save Statistics
            # Stats (Graph)
            dictionary = {}
            dictionary['Epochs'] = Epoch_end
            dictionary['Train samples'] = len(train_data)
            dictionary['Test samples'] = len(test_data)
            dictionary['Train loss end Graph'] = trainLoss_x_end
            dictionary['Validation loss end Graph'] = validLoss_x_end
            dictionary['Test loss end Graph'] = test_loss_x
            
            dictionary = save_stats(self.DUMP_DIR,dictionary,train_mapeScore_x,train_maxapeScore_x,train_absPctErr_x,train_r2_x,'Train','Graph')
            dictionary = save_stats(self.DUMP_DIR,dictionary,mapeScore_x,maxapeScore_x,absPctErr_x,r2_x,'Test','Graph')
            
            dataframe = pd.DataFrame(dictionary,index=[int(split)]) 
            graph_file_exists = os.path.isfile(os.path.join(self.DUMP_DIR+'/Statistics/Graph_Statistics.csv'))
            if graph_file_exists:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph_Statistics.csv',mode='a',header=False,index=True)
            else:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph_Statistics.csv',index=True)
            
            # Stats (Edge)
            dictionary = {}
            dictionary['Epochs'] = Epoch_end
            dictionary['Train samples'] = len(train_data)
            dictionary['Test samples'] = len(test_data)
            dictionary['Train loss end Edge'] = trainLoss_y_end
            dictionary['Validation loss end Edge'] = validLoss_y_end
            dictionary['Test loss end Edge'] = test_loss_y
            
            dictionary = save_stats(self.DUMP_DIR,dictionary,train_mapeScore_y,train_maxapeScore_y,train_absPctErr_y,train_r2_y,'Train','Edge')
            dictionary = save_stats(self.DUMP_DIR,dictionary,mapeScore_y,maxapeScore_y,absPctErr_y,r2_y,'Test','Edge')
            
            dataframe = pd.DataFrame(dictionary,index=[int(split)])
            
            edge_file_exists = os.path.isfile(os.path.join(self.DUMP_DIR+'/Statistics/Edge_Statistics.csv'))
            if edge_file_exists:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Edge_Statistics.csv',mode='a',header=False,index=True)
            else:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Edge_Statistics.csv',index=True)           
            
            # Plot loss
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
            doScatterPlot(train_desnameList,train_actualDenorm_x,train_predictionDenorm_x,self.DUMP_DIR,"retrain_train_x",split)
            doScatterPlot(train_desnameList,train_actualNorm_y,train_predictionNorm_y,self.DUMP_DIR,"retrain_train_y",split)
            
            # Evaluate on test data
            doScatterPlot(desnameList,actualDenorm_x,predictionDenorm_x,self.DUMP_DIR,"retrain_test_x",split)
            doScatterPlot(desnameList,actualNorm_y,predictionNorm_y,self.DUMP_DIR,"retrain_test_y",split)
            
            
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_train_' + str(split)+'.csv')
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_test_' + str(split)+'.csv')
        
        # train_meanMAPE_x = np.mean(train_mapeScore_end_x)
        # train_stdMAPE_x = np.std(train_mapeScore_end_x)
        # meanMAPE_x=np.mean(mapeScore_end_x)
        # stdMAPE_x=np.std(mapeScore_end_x)
        
        # train_meanMAPE_y = np.mean(train_mapeScore_end_y)
        # train_stdMAPE_y = np.std(train_mapeScore_end_y)
        # meanMAPE_y=np.mean(mapeScore_end_y)
        # stdMAPE_y=np.std(mapeScore_end_y)
        
        # print(f'For Train Dataset')
        # print(f'Overall Graph dnMAPE mean {train_meanMAPE_x:>8f} std {train_stdMAPE_x:>8f}')
        # print(f'2-sigma (95.4%) Confidence interval: {train_meanMAPE_x-2*train_stdMAPE_x:>8f} ~ {train_meanMAPE_x+2*train_stdMAPE_x:>8f}')
        
        # print(f'For Test Dataset')
        # print(f'Overall Graph dnMAPE mean {meanMAPE_x:>8f} std {stdMAPE_x:>8f}')
        # print(f'2-sigma (95.4%) Confidence interval: {meanMAPE_x-2*stdMAPE_x:>8f} ~ {meanMAPE_x+2*stdMAPE_x:>8f}')
        # if len(train_loss_end_x)>0:
        #     meanTLVLR=np.mean(np.array(train_loss_end_x)/np.array(valid_loss_end_x))
        #     print(f"Overall Graph mean TL/VL {meanTLVLR:.4e}")
            
        # print(f'For Train Dataset')
        # print(f'Overall Edge dnMAPE mean {train_meanMAPE_y:>8f} std {train_stdMAPE_y:>8f}')
        # print(f'2-sigma (95.4%) Confidence interval: {train_meanMAPE_y-2*train_stdMAPE_y:>8f} ~ {train_meanMAPE_y+2*train_stdMAPE_y:>8f}')
        
        # print(f'For Test Dataset')
        # print(f'Overall Edge dnMAPE mean {meanMAPE_y:>8f} std {stdMAPE_y:>8f}')
        # print(f'2-sigma (95.4%) Confidence interval: {meanMAPE_y-2*stdMAPE_y:>8f} ~ {meanMAPE_y+2*stdMAPE_y:>8f}')
        # if len(train_loss_end_y)>0:
        #     meanTLVLR=np.mean(np.array(train_loss_end_y)/np.array(valid_loss_end_y))
        #     print(f"Overall Edge mean TL/VL {meanTLVLR:.4e}")

        # Append mean row for Graph
        total_dict = pd.read_csv(os.path.join(self.DUMP_DIR+'/Statistics/Graph_Statistics.csv'),index=0)
        train_loss_graph = total_dict['Train loss end Graph'].mean()
        valid_loss_graph = total_dict['Validation loss end Graph'].mean()
        if len(train_loss_graph)>0:
            meanTLVLR=np.mean(np.array(train_loss_graph)/np.array(valid_loss_graph))
            print(f"Overall Graph mean TL/VL {meanTLVLR:.4e}")
        mean_row = total_dict.mean(numeric_only=True)
        mean_df = pd.DataFrame([mean_row])
        mean_df.index = ['mean']
        mean_df.to_csv(os.path.join(self.DUMP_DIR+'/Statistics/Graph_Statistics.csv'), mode='a', header=False)
        
        # Append mean row for Edge
        total_dict = pd.read_csv(os.path.join(self.DUMP_DIR+'/Statistics/Edge_Statistics.csv'),index=0)
        train_loss_edge = total_dict['Train loss end Edge'].mean()
        valid_loss_edge = total_dict['Validation loss end Edge'].mean()
        if len(train_loss_edge)>0:
            meanTLVLR=np.mean(np.array(train_loss_edge)/np.array(valid_loss_edge))
            print(f"Overall Edge mean TL/VL {meanTLVLR:.4e}")
        mean_row = total_dict.mean(numeric_only=True)
        mean_df = pd.DataFrame([mean_row])
        mean_df.index = ['mean']
        mean_df.to_csv(os.path.join(self.DUMP_DIR+'/Statistics/Edge_Statistics.csv'), mode='a', header=False)
        
        
        
        
        # total_dictionary['Epochs'] = epochs_end
        # total_dictionary['Train samples'] = train_samples_end
        # total_dictionary['Test samples'] = test_samples_end
        
        # total_dictionary['Train loss end Graph'] = train_loss_end_x
        # total_dictionary['Validation loss end Graph'] = valid_loss_end_x
        # total_dictionary['Test loss end Graph'] = test_loss_end_x
        
        # total_dictionary['Train loss end Edge'] = train_loss_end_y
        # total_dictionary['Validation loss end Edge'] = valid_loss_end_y
        # total_dictionary['Test loss end Edge'] = test_loss_end_y
        
        # save_stats_CV(total_dictionary,train_meanList_x,train_r2List_x,train_stdList_x,train_ape05ConfList_x,train_ape95ConfList_x,mode,target)
        
        # self.save_stats_CV(total_dictionary, train_meanList_x, train_stdList_x, train_ape05ConfList_x, train_ape95ConfList_x, train_r2List_x,
        #                                       meanList_x, stdList_x, ape05ConfList_x, ape95ConfList_x, r2List_x,'Graph')

        # self.save_stats_CV(total_dictionary, train_meanList_y, train_stdList_y, train_ape05ConfList_y, train_ape95ConfList_y, train_r2List_y,
        #                                       meanList_y, stdList_y, ape05ConfList_y, ape95ConfList_y, r2List_y,'Edge')
        # ##### EVALUATION ######
        # self.plotChart([i+1 for i in range(len(valid_curve))],valid_curve,Epoch_end,validLoss_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end","Validation loss")
        # self.plotChart([i+1 for i in range(len(train_loss))],train_loss,Epoch_end,trainLoss_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end","Training loss")
                
