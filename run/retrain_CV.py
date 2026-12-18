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
# from Preliminary.utils.confidencePercentile import *

datasetDict =  {
    'Graph_Embed1' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'gate2node_1' : ["train_gate2node.csv","test_gate2node.csv"],
    'pin2node_1' : ["train_pin2node.csv","test_pin2node.csv"],
    'area_1' : ["area_train1.csv","area_test1.csv"],
    'cpath_1' : ["cpath_train1.csv","cpath_test1.csv"],
    'pleak_1' : ["pleak_train1.csv","pleak_test1.csv"]
}

class Retrain_CV(object):
    def __init__(self,args):
        self.args = args
        self.node_type = self.args.node_type
        
        self.LOAD_DIR = os.path.join('/home/dkoh2/Github/Preliminary/results/',self.node_type,self.args.model_type,self.args.dataset)
        self.DUMP_DIR = os.path.join('/home/dkoh2/Github/Preliminary/results/',self.node_type,self.args.model_type,self.args.dataset,self.args.retrain_dataset)
        self.save_model_name = 'Model_' + str(self.args.dataset)
        # Uncomment when testing regen slew pin2node data
        # self.DATA_DIR = os.path.join('/home/dkoh2/Github/Preliminary/dataset/pyG_data/',self.node_type)
        
        if not os.path.exists(self.DUMP_DIR):
            os.mkdir(self.DUMP_DIR)
        if not os.path.exists(self.DUMP_DIR+'/Statistics'):
            os.mkdir(self.DUMP_DIR+'/Statistics')
        if not os.path.exists(self.DUMP_DIR+'/Model'):
            os.mkdir(self.DUMP_DIR+'/Model')
        if not os.path.exists(self.DUMP_DIR+'/Plot'):
            os.mkdir(self.DUMP_DIR+'/Plot')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_retrain_train'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_retrain_train')
        if not os.path.exists(self.DUMP_DIR+'/Plot/scatterPlot_retrain_test'):
            os.mkdir(self.DUMP_DIR+'/Plot/scatterPlot_retrain_test')
        if not os.path.exists(self.DUMP_DIR+'/Plot/Hist'):
            os.mkdir(self.DUMP_DIR+'/Plot/Hist')
        if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_train'):
            os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_train')
        if not os.path.exists(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_test'):
            os.mkdir(self.DUMP_DIR+'/Plot/Hist/Hist_retrain_test')
        if not os.path.exists(self.DUMP_DIR+'/csv'):
            os.mkdir(self.DUMP_DIR+'/csv')
            
        if self.node_type == 'gate2node':
            self.nodeEmbeddingDim = 3
            self.DATA_DIR = os.path.join('/home/dkoh2/Github/Preliminary/dataset/pyG_data/',self.node_type)
        elif self.node_type == 'pin2node':
            pin_setting = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary','dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
            pin_setting=pin_setting.iloc[0].to_list()
            self.nodeEmbeddingDim = max(pin_setting)+1
            self.DATA_DIR = os.path.join('/home/dkoh2/Github/Preliminary/dataset/pyG_data/',self.node_type)
        elif self.node_type == 'pin2node_LUT_slew':
            pin_setting = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary','dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
            pin_setting=pin_setting.iloc[0].to_list()
            self.nodeEmbeddingDim = max(pin_setting)+1
            self.DATA_DIR = os.path.join('/home/dkoh2/Github/Preliminary/dataset/pyG_data/my_orig/','LUT_slew') # Comment this when testing regen slew pin2node data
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
        actualNorm=torch.Tensor()
        predictionNorm=torch.Tensor()
        actualDenorm=torch.Tensor()
        predictionDenorm=torch.Tensor()
        r2=torch.Tensor()
        desnameList = []
        with torch.no_grad():
            for step, batch in enumerate(tqdm(dataloader, desc="Iteration",file=sys.stdout)):
                batch = batch.to(device)
                pred = model(batch)
                lbl = batch.target.reshape(-1, num_classes)
                lbl.desname = batch.desname
                pred.desname = batch.desname
                
                actualNorm=torch.cat([actualNorm.to(device),lbl])
                predictionNorm=torch.cat([predictionNorm.to(device),pred])
                actualDenorm=torch.cat([actualDenorm.to(device),denormalizeTargets(lbl,meanDict,stdDict).to(device)])
                predictionDenorm=torch.cat([predictionDenorm.to(device),denormalizeTargets(pred,meanDict,stdDict).to(device)])
                desnameList += batch.desname
                # mseVal = loss_fn(pred, lbl)
                # testLoss += mseVal
                
        actualNorm = actualNorm.reshape(-1, num_classes)
        predictionNorm = predictionNorm.reshape(-1, num_classes)
        actualDenorm = actualDenorm.reshape(-1, num_classes)
        predictionDenorm = predictionDenorm.reshape(-1, num_classes)
        
        test_loss = loss_fn(predictionNorm, actualNorm).item()
        absPctErr = torch.abs((actualDenorm-predictionDenorm)/actualDenorm)
        mapeScore = torch.mean(absPctErr)
        maxapeScore = absPctErr.max()
        r2 = r2_score(actualDenorm.detach().cpu().numpy(),predictionDenorm.detach().cpu().numpy(),multioutput='raw_values')
        return test_loss, desnameList, actualDenorm.detach().cpu(), predictionDenorm.detach().cpu(),mapeScore.detach().cpu().numpy(), maxapeScore.detach().cpu().numpy(), absPctErr.detach().cpu(), r2

    def retrainModel(self):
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
            model = self.define_model(num_classes)
            optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
            scheduler = ReduceLROnPlateau(optimizer, 'min')
            loss_fn = torch.nn.MSELoss()
            
            # Load the model
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',self.args.load_former_model)))
            for param in model.gnn_node.parameters():
                param.requires_grad = False   
            model = model.to(device)

            # Monitor the loss parameters
            valid_curve = []
            train_loss = []
            ape05Conf = []
            ape95Conf = []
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
                
                if len(valid_curve) == 0 or min(valid_curve) > validLoss:
                    # triggertimes += 1
                    # print('Trigger Times:', triggertimes)
                    # if triggertimes >= patience:
                    #     print('Early Stopping Triggered!')
                    torch.save(model.state_dict(), os.path.join(self.DUMP_DIR,'Model', '{}_{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.args.dataset, str(split) ,ep, validLoss)))
                    validLoss_end = validLoss
                    trainLoss_end = trainLoss
                    Epoch_end = ep
                valid_curve.append(validLoss)
                train_loss.append(trainLoss)
            
            
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model','{}_{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.args.dataset, str(split) ,Epoch_end, validLoss_end))))
            train_test_loss, train_desnameList, train_actualDenorm, train_predictionDenorm, train_mapeScore, train_maxapeScore, train_absPctErr, train_r2 = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
            test_loss, desnameList, actualDenorm, predictionDenorm, mapeScore, maxapeScore, absPctErr, r2 = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)
        
            # test_loss, mapeScore, maxapeScore, absPctErr = self.test(model, device, test_dl,loss_fn,num_classes,meanDict,stdDict)
            print(f"Split {split} TL/VL {trainLoss/validLoss:.4e} Test loss: log nMSE {test_loss:>4f} dnMAPE {mapeScore:>8f} dnMaxAPE {maxapeScore:>8f}")
            
            # Plot Histogram for Graph
            train_minapeScore = train_absPctErr.min()
            train_ape05Conf,train_pct1 = confidencePercentile(train_absPctErr,0.05,num_classes)
            train_ape95Conf,train_pct2 = confidencePercentile(train_absPctErr,0.95,num_classes)
            plotHistogram(train_absPctErr.numpy(),train_minapeScore,train_maxapeScore,train_ape05Conf,train_ape95Conf,self.DUMP_DIR,split,num_classes,"retrain_train")            
            minapeScore = absPctErr.min()
            ape05Conf,pct1 = confidencePercentile(absPctErr,0.05,num_classes)
            ape95Conf,pct2 = confidencePercentile(absPctErr,0.95,num_classes)
            plotHistogram(absPctErr.numpy(),minapeScore,maxapeScore,ape05Conf,ape95Conf,self.DUMP_DIR,split,num_classes,"retrain_test")
            
            # Save Statistics
            # Stats (Graph)
            dictionary = {}
            dictionary['Epochs'] = Epoch_end
            dictionary['Train samples'] = len(train_data)
            dictionary['Test samples'] = len(test_data)
            dictionary['Train loss end Graph'] = trainLoss_end
            dictionary['Validation loss end Graph'] = validLoss_end
            dictionary['Test loss end Graph'] = test_loss
            
            dictionary = save_stats(dictionary,train_mapeScore,train_maxapeScore,train_absPctErr,train_r2,'Train','Graph')
            dictionary = save_stats(dictionary,mapeScore,maxapeScore,absPctErr,r2,'Test','Graph')
            
            dataframe = pd.DataFrame(dictionary,index=[int(split)]) 
            graph_file_exists = os.path.isfile(os.path.join(self.DUMP_DIR+'/Statistics/Graph_Statistics.csv'))
            if graph_file_exists:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph_Statistics.csv',mode='a',header=False,index=True)
            else:
                dataframe.to_csv(self.DUMP_DIR+'/Statistics/Graph_Statistics.csv',index=True)
            
            # Plot loss
            plotChart(self.DUMP_DIR,[i+1 for i in range(len(valid_curve))],valid_curve,
                           Epoch_end,validLoss_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end",
                       'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(split,Epoch_end,validLoss_end,test_loss,mapeScore))
            plotChart(self.DUMP_DIR,[i+1 for i in range(len(train_loss))],train_loss,
                           Epoch_end,trainLoss_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end",
                           'Split {} Epoch: {} Train loss: {:.3f} Test loss: log nMSE {:>4f} dnMAPE {:>8f}'.format(split,Epoch_end,trainLoss_end,test_loss,mapeScore))
            
            # Evaluate on train data
            doScatterPlot(train_desnameList,train_actualDenorm,train_predictionDenorm,self.DUMP_DIR,"retrain_train",split)
            
            # Evaluate on test data
            doScatterPlot(desnameList,actualDenorm,predictionDenorm,self.DUMP_DIR,"retrain_test",split)            
            
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_train_' + str(split)+'.csv')
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_test_' + str(split)+'.csv')
        
        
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
    