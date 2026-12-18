import os,pickle,sys
import numpy as np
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
from Preliminary.model.pin2node_model import *
from Preliminary.model.gate2node_model import *
from Preliminary.model.netlistDataset import NetlistGraphDataset
from Preliminary.utils.utils import *

datasetDict =  {
    'Graph_Embed1' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'gate2node_1' : ["train_gate2node.csv","test_gate2node.csv"],
    'pin2node_1' : ["train_pin2node.csv","test_pin2node.csv"],
    'area_1' : ["area_train1.csv","area_test1.csv"],
    'cpath_1' : ["cpath_train1.csv","cpath_test1.csv"],
    'pleak_1' : ["pleak_train1.csv","pleak_test1.csv"]
}

class Evaluate(object):
    def __init__(self,args):
        self.args = args
        # self.targets = ['Area','Cdelay','Csw','Pleak']
        # if self.args.targets == 'Cdelay':
        #     self.targets = ['Cdelay']
        # elif self.args.targets == 'Area':
        #     self.targets = ['Area']
        # elif self.args.targets == '2':
        #     self.targets = ['Area','Cdelay']
        # elif self.args.targets == '3':
        #     self.targets = ['Area','Cdelay','Pleak']
            
        self.node_type = self.args.node_type
        # self.corners = self.args.corners
        
        self.DUMP_DIR = os.path.join('/home/dkoh2/Github/Preliminary/results/',self.node_type,self.args.corners,self.args.dataset)
        self.save_model_name = 'Model_' + str(self.args.dataset)
        self.load_former_model = self.args.load_former_model
        self.load_gnn_model = self.args.load_gnn_model
        
        if not os.path.exists(self.DUMP_DIR):
            os.mkdir(self.DUMP_DIR)
        if not os.path.exists(self.DUMP_DIR+'/Statistics'):
            os.mkdir(self.DUMP_DIR+'/Statistics')
        if not os.path.exists(self.DUMP_DIR+'/Model'):
            os.mkdir(self.DUMP_DIR+'/Model')
        if not os.path.exists(self.DUMP_DIR+'/Plot'):
            os.mkdir(self.DUMP_DIR+'/Plot')
        
        if not self.args.crossvalidation == 'False':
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
        elif self.node_type == 'pin2node' or self.node_type == 'pin2node_LUT_slew':
            node_encoder = NodeEncoder_pin2node(emb_dim=self.nodeEmbeddingDim)
            if self.args.model_type == 'GCN':
                gnn_node = GCN_node_pin2node(node_encoder=node_encoder,node_enc_out_dim=self.nodeEmbeddingDim)
        
        model = GNN(node_encoder=node_encoder,gnn_node=gnn_node,n_class=num_classes)

        return model
    
    # def load_model(self,model,node_encoder,synthesis_encoder,num_classes):
    #     # Load the model
    #     if self.args.load_model_type == "GNN":
    #         model_load = SynthNet(node_encoder=node_encoder,synth_encoder=synthesis_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
    #     elif self.args.load_model_type == "GAT":
    #         model_load = SynthNet_mod(node_encoder=node_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
    #     elif self.args.load_model_type == "EGAT":
    #         model_load = SynthNet_mod2(node_encoder=node_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
        
    #     model.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_former_model), map_location=torch.device('cpu')))
        
    #     if self.args.Full_layer == "False":
    #         model_load.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_gnn_model), map_location=torch.device('cpu')))
    #         model.gnn = model_load.gnn
                
    #     return model
    
    def plotChart(self,x,y,x1,y1,xlabel,ylabel,leg_label,leg_label1,title):
        plt.figure(figsize=(10,6))
        # fig = plt.figure(figsize=(10,6))
        # ax = fig.add_subplot(1, 1, 1)
        plt.plot(x,np.log10(y),label=leg_label)
        plt.plot(x1,np.log10(y1),'rx',label=leg_label1)
        leg = plt.legend(loc='best', ncol=2, shadow=True, fancybox=True)
        leg.get_frame().set_alpha(0.5)
        plt.xlabel(xlabel, weight='bold')
        plt.ylabel(ylabel, weight='bold')
        plt.title(title,weight='bold')
        plt.savefig(os.path.join(self.DUMP_DIR,'Plot',title+'.png'), fmt='png', bbox_inches='tight')
        plt.close()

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
                
                actualNorm=torch.cat([actualNorm,lbl])
                predictionNorm=torch.cat([predictionNorm,pred])
                actualDenorm=torch.cat([actualDenorm,denormalizeTargets(lbl,meanDict,stdDict)])
                predictionDenorm=torch.cat([predictionDenorm,denormalizeTargets(pred,meanDict,stdDict)])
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
        r2 = r2_score(actualDenorm,predictionDenorm,multioutput='raw_values')
        return test_loss, desnameList, actualDenorm, predictionDenorm, mapeScore, maxapeScore, absPctErr, r2

    def EvaluateModel(self):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # Load train and test datasets
        trainDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][0])
        testDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][1])

        # # Load data statistics
        targetStatsDict,meanDict,stdDict = self.load_stats()
            
        # for target in self.targets:
        # meanVarNodesDict = computeMeanAndVarianceOfTargets(numGatesAndLPStats,targetVar=self.targets)
        trainDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
        testDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStatsDict,meanDict,stdDict)])
        
        # Initialize the dataloaders
        train_dl = DataLoader(trainDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        test_dl = DataLoader(testDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        
        loss_fn = torch.nn.MSELoss()
        num_classes = 12
        dictionary = {}
        # Define the model
        model = self.define_model(num_classes)

        # optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
        # scheduler = ReduceLROnPlateau(optimizer, 'min',verbose=True)             
        model = model.to(device)
        for param in model.parameters():
            param.requires_grad = False

        # Load the model
        print("Loading the model...")
        model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'Model',self.load_former_model), map_location=torch.device('cpu')))
        for param in model.parameters():
            param.requires_grad = False         
        
        # best_val_epoch = np.argmax(np.array(valid_curve))
        train_test_loss, train_desnameList, train_actualDenorm, train_predictionDenorm, train_mapeScore, train_maxapeScore, train_absPctErr, train_r2 = self.test(model, device, train_dl, loss_fn, num_classes, meanDict, stdDict)
        test_loss, desnameList, actualDenorm, predictionDenorm, mapeScore, maxapeScore, absPctErr, r2 = self.test(model, device, test_dl, loss_fn, num_classes, meanDict, stdDict)
        # test_loss = self.test(model, device, test_dl,loss_fn,num_classes)
        print("\nTest loss.. :"+str(test_loss))
        
        # Save Statistics
        dictionary['Train samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][1])))
        dictionary['Train Test loss end'] = train_test_loss
        dictionary['Test loss end'] = test_loss
        
        dictionary['MAPE_Train'] = train_mapeScore.detach().cpu().numpy()
        dictionary['MaxAPE_Train'] = train_maxapeScore.detach().cpu().numpy()
        dictionary['Floor_Area_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,0]))
        dictionary['Floor_Cdelay_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,1]))
        dictionary['Floor_Pleak_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,2]))
        dictionary['Place_Area_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,3]))
        dictionary['Place_Cdelay_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,4]))
        dictionary['Place_Pleak_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,5]))
        dictionary['Cts_Area_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,6]))
        dictionary['Cts_Cdelay_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,7]))
        dictionary['Cts_Pleak_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,8]))
        dictionary['Route_Area_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,9]))
        dictionary['Route_Cdelay_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,10]))
        dictionary['Route_Pleak_MAPE_Train'] = np.mean(np.array(train_absPctErr[:,11]))
        # dictionary['R2'] = r2.detach().cpu().numpy()
        dictionary['Floor_Area_R2_Score_Train'] = np.mean(np.array(train_r2[0]))
        dictionary['Floor_Cdelay_R2_Score_Train'] = np.mean(np.array(train_r2[1]))
        dictionary['Floor_Pleak_R2_Score_Train'] = np.mean(np.array(train_r2[2]))
        dictionary['Place_Area_R2_Score_Train'] = np.mean(np.array(train_r2[3]))
        dictionary['Place_Cdelay_R2_Score_Train'] = np.mean(np.array(train_r2[4]))
        dictionary['Place_Pleak_R2_Score_Train'] = np.mean(np.array(train_r2[5]))
        dictionary['Cts_Area_R2_Score_Train'] = np.mean(np.array(train_r2[6]))
        dictionary['Cts_Cdelay_R2_Score_Train'] = np.mean(np.array(train_r2[7]))
        dictionary['Cts_Pleak_R2_Score_Train'] = np.mean(np.array(train_r2[8]))
        dictionary['Route_Area_R2_Score_Train'] = np.mean(np.array(train_r2[9]))
        dictionary['Route_Cdelay_R2_Score_Train'] = np.mean(np.array(train_r2[10]))
        dictionary['Route_Pleak_R2_Score_Train'] = np.mean(np.array(train_r2[11]))
        
        dictionary['MAPE'] = mapeScore.detach().cpu().numpy()
        dictionary['MaxAPE'] = maxapeScore.detach().cpu().numpy()
        dictionary['Floor_Area_MAPE'] = np.mean(np.array(absPctErr[:,0]))
        dictionary['Floor_Cdelay_MAPE'] = np.mean(np.array(absPctErr[:,1]))
        dictionary['Floor_Pleak_MAPE'] = np.mean(np.array(absPctErr[:,2]))
        dictionary['Place_Area_MAPE'] = np.mean(np.array(absPctErr[:,3]))
        dictionary['Place_Cdelay_MAPE'] = np.mean(np.array(absPctErr[:,4]))
        dictionary['Place_Pleak_MAPE'] = np.mean(np.array(absPctErr[:,5]))
        dictionary['Cts_Area_MAPE'] = np.mean(np.array(absPctErr[:,6]))
        dictionary['Cts_Cdelay_MAPE'] = np.mean(np.array(absPctErr[:,7]))
        dictionary['Cts_Pleak_MAPE'] = np.mean(np.array(absPctErr[:,8]))
        dictionary['Route_Area_MAPE'] = np.mean(np.array(absPctErr[:,9]))
        dictionary['Route_Cdelay_MAPE'] = np.mean(np.array(absPctErr[:,10]))
        dictionary['Route_Pleak_MAPE'] = np.mean(np.array(absPctErr[:,11]))
        # dictionary['R2'] = r2.detach().cpu().numpy()
        dictionary['Floor_Area_R2_Score'] = np.mean(np.array(r2[0]))
        dictionary['Floor_Cdelay_R2_Score'] = np.mean(np.array(r2[1]))
        dictionary['Floor_Pleak_R2_Score'] = np.mean(np.array(r2[2]))
        dictionary['Place_Area_R2_Score'] = np.mean(np.array(r2[3]))
        dictionary['Place_Cdelay_R2_Score'] = np.mean(np.array(r2[4]))
        dictionary['Place_Pleak_R2_Score'] = np.mean(np.array(r2[5]))
        dictionary['Cts_Area_R2_Score'] = np.mean(np.array(r2[6]))
        dictionary['Cts_Cdelay_R2_Score'] = np.mean(np.array(r2[7]))
        dictionary['Cts_Pleak_R2_Score'] = np.mean(np.array(r2[8]))
        dictionary['Route_Area_R2_Score'] = np.mean(np.array(r2[9]))
        dictionary['Route_Cdelay_R2_Score'] = np.mean(np.array(r2[10]))
        dictionary['Route_Pleak_R2_Score'] = np.mean(np.array(r2[11]))
        
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/Evaluation_Statistics.csv')

        # Evaluate on train data
        doScatterPlot(train_desnameList,train_actualDenorm,train_predictionDenorm,self.DUMP_DIR,"train")

        # Evaluate on test data
        doScatterPlot(desnameList,actualDenorm,predictionDenorm,self.DUMP_DIR,"test")
        
    def EvaluateModel_CV(self):
        # Setup device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # Setup 
        num_classes = len(self.targets)
        
        # Load statistics
        if self.IS_STATS_AVAILABLE:
            with open(os.path.join(self.DATA_DIR,'synthesis.pickle'),'rb') as f:
                numGatesAndLPStats = pickle.load(f)
            # with open(os.path.join(self.DATA_DIR,'synthesisMeanStd.pickle'),'rb') as f:
            #     meanDict = pickle.load(f)
            with open(os.path.join(self.DATA_DIR,'synthesisMean.pickle'),'rb') as f:
                meanDict = pickle.load(f)
            with open(os.path.join(self.DATA_DIR,'synthesisStd.pickle'),'rb') as f:
                stdDict = pickle.load(f)
        else:
            print("\nNo pickle file found for number of gates")
            exit(0)
        
        # Load overall dataset
        crossvalDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][0])
        
        csvdata = pd.read_csv(os.path.join(self.DATA_DIR,datasetDict[self.args.dataset][0]))
        datalength = len(csvdata)
        if self.args.crossvalidation == 'CV':
            crossvalIter = ShuffleSplit(n_splits=self.args.num_splits, test_size=(500-self.args.training_samples)/500, random_state=self.args.random_seed)
            y = None
        elif self.args.crossvalidation == 'SK':
            crossvalIter = StratifiedKFold(n_splits = self.args.num_splits)
            # y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            y = np.zeros(datalength,dtype=np.int8)

        torch.manual_seed(self.args.random_seed)

        split = list(crossvalIter.split(crossvalDS,y)) 
        data_lengths = { 'train':len(split[0][0]), 'valid':len(split[0][1]) }
        print(f"Data split: training {data_lengths['train']} valid {data_lengths['valid']}")
        
        # Setup list
        train_samples_end = []
        test_samples_end = []
        test_loss_end =[]
        mapeScore_end = []
        maxapeScore_end = []
        meanList = []
        stdList = []
        ape05ConfList = []
        ape95ConfList = []
        
        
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
            
            trainSS.transform = transforms.Compose([lambda data: addNormalizedTargets_orig(data,numGatesAndLPStats,meanDict,stdDict,self.targets)])
            testSS.transform = transforms.Compose([lambda data: addNormalizedTargets_orig(data,numGatesAndLPStats,meanDict,stdDict,self.targets)])
                       
            test_dl = DataLoader(testSS,batch_size=self.batchSize,pin_memory=True,num_workers=4)
            
            # Define the model
            node_encoder = NodeEncoder(emb_dim=self.nodeEmbeddingDim)
            synthesis_encoder = SynthFlowEncoder(emb_dim=self.synthEncodingDim)
            
            model = self.define_model(node_encoder,synthesis_encoder,num_classes)
            # optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
            # scheduler = ReduceLROnPlateau(optimizer, 'min',verbose=True)
            model = model.to(device)
            for param in model.parameters():
                param.requires_grad = False
                
            loss_fn = torch.nn.MSELoss()

            # Define model to load saved model
            model_load = SynthNet(node_encoder=node_encoder,synth_encoder=synthesis_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
            
            # Load model
            model_load.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_model_name), map_location=torch.device('cpu')))             
            model.gnn = model_load.gnn
            model.fcs[1] = model_load.fcs[1]
            model.fcs[2] = model_load.fcs[2]
            
            model_load = torch.load(os.path.join(self.DATA_DIR, self.load_model_name), map_location=torch.device('cpu'))
            fcs0weight = model_load['fcs.0.weight'].detach().clone()
            fcs0bias = model_load['fcs.0.bias'].detach().clone()
            fcs0weight = fcs0weight[:,0:256]
            # index = torch.LongTensor([])
            model.fcs[0].weight.copy_(fcs0weight,non_blocking = False)
            model.fcs[0].bias.copy_(fcs0bias,non_blocking = False)
            # model.fcs[0].weight.copy_(model_load['fcs.0.weight'].detach()[0:256],non_blocking = False)
            # model.fcs[0].bias.copy_(model_load['fcs.0.bias'].detach()[0:256],non_blocking = False)
            for param in model.parameters():
                param.requires_grad = False    
      
            test_loss, mapeScore, maxapeScore, absPctErr = self.test(model, device, test_dl,loss_fn,num_classes,meanDict,stdDict)
            print(f"Split {split} Test loss: log nMSE {test_loss:>4f} dnMAPE {mapeScore:>8f} dnMaxAPE {maxapeScore:>8f}")
            
            minapeScore = absPctErr.min()
            ape05Conf,pct1 = confidencePercentile(absPctErr,0.05,len(self.targets))
            ape95Conf,pct2 = confidencePercentile(absPctErr,0.95,len(self.targets))
            tmp_mean, tmp_std= plotHistogram(absPctErr.numpy(),minapeScore,maxapeScore,ape05Conf,ape95Conf,self.DUMP_DIR,split,self.targets)

            
            # Update log
            meanList.append(tmp_mean)
            stdList.append(tmp_std)
            mapeScore_end.append(mapeScore)
            maxapeScore_end.append(maxapeScore)
            test_loss_end.append(test_loss)
            train_samples_end.append(len(trainID))
            test_samples_end.append(len(testID))
            ape05ConfList.append(ape05Conf)
            ape95ConfList.append(ape95Conf)
            
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_train_' + str(split)+'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_train_' + str(split)+'.csv')
            os.rename(self.DATA_DIR+'/'+self.save_model_name + '_test_' + str(split)+'.csv', self.DUMP_DIR+'/csv/'+self.save_model_name + '_test_' + str(split)+'.csv')

        meanList = np.array(meanList)
        stdList = np.array(stdList)
        ape05ConfList = np.array(ape05ConfList)
        ape95ConfList = np.array(ape95ConfList)
        meanMAPE=np.mean(mapeScore_end)
        stdMAPE=np.std(maxapeScore_end)
        print(f'Overall dnMAPE mean {meanMAPE:>8f} std {stdMAPE:>8f}')
        print(f'2-sigma (95.4%) Confidence interval: {meanMAPE-2*stdMAPE:>8f} ~ {meanMAPE+2*stdMAPE:>8f}')

        
        dictionary = {
            'Train samples': train_samples_end,
            'Test samples' : test_samples_end,
            'Test loss': test_loss_end,
            'MAPE': np.array(mapeScore_end),
            'MaxAPE': np.array(maxapeScore_end)
        }
        
        i = 0
        for des in self.targets:
            dictionary[des+' MAPE'] = np.array(meanList[:,i])
            dictionary[des+' std'] = np.array(stdList[:,i])
            dictionary[des+' Actual 05 confidence'] = np.array(ape05ConfList[:,i])
            dictionary[des+' Actual 95 confidence'] = np.array(ape95ConfList[:,i])
            i += 1

        dataframe = pd.DataFrame(dictionary) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics/Statistics.csv')

        # ##### EVALUATION ######
        # self.plotChart([i+1 for i in range(len(valid_curve))],valid_curve,Epoch_end,validLoss_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end","Validation loss")
        # self.plotChart([i+1 for i in range(len(train_loss))],train_loss,Epoch_end,trainLoss_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end","Training loss")