import os

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, ShuffleSplit

import torch.nn.functional as F
from torch_geometric.data import DataLoader
import numpy as np
from torchvision import transforms
from tqdm import tqdm
from torch.utils.data import random_split
import os.path as osp
import pickle
import sys

GIT_HUB = os.environ["GIT_HUB"] if "GIT_HUB" in os.environ else "/home/dkoh2/Github/"
print("GIT_HUB read from: " + GIT_HUB)
sys.path.insert(0, GIT_HUB)
from Graph_Embed.model.model import *
from Graph_Embed.utils.utils import *
from Graph_Embed.utils.plotHist import *
from Graph_Embed.utils.confidencePercentile import *
from Graph_Embed.model.netlistDataset import NetlistGraphDataset

datasetDict =  {
    'Graph_Embed1' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed2' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed_A_area' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed_A_cdelay' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed_A_aig_area' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed_A_aig_cdelay' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed_A_aig_unfreeze_area' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed_A_aig_unfreeze_cdelay' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed1_area_area' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed1_area_cdelay' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed1_cdelay_area' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed1_cdelay_cdelay' : ["graph_embed1_train.csv","graph_embed1_test.csv"],
    'Graph_Embed_CV_A_area' : ["original.csv","original.csv"],
    'Graph_Embed_CV_A_cdelay' : ["original.csv","original.csv"],
    'Graph_Embed_CV_A_aig_area' : ["original.csv","original.csv"],
    'Graph_Embed_CV_A_aig_cdelay' : ["original.csv","original.csv"],
    'Graph_Embed_CV_A_aig_unfreeze_area' : ["original.csv","original.csv"],
    'Graph_Embed_CV_A_aig_unfreeze_cdelay' : ["original.csv","original.csv"],
    'Graph_Embed_CV_A_area_new' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_A_cdelay_new' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_A_aig_area_new' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_A_aig_cdelay_new' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_A_aig_unfreeze_area_new' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_A_aig_unfreeze_cdelay_new' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_1layer_A_aig_area' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_1layer_A_aig_cdelay' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_1layer_A_aig_unfreeze_area' : ["original2.csv","original2.csv"],
    'Graph_Embed_CV_1layer_A_aig_unfreeze_cdelay' : ["original2.csv","original2.csv"],
    'Graph_Embed_1layer_A_aig_area' : ["original2.csv","original2.csv"],
    'Graph_Embed_1layer_A_aig_cdelay' : ["original2.csv","original2.csv"]
}

class Retrain_mod(object):
    def __init__(self,args):
        self.args = args
        # self.targets = ['Area','Cdelay','Csw','Pleak']
        if self.args.targets == 'Cdelay':
            self.targets = ['Cdelay']
        elif self.args.targets == 'Area':
            self.targets = ['Area']
        elif self.args.targets == '2':
            self.targets = ['Area','Cdelay']
        elif self.args.targets == '3':
            self.targets = ['Area','Cdelay','Pleak']
        
        self.DUMP_DIR = '/home/dkoh2/Github/Graph_Embed/results/Model_Retrain_'+str(self.args.dataset)
        self.save_model_name = 'Model_Retrain_' + str(self.args.dataset)
        self.DATA_DIR = '/home/dkoh2/Github/Graph_Embed/data/'
        self.load_model_name = self.args.load_model_name

        
        if not osp.exists(self.DUMP_DIR):
            os.mkdir(self.DUMP_DIR)
            os.mkdir(self.DUMP_DIR+'/Statistics')
        
        if not self.args.crossvalidation == 'False':
            if not osp.exists(self.DUMP_DIR+'/csv'):
                os.mkdir(self.DUMP_DIR+'/csv')
        
        # Hyperparameters
        self.batchSize = self.args.batch
        self.num_epochs = self.args.epochs
        self.learning_rate = self.args.lr
        self.nodeEmbeddingDim = 3
        self.synthEncodingDim = 3
        self.IS_STATS_AVAILABLE = True
    
    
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
        plt.savefig(osp.join(self.DUMP_DIR,title+'.png'), fmt='png', bbox_inches='tight')
        plt.close()


    def train(self,model,device,dataloader,optimizer,loss_fn,num_classes,phase):
        epochLoss = 0
        if phase == 'train':
            model.train()
        else:
            model.eval()
            
        for step, batch in enumerate(tqdm(dataloader, desc="Iteration",file=sys.stdout)):
            batch = batch.to(device)
            lbl = batch.target.reshape(-1, num_classes)
            optimizer.zero_grad()
            pred = model(batch)
            # print(lbl)
            # print(pred)
            
            loss = loss_fn(pred,lbl)
            epochLoss += loss.detach().item()
            
            optimizer.zero_grad()
            if phase == 'train':
                loss.backward()
                optimizer.step()
        return epochLoss


    def test(self,model, device, dataloader, loss_fn, num_classes,meanDict,stdDict):
        model.eval()
        # testLoss = 0
        actualNorm=torch.Tensor()
        predictionNorm=torch.Tensor()
        actualDenorm=torch.Tensor()
        predictionDenorm=torch.Tensor()
        with torch.no_grad():
            for step, batch in enumerate(tqdm(dataloader, desc="Iteration",file=sys.stdout)):
                batch = batch.to(device)
                pred = model(batch)
                lbl = batch.target.reshape(-1, num_classes)
                lbl.desName = batch.desName
                pred.desName = batch.desName
                
                actualNorm=torch.cat([actualNorm,lbl])
                predictionNorm=torch.cat([predictionNorm,pred])
                actualDenorm=torch.cat([actualDenorm,denormalizeTargets_orig(lbl,meanDict,stdDict,self.targets)])
                predictionDenorm=torch.cat([predictionDenorm,denormalizeTargets_orig(pred,meanDict,stdDict,self.targets)])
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
        return test_loss, mapeScore, maxapeScore, absPctErr

    def evaluate_plot(self,model, device, dataloader,num_classes):
        model.eval()
        totalMSE = 0
        batchData = []
        with torch.no_grad():
            for step, batch in enumerate(tqdm(dataloader, desc="Iteration",file=sys.stdout)):
                batch = batch.to(device)
                pred = model(batch)
                lbl = batch.target.reshape(-1, num_classes)
                desName = batch.desName
                predArray = pred.view(-1,num_classes).detach().cpu().numpy()
                actualArray = lbl.view(-1,num_classes).detach().cpu().numpy()
                batchData.append([predArray,actualArray,desName])
                mseVal = mse(pred, lbl)
                totalMSE += mseVal

        return totalMSE,batchData

    def retrainModel(self):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # DUMP_DIR = osp.join('/home/dkoh2/OpenABC/OPENABC_DUMP',RUN_DIR)

        # Load train and test datasets
        trainDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][0])
        testDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][1])

        '''
        areaDict,delayDict = getMinMaxTargetVal(trainDS)
        areaTestDict,delayTestDict = checkUnseenDesInTest(areaDict,testDS)

        if not (areaTestDict == None and delayTestDict == None):
        areaDict.update(areaTestDict)
        delayDict.update(delayTestDict)

        # Transform the dataset for assigning min max scalar
        trainDS.transform = transforms.Compose([lambda data: mapAttributesToTensor(data,areaDict,delayDict)])
        testDS.transform = transforms.Compose([lambda data: mapAttributesToTensor(data,areaDict,delayDict)])
        '''

        '''
        if IS_STATS_AVAILABLE:
            with open(osp.join(ROOT_DIR,'areaStats.pickle'),'rb') as f:
                areaStats = pickle.load(f)
            with open(osp.join(ROOT_DIR,'delayStats.pickle'),'rb') as f:
                delayStats = pickle.load(f)
        else:
            areaStats,delayStats = getMeanAreaAndDelay(trainDS,testDS)
            with open(osp.join(ROOT_DIR,'areaStats.pickle'),'wb') as f:
                pickle.dump(areaStats,f)
            with open(osp.join(ROOT_DIR,'delayStats.pickle'),'wb') as f:
                pickle.dump(delayStats,f)

        # Transform the dataset for assigning normalized from mean scalar
        trainDS.transform = transforms.Compose([lambda data: mapMeanChangeToTensor(data,areaStats,delayStats)])
        testDS.transform = transforms.Compose([lambda data: mapMeanChangeToTensor(data,areaStats,delayStats)])
        '''


        if self.IS_STATS_AVAILABLE:
            with open(osp.join(self.DATA_DIR,'synthesis.pickle'),'rb') as f:
                numGatesAndLPStats = pickle.load(f)
            # with open(osp.join(self.DATA_DIR,'synthesisMeanStd.pickle'),'rb') as f:
            #     meanDict = pickle.load(f)
            with open(osp.join(self.DATA_DIR,'synthesisMean.pickle'),'rb') as f:
                meanDict = pickle.load(f)
            with open(osp.join(self.DATA_DIR,'synthesisStd.pickle'),'rb') as f:
                stdDict = pickle.load(f)
        else:
            print("\nNo pickle file found for number of gates")
            exit(0)
            
        # for target in self.targets:
        # meanVarNodesDict = computeMeanAndVarianceOfTargets(numGatesAndLPStats,targetVar=self.targets)
        trainDS.transform = transforms.Compose([lambda data: addNormalizedTargets_orig(data,numGatesAndLPStats,meanDict,stdDict,self.targets)])
        testDS.transform = transforms.Compose([lambda data: addNormalizedTargets_orig(data,numGatesAndLPStats,meanDict,stdDict,self.targets)])
         
        loss_fn = torch.nn.MSELoss()
        num_classes = len(self.targets)
        dictionary = {}

        # Define the model
        node_encoder = NodeEncoder(emb_dim=self.nodeEmbeddingDim)
        synthesis_encoder = SynthFlowEncoder(emb_dim=self.synthEncodingDim)

        model = SynthNet_mod2(node_encoder=node_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
        optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, 'min',verbose=True)     
        model = model.to(device)
        for param in model.parameters():
            param.requires_grad = False
        if self.args.eval_model == "Former":
            print("Former model loading...")
            model_load = SynthNet(node_encoder=node_encoder,synth_encoder=synthesis_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
            
            # Load model
            model_load.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_model_name), map_location=torch.device('cpu')))             
            model.gnn = model_load.gnn
            if self.args.FT_option == "Full":
                print("Full layer loading...")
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
        elif self.args.eval_model == "Orig":
            print("Original model loading...")
            if self.args.FT_option == "Full":
                print("Full layer loading...")
                # Load model
                model.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_model_name), map_location=torch.device('cpu')))   
                          
            elif self.args.FT_option == "Part":
                print("Partial layer loading...")
                model_load = SynthNet_mod(node_encoder=node_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
                # Load model
                model_load.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_model_name), map_location=torch.device('cpu')))             
                model.gnn = model_load.gnn
        
        for param in model.parameters():
            param.requires_grad = True
        
        if self.args.Freeze_on:
            for param in model.gnn.parameters():
                param.requires_grad = False            

        train_dl = DataLoader(trainDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
        test_dl = DataLoader(testDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)


        # Monitor the loss parameters
        valid_curve = []
        train_loss = []


        for ep in range(1, self.num_epochs + 1):
            print("\nEpoch [{}/{}]".format(ep, self.num_epochs))
            print("\nTraining..")
            trainLoss = self.train(model, device, train_dl, optimizer, loss_fn, num_classes, 'train')

            print("\nEvaluation..")
            validLoss = self.train(model, device, test_dl,optimizer, loss_fn, num_classes, 'test')
            scheduler.step(validLoss)
            print({'Train loss': trainLoss,'Validation loss': validLoss})
            if len(valid_curve) == 0 or min(valid_curve) > validLoss:
                # triggertimes += 1
                # print('Trigger Times:', triggertimes)
                # if triggertimes >= patience:
                #     print('Early Stopping Triggered!')
                torch.save(model.state_dict(), osp.join(self.DUMP_DIR, '{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.args.dataset, ep, validLoss)))
                # epochs_stop = t+1
                # valid_loss_stop = validLoss
                # train_loss_stop = trainLoss
                validLoss_end = validLoss
                trainLoss_end = trainLoss
                Epoch_end = ep
            # elif ep == self.num_epochs :
            #     torch.save(model.state_dict(), osp.join(self.DUMP_DIR, 'gcn-epoch-{}-val_loss-{:.3f}.pt'.format(ep, validLoss)))
            #     Epoch_end = ep
            valid_curve.append(validLoss)
            train_loss.append(trainLoss)
        
        model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.args.dataset, Epoch_end, validLoss_end))))
        # best_val_epoch = np.argmax(np.array(valid_curve))
        test_loss, mapeScore, maxapeScore, absPctErr = self.test(model, device, test_dl,loss_fn,num_classes,meanDict,stdDict)
        # test_loss = self.test(model, device, test_dl,loss_fn,num_classes)
        print("\nTest loss.. :"+str(test_loss))

        # Save training data for future plots        
        dictionary['Epochs'] = Epoch_end
        dictionary['Train samples'] = len(pd.read_csv(osp.join(self.DATA_DIR,datasetDict[self.args.dataset][0])))
        dictionary['Test samples'] = len(pd.read_csv(osp.join(self.DATA_DIR,datasetDict[self.args.dataset][1])))
        dictionary['Train loss end'] = trainLoss_end
        dictionary['Validation loss end'] = validLoss_end
        dictionary['Test loss end'] = test_loss
        dictionary['MAPE'] = mapeScore.detach().cpu().numpy()
        dictionary['MaxAPE'] = maxapeScore.detach().cpu().numpy()
        i = 0
        for des in self.targets:
            dictionary[des+' MAPE'] = np.mean(np.array(absPctErr[:,i]))
            i += 1
        
        dataframe = pd.DataFrame(dictionary,index=[0]) 
        dataframe.to_csv(self.DUMP_DIR+'/Statistics.csv')

        ##### EVALUATION ######
        self.plotChart([i+1 for i in range(len(valid_curve))],valid_curve,Epoch_end,validLoss_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end","Validation loss")
        self.plotChart([i+1 for i in range(len(train_loss))],train_loss,Epoch_end,trainLoss_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end","Training loss")

        # Evaluate on train data
        trainMSE,trainBatchData = self.evaluate_plot(model, device, train_dl,num_classes)
        NUM_BATCHES_TRAIN = len(train_dl)
        doScatterPlot(NUM_BATCHES_TRAIN,self.batchSize,trainBatchData,self.DUMP_DIR,"train")

        # # Evaluate on validation data
        # validMSE,validBatchData = self.evaluate_plot(model, device, valid_dl,num_classes)
        # NUM_BATCHES_VALID = len(valid_dl)
        # doScatterPlot(NUM_BATCHES_VALID,self.batchSize,validBatchData,self.DUMP_DIR,"valid")

        # Evaluate on test data
        testMSE,testBatchData = self.evaluate_plot(model, device, test_dl,num_classes)
        NUM_BATCHES_TEST = len(test_dl)
        doScatterPlot(NUM_BATCHES_TEST,self.batchSize,testBatchData,self.DUMP_DIR,"test")
    
    def retrainModel_CV(self):
        # Setup device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Using {} device".format(device))
        
        # Setup 
        num_classes = len(self.targets)
        
        # Load statistics
        if self.IS_STATS_AVAILABLE:
            with open(osp.join(self.DATA_DIR,'synthesis.pickle'),'rb') as f:
                numGatesAndLPStats = pickle.load(f)
            # with open(osp.join(self.DATA_DIR,'synthesisMeanStd.pickle'),'rb') as f:
            #     meanDict = pickle.load(f)
            with open(osp.join(self.DATA_DIR,'synthesisMean.pickle'),'rb') as f:
                meanDict = pickle.load(f)
            with open(osp.join(self.DATA_DIR,'synthesisStd.pickle'),'rb') as f:
                stdDict = pickle.load(f)
        else:
            print("\nNo pickle file found for number of gates")
            exit(0)
        
        # Load overall dataset
        crossvalDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][0])
        # crossvalDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,numGatesAndLPStats,meanDict,self.targets)])
        
        csvdata = pd.read_csv(osp.join(self.DATA_DIR,datasetDict[self.args.dataset][0]))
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
        train_loss_end = []
        valid_loss_end = []
        epochs_end = []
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
            
            # trainSS.transform = transforms.Compose([lambda data: addNormalizedTargets_orig(data,numGatesAndLPStats,meanDict,stdDict,self.targets)])
            # testSS.transform = transforms.Compose([lambda data: addNormalizedTargets_orig(data,numGatesAndLPStats,meanDict,stdDict,self.targets)])
            
            trainSS.transform = transforms.Compose([lambda data: addNormalizedTargets_orig(data,numGatesAndLPStats,meanDict,stdDict,self.targets)])
            testSS.transform = transforms.Compose([lambda data: addNormalizedTargets_orig(data,numGatesAndLPStats,meanDict,stdDict,self.targets)])
                       
            train_dl = DataLoader(trainSS,batch_size=self.batchSize,pin_memory=True,num_workers=4)
            test_dl = DataLoader(testSS,batch_size=self.batchSize,pin_memory=True,num_workers=4)
            
            # Define the model
            node_encoder = NodeEncoder(emb_dim=self.nodeEmbeddingDim)
            synthesis_encoder = SynthFlowEncoder(emb_dim=self.synthEncodingDim)

            model = SynthNet_mod2(node_encoder=node_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
            optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
            scheduler = ReduceLROnPlateau(optimizer, 'min',verbose=True)
            loss_fn = torch.nn.MSELoss()
            model = model.to(device)
            for param in model.parameters():
                param.requires_grad = False
            if self.args.eval_model == "Former":
                print("Former model loading...")
                model_load = SynthNet(node_encoder=node_encoder,synth_encoder=synthesis_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
                
                # Load model
                model_load.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_model_name), map_location=torch.device('cpu')))             
                model.gnn = model_load.gnn
                if self.args.FT_option == "Full":
                    print("Full layer loading...")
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
            elif self.args.eval_model == "Orig":
                print("Original model loading...")
                if self.args.FT_option == "Full":
                    print("Full layer loading...")
                    # Load model
                    model.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_model_name), map_location=torch.device('cpu')))   
                            
                elif self.args.FT_option == "Part":
                    print("Partial layer loading...")
                    model_load = SynthNet_mod(node_encoder=node_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
                    # Load model
                    model_load.load_state_dict(torch.load(os.path.join(self.DATA_DIR, self.load_model_name), map_location=torch.device('cpu')))             
                    model.gnn = model_load.gnn
            
            for param in model.parameters():
                param.requires_grad = True
            
            if self.args.Freeze_on:
                for param in model.gnn.parameters():
                    param.requires_grad = False

            # Monitor the loss parameters
            valid_curve = []
            train_loss = []
            ape05Conf = []
            ape95Conf = []
            validLoss_end = 0
            trainLoss_end = 0
            Epoch_end = 0

            for ep in range(1, self.num_epochs + 1):
                trainLoss = self.train(model, device, train_dl, optimizer, loss_fn, num_classes, 'train')

                validLoss = self.train(model, device, test_dl,optimizer, loss_fn, num_classes, 'valid')
                scheduler.step(validLoss)
                if len(valid_curve) == 0 or min(valid_curve) > validLoss:
                    # triggertimes += 1
                    # print('Trigger Times:', triggertimes)
                    # if triggertimes >= patience:
                    #     print('Early Stopping Triggered!')
                    torch.save(model.state_dict(), osp.join(self.DUMP_DIR, self.save_model_name + '_' + str(split)+'.pt'))
                    validLoss_end = validLoss
                    trainLoss_end = trainLoss
                    Epoch_end = ep
                valid_curve.append(validLoss)
                train_loss.append(trainLoss)
            
            # Update log
            valid_loss_end.append(validLoss_end)
            train_loss_end.append(trainLoss_end)
            epochs_end.append(Epoch_end)
            
            model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,self.save_model_name + '_' + str(split)+'.pt')))
            test_loss, mapeScore, maxapeScore, absPctErr = self.test(model, device, test_dl,loss_fn,num_classes,meanDict,stdDict)
            print(f"Split {split} TL/VL {trainLoss/validLoss:.4e} Test loss: log nMSE {test_loss:>4f} dnMAPE {mapeScore:>8f} dnMaxAPE {maxapeScore:>8f}")
            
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
            
            # Plot loss
            line=[]
            legend=[]
            plt.figure()
            line.append(plt.plot(np.log10(train_loss))[0])
            legend.append('training')
            line.append(plt.plot(np.log10(valid_curve))[0])
            legend.append('validation')
            line.append(plt.plot(epochs_end[-1],np.log10(test_loss),'rx')[0])
            plt.xlabel('epoch')
            plt.ylabel('loss (log10 nMSE)')
            plt.title(f'Split {split} Test loss: log nMSE {np.log10(test_loss):>4f} dnMAPE {mapeScore:>8f}')
            plt.savefig(self.DUMP_DIR+'/train-loss_&_val_curve_'+ str(split)+'.png')
            plt.close()
            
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
        if len(train_loss_end)>0:
            meanTLVLR=np.mean(np.array(train_loss_end)/np.array(valid_loss_end))
            print(f"Overall mean TL/VL {meanTLVLR:.4e}")

        plt.figure()
        plt.scatter(epochs_end,valid_loss_end)
        plt.xlabel('Epochs')
        plt.ylabel('Loss (nMSE)')
        plt.title('End Validation Curve')
        plt.savefig(os.path.join(self.DUMP_DIR,'plot_End_validation_curve.png'),bbox_inches='tight')

        plt.figure()
        plt.scatter(epochs_end,train_loss_end)
        plt.xlabel('Epochs')
        plt.ylabel('Loss (nMSE)')
        plt.title('End Train Loss')
        plt.savefig(os.path.join(self.DUMP_DIR,'plot_End_train_loss.png'),bbox_inches='tight')

        plt.figure()
        plt.scatter(epochs_end,test_loss_end)
        plt.xlabel('Epochs')
        plt.ylabel('Loss (nMSE)')
        plt.title('Test Loss')
        plt.savefig(os.path.join(self.DUMP_DIR,'plot_test_loss.png'),bbox_inches='tight')

        plt.figure()
        plt.scatter(epochs_end,mapeScore_end)
        plt.xlabel('Epochs')
        plt.ylabel('Loss (nMSE)')
        plt.title('MAPE')
        plt.savefig(os.path.join(self.DUMP_DIR,'plot_MAPE.png'),bbox_inches='tight')

        plt.figure()
        plt.scatter(epochs_end,maxapeScore_end)
        plt.xlabel('Epochs')
        plt.ylabel('Loss (nMSE)')
        plt.title('MaxAPE')
        plt.savefig(os.path.join(self.DUMP_DIR,'plot_MaxAPE.png'),bbox_inches='tight')

        
        dictionary = {'Epochs': epochs_end,
        'Train samples': train_samples_end,
        'Test samples' : test_samples_end,
        'Train loss end': train_loss_end,
        'Validation loss end': valid_loss_end,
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