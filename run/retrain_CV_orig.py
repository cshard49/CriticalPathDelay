import os

import argparse
from torch.optim.lr_scheduler import ReduceLROnPlateau
from model import *
from utils import *
from netlistDataset_modified import *

import torch.nn.functional as F
from torch_geometric.data import DataLoader
import numpy as np
from torchvision import transforms
from tqdm import tqdm
from torch.utils.data import random_split
import os.path as osp
import pickle
import sys
import struct
import io
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, ShuffleSplit

datasetDict =  {
    'set1' : ["train_data_set1.csv","test_data_set1.csv"],
}

DUMP_DIR = None
criterion = torch.nn.MSELoss()

def plotChart(x,y,xlabel,ylabel,leg_label,title):
    fig = plt.figure(figsize=(10,6))
    ax = fig.add_subplot(1, 1, 1)
    plt.plot(x,y, label=leg_label)
    leg = plt.legend(loc='best', ncol=2, shadow=True, fancybox=True)
    leg.get_frame().set_alpha(0.5)
    plt.xlabel(xlabel, weight='bold')
    plt.ylabel(ylabel, weight='bold')
    plt.title(title,weight='bold')
    plt.savefig(osp.join(DUMP_DIR,title+'.png'), fmt='png', bbox_inches='tight')

def train(model,device,dataloader,optimizer):
    epochLoss = 0
    model.train()
    for step, batch in enumerate(tqdm(dataloader, desc="Iteration",file=sys.stdout)):
        batch = batch.to(device)
        lbl = batch.target.reshape(-1, 1)
        optimizer.zero_grad()
        pred = model(batch)
        loss = criterion(pred,lbl)
        loss.backward()
        optimizer.step()
        epochLoss += loss.detach().item()
    return epochLoss


def evaluate(model, device, dataloader):
    model.eval()
    validLoss = 0
    with torch.no_grad():
        for step, batch in enumerate(tqdm(dataloader, desc="Iteration",file=sys.stdout)):
            batch = batch.to(device)
            pred = model(batch)
            lbl = batch.target.reshape(-1, 1)
            mseVal = mse(pred, lbl)
            validLoss += mseVal
    return validLoss

def evaluate_plot(model, device, dataloader):
    model.eval()
    totalMSE = 0
    batchData = []
    with torch.no_grad():
        for step, batch in enumerate(tqdm(dataloader, desc="Iteration",file=sys.stdout)):
            batch = batch.to(device)
            pred = model(batch)
            lbl = batch.target.reshape(-1, 1)
            desName = batch.desName
            synID = batch.synID
            predArray = pred.view(-1,1).detach().cpu().numpy()
            actualArray = lbl.view(-1,1).detach().cpu().numpy()
            batchData.append([predArray,actualArray,desName,synID])
            mseVal = mse(pred, lbl)
            totalMSE += mseVal

    return totalMSE,batchData


def trainModel_CV(cmdArgs):
    
    # Setup Parameters
    epochs = cmdArgs.epochs # 5000?
    training_samples = cmdArgs.training_samples # 300 or 5
    num_splits = cmdArgs.num_splits # 50
    # phase = cmdArgs.phase # 
    lr = cmdArgs.lr #0.001
    datasetChoice = cmdArgs.name_design # rocket, rocket_tiny, cnn, or1200
    MODEL_PATH = cmdArgs.model
    # targetLbl = args.target
    # ROOT_DIR = args.datadir #'~/OpenABC/datasets/OPENABC_DATASET2/'
    # global DUMP_DIR
    # DUMP_DIR = args.rundir #osp.join('/scratch/abc586/OpenABC-dataset/SynthV9_AND',RUN_DIR)
    targetLbl = cmdArgs.target # area or delay or node
    ROOT_DIR = '~/OpenABC/datasets/OPENABC_DATASET2/'
    global DUMP_DIR
    DUMP_DIR = cmdArgs.rundir #osp.join('/scratch/abc586/OpenABC-dataset/SynthV9_AND',RUN_DIR)
    
    # Hyperparameters
    # batchSize = args.batch_size #64
    batchSize = 64
    nodeEmbeddingDim = 3
    synthEncodingDim = 3
    # learningProblem = args.lp
    
    # PICKLE_FILE = '/home/dkoh2/OpenABC/tmp/designEmbedding.pickle'

    IS_STATS_AVAILABLE = True

    if not osp.exists(DUMP_DIR):
        os.mkdir(DUMP_DIR)

    # Setup Cross validation
    random_seed=100
    crossvalIter = StratifiedKFold(n_splits=num_splits)
    # crossvalIter = ShuffleSplit(n_splits=num_splits, test_size=(500-training_samples)/500, random_state=random_seed)
    torch.manual_seed(random_seed)

    crossvalDS=fullDS
    testDS=[]
    split = list(crossvalIter.split(crossvalDS)) 
    data_lengths = { 'train':len(split[0][0]), 'valid':len(split[0][1]), 'test':len(testDS) }
    print(f"Data split: training {data_lengths['train']} validation {data_lengths['valid']} test {data_lengths['test']}")

    # Setup data collector
    train_loss_end = []
    valid_loss_end = []
    epochs_end = []
    test_loss_end =[]
    mapeScore_end = []
    maxapeScore_end = []
    ape05ConfList = []
    ape95ConfList = []
    pct05List = []
    pct95List = []
    meanList = []
    stdList = []

    for split, (trainID,validID) in enumerate(crossvalIter.split(crossvalDS)):
        # Initialize subset samplers
        trainSS = torch.utils.data.SubsetRandomSampler(trainID)
        validSS = torch.utils.data.SubsetRandomSampler(validID)
        
        # Load train and test datasets (Need to edit)
        # trainDS = NetlistGraphDataset(root=ROOT_DIR,filePath=datasetDict[datasetChoice][0])
        # testDS = NetlistGraphDataset(root=ROOT_DIR,filePath=datasetDict[datasetChoice][1])        
        trainDL=torch.utils.data.DataLoader(crossvalDS,batch_size=batchSize,sampler=trainSS)
        validDL=torch.utils.data.DataLoader(crossvalDS,batch_size=batchSize,sampler=validSS)

        if IS_STATS_AVAILABLE:
            with open(osp.join(ROOT_DIR,'synthesisStatistics.pickle'),'rb') as f:
                targetStats = pickle.load(f)
        else:
            print("\nNo pickle file found for number of gates")
            exit(0)

        meanVarTargetDict = computeMeanAndVarianceOfTargets(targetStats,targetVar=targetLbl)

        trainDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStats,meanVarTargetDict,targetVar=targetLbl)])
        testDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,targetStats,meanVarTargetDict,targetVar=targetLbl)])

        num_classes = 1

        # Define the model
        synthFlowEncodingDim = trainDS[0].synVec.size()[0]*synthEncodingDim
        node_encoder = NodeEncoder(emb_dim=nodeEmbeddingDim)
        synthesis_encoder = SynthFlowEncoder(emb_dim=synthEncodingDim)
        
        model = SynthNet(node_encoder=node_encoder,synth_encoder=synthesis_encoder,n_classes=num_classes,synth_input_dim=synthFlowEncodingDim,node_input_dim=nodeEmbeddingDim)
        model.load_state_dict(torch.load(MODEL_PATH, map_location = torch.device('cpu')))

        # Define the model for embedding
        model_embed = SynthNet(node_encoder=node_encoder,synth_encoder=synthesis_encoder,n_classes=num_classes,synth_input_dim=synthFlowEncodingDim,node_input_dim=nodeEmbeddingDim)
    #    model_embed = SynthNet_embed(node_encoder=node_encoder,synth_encoder=synthesis_encoder,n_classes=num_classes,synth_input_dim=synthFlowEncodingDim,node_input_dim=nodeEmbeddingDim)
        model_embed.gnn = model.gnn         # Embedding the GNN layer into the embedding model

        #Freeze model parameters
        for param in model_embed.gnn.parameters():
            param.requires_grad = False

        optimizer = torch.optim.Adam(model_embed.parameters(),lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, 'min',verbose=True)
        device = getDevice()
        model_embed = model_embed.to(device)

        # Initialize the dataloaders
        train_dl = DataLoader(trainDS,shuffle=True,batch_size=batchSize,pin_memory=True,num_workers=4)
        valid_dl = DataLoader(testDS,shuffle=True,batch_size=batchSize,pin_memory=True,num_workers=4)
        test_dl = DataLoader(testDS,shuffle=True,batch_size=batchSize,pin_memory=True,num_workers=4)

        # Monitor the loss parameters
        valid_curve = []
        train_loss = []

        for ep in range(1, epochs + 1):
            print("\nEpoch [{}/{}]".format(ep, epochs))
            print("\nTraining..")
            trainLoss = train(model_embed, device, train_dl, optimizer)

            print("\nEvaluation..")
            validLoss = evaluate(model_embed, device, valid_dl)

            print({'Train loss': trainLoss,'Validation loss': validLoss})
            valid_curve.append(validLoss)
            train_loss.append(trainLoss)
            torch.save(model_embed.state_dict(), osp.join(DUMP_DIR, 'gcn-epoch-{}-val_loss-{:.3f}.pt'.format(ep, validLoss)))
            scheduler.step(validLoss)

        best_val_epoch = np.argmax(np.array(valid_curve))
        testAcc = evaluate(model_embed, device, test_dl)
        print("\nTest loss.. :"+str(testAcc))


        # Save training data for future plots
        with open(osp.join(DUMP_DIR,'valid_curve.pkl'),'wb') as f:
            pickle.dump(valid_curve,f)

        with open(osp.join(DUMP_DIR,'train_loss.pkl'),'wb') as f:
            pickle.dump(train_loss,f)

        ##### EVALUATION ######
        plotChart([i+1 for i in range(len(valid_curve))],valid_curve,"# Epochs","Loss","test_acc","Validation loss")
        plotChart([i+1 for i in range(len(train_loss))],train_loss,"# Epochs","Loss","train_loss","Training loss")

        # Evaluate on train data
        trainMSE,trainBatchData = evaluate_plot(model_embed, device, train_dl)
        NUM_BATCHES_TRAIN = len(train_dl)
        doScatterAndTopKRanking(NUM_BATCHES_TRAIN,batchSize,trainBatchData,meanVarTargetDict,DUMP_DIR,"train")

        # Evaluate on validation data
        validMSE,validBatchData = evaluate_plot(model_embed, device, valid_dl)
        NUM_BATCHES_VALID = len(valid_dl)
        doScatterAndTopKRanking(NUM_BATCHES_VALID,batchSize,validBatchData,meanVarTargetDict,DUMP_DIR,"valid")

        # Evaluate on test data
        testMSE,testBatchData = evaluate_plot(model_embed, device, test_dl)
        NUM_BATCHES_TEST = len(test_dl)
        doScatterAndTopKRanking(NUM_BATCHES_TEST,batchSize,testBatchData,meanVarTargetDict,DUMP_DIR,"test")


def parseCmdLineArgs():
    
    # Training settings
    parser = argparse.ArgumentParser(prog='retrain', description="GNN baselines on Synthesis Task Pytorch Geometric")
    parser.add_argument('--version', action='version', version='1.0.0')
    parser.add_argument('--name_design', required=True, default='rocket_tiny', type = str, choices = ['rocket','rocket_tiny', 'or1200', 'cnn'],help="Name of the design. Ex) rocket_tiny, or1200, cnn")
    parser.add_argument('--model', type=str, required=True,default="", help='Pre-trained GCN model name and location')
    parser.add_argument('--phase', required=True, default='pre', type = str, choices = ['pre','meta'],help="Phase for training. Ex) pre, meta")
    parser.add_argument('--crossvalidation', required=True, default=True, type = str, choices = ['True','False'],help="Whether or not to do cross-validation. True or False")
    parser.add_argument('--num_splits', required=True, default=50, type=int, help="Number of splits for cross-validation. Ex) 50")
    parser.add_argument('--epochs', required=True, default=3000, type=int, help="Number of epochs for retraining. Ex) 3000, 500")
    parser.add_argument('--training_samples', default=300, type=int, required=True, help="Number of samples used for retraining. Ex) 300, 150, 100, 50, 15, 5")
    parser.add_argument('--lr', required=True, default=1e-3, type=float, help="Learning Rate for the mtl_model. Ex) 1e-3")
    parser.add_argument('--rundir', type=str, required=True,default="", help='Output directory path to store result')
    parser.add_argument('--datadir', type=str, required=True, default="", help='Dataset directory containing processed dataset, train test split file csvs')
    parser.add_argument('--target', type=str, required=True, default="nodes", help='Target label (nodes/area/delay), default:"nodes"')
    # parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training (default: 64)')
    # parser.add_argument('--lp', type=int, default=1, help='Learning problem (QoR prediction: 1,Classification: 2)')

    
    return parser.parse_args()

def main():
    cmdArgs = parseCmdLineArgs()
    # trainModel(cmdArgs)
    if cmdArgs.crossvalidation == 'True':
        trainModel_CV(cmdArgs)
    elif cmdArgs.crossvalidation == 'False':
        trainModel(cmdArgs)

if __name__ == "__main__":
    main()

