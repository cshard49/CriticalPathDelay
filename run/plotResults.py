import os, sys, argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CAEML_PPA_LIB = os.environ["CAEML_PPA_LIB"] if "CAEML_PPA_LIB" in os.environ else "/home/dkoh2/Github/"
print("CAEML_PPA_LIB read from: " + CAEML_PPA_LIB)
sys.path.insert(0, CAEML_PPA_LIB)
from Embedding_Model.utils.confidencePercentile import confidenceResultPercentile

# Functions
def plotResult_base_SK(cmdArgs):
    # Setup Variables
    load_dir = cmdArgs.load_dir
    name_design = cmdArgs.name_design
    bins = np.linspace(0.01,0.4,40)

    num_samples,mean,std,min_conf,max_conf,act_min_cof,act_max_cof,act_min_cof_per,act_max_cof_per=[],[],[],[],[],[],[],[],[]

    LOAD_DIR = load_dir+'/Model_'+str(name_design)+'/Statistics'
    if not os.path.exists(load_dir+'/Statistics/Model_'+str(name_design)):
        os.mkdir(load_dir+'/Statistics/Model_'+str(name_design))
        
    mape_val = pd.read_csv(LOAD_DIR+'/Statistics.csv')
    # training_samples_end.append(mape_val["Train samples"])
    training_samples = np.mean(mape_val["Train samples"])
    test_samples = np.mean(mape_val["Test samples"])
    testLoss = np.mean(mape_val["Test loss"])
    maxape = np.mean(mape_val["MaxAPE"])
    
    if cmdArgs.model != 'Evaluate':
        epochs = np.mean(mape_val["Epochs"])
        trainLoss_end = np.mean(mape_val["Train loss end"])
        validLoss_end = np.mean(mape_val["Validation loss end"])
    
    # Plot MAPE
    bins2 = np.linspace(min(mape_val.MAPE),max(mape_val.MAPE),10)
    tmp_mean = np.mean(mape_val.MAPE)
    tmp_std = np.std(mape_val.MAPE)
    c1 = tmp_mean - 2*tmp_std
    c2 = tmp_mean + 2*tmp_std
    val1, frac1 = confidenceResultPercentile(mape_val.MAPE.tolist(), 0.04) 
    val2, frac2 = confidenceResultPercentile(mape_val.MAPE.tolist(), 0.96) 
    plt.figure()
    height,__,__ = plt.hist(mape_val.MAPE,bins2,label=training_samples)
    # plt.fill_betweenx([0,height.max()],c1,c2,color='g',alpha = 0.1,label='Confidence interval')
    # plt.fill_betweenx([0,height.max()],val1,val2,color='y',alpha = 0.3,label='Confidence interval')
    plt.axvline(tmp_mean, color='k', linestyle='dashed', linewidth=1, label='Mean')
    plt.legend(loc='upper right')
    plt.xlabel('APE')
    plt.title('MAPE_'+str(name_design))
    plt.savefig(os.path.join(load_dir+'/Statistics/Model_'+str(name_design)+'/plot_MAPE_'+str(name_design)+'.png'),bbox_inches='tight')
    plt.close()

    num_samples.append(mape_val.MAPE)
    mean.append(tmp_mean)
    std.append(tmp_std)
    min_conf.append(c1)
    max_conf.append(c2)
    act_min_cof.append(val1)
    act_max_cof.append(val2)
    act_min_cof_per.append(100*frac1)
    act_max_cof_per.append(100*frac2)

    if cmdArgs.model != 'Evaluate':
        dictionary = {
            'Epochs_mean': epochs,
            'Training samples_mean': training_samples,
            'Test samples_mean': test_samples,
            'Train loss end_mean': trainLoss_end,
            'Validation loss end_mean': validLoss_end,
            'Test loss_mean': testLoss,
            'MAPE_mean': mean,
            'MaxAPE_mean':maxape,
            'Target MAPE_mean': mean,
            'Target MAPE_std': std,
            'minimum_confidence_interval_actual': act_min_cof,
            'maximum_confidence_interval_actual': act_max_cof,
            'minimum_confidence_interval': min_conf,
            'maximum_confidence_interval': max_conf
        } 
    else:
        dictionary = {
            'Training samples_mean': training_samples,
            'Test samples_mean': test_samples,
            'Test loss_mean': testLoss,
            'MAPE_mean': mean,
            'MaxAPE_mean':maxape,
            'Target MAPE_mean': mean,
            'Target MAPE_std': std,
            'minimum_confidence_interval_actual': act_min_cof,
            'maximum_confidence_interval_actual': act_max_cof,
            'minimum_confidence_interval': min_conf,
            'maximum_confidence_interval': max_conf
        } 
    
    dataframe = pd.DataFrame(dictionary) 
    dataframe.to_csv(load_dir+'/Statistics/Model_'+str(name_design)+'/Stats_'+str(name_design)+'.csv')

def parseArgs():
    parser = argparse.ArgumentParser(prog='retrain', description="retrain model with specific phase")
    parser.add_argument('--name_design', required=True, default='rocket_tiny', type = str,help="Name of the design. Ex) rocket_tiny, or1200, cnn")
    parser.add_argument('--load_dir', type=str, required=True, help="Load Dir")
    parser.add_argument('--model', required=True, default='Base', type = str, choices = ['Base','Evaluate','Retrain','Meta'],help="Model for training.")

    return parser.parse_args()

def main():
    cmdArgs = parseArgs()
    # trainModel(cmdArgs)
    # if cmdArgs.num_dir == 'Multi':
    #     print("For Multiple Directories")
    #     plotResult_multi(cmdArgs)
    # elif cmdArgs.num_dir == 'Single':
    #     print("For Single Directories")
    #     plotResult_single(cmdArgs)
    # elif cmdArgs.num_dir == 'Base':
    print("For Single Directories")
    plotResult_base_SK(cmdArgs)

if __name__ == '__main__':
    main()