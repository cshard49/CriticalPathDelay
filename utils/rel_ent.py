import os, sys, argparse
import pandas as pd
import math
import numpy as np
# from scipy.special import rel_entr
from scipy.stats import wasserstein_distance,zscore

def cal_ent(pk,qk,base):
    ent = 0
    for i in range(base):
        if pk[i] == 0 or qk[i] == 0:
            continue
        else:
            tmp = pk[i]*math.log10(pk[i]/qk[i])
            ent += tmp
    
    return ent

def round_up(num,decimal_place = 0):
    factor = 10 ** decimal_place
    tmp = None
    if num == num:
        tmp = math.ceil(num * factor) / factor
    else:
        tmp = None
    return tmp

    
def wass_dist(norm):
    
    datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/mongo_data_minimal_final_route_Statistics.csv')
    design_list = datadict['circuit'].tolist()
    
    area_data = {}
    power_data = {}
    delay_data = {}
    
    area_norm = {}
    power_norm = {}
    delay_norm = {}
    
    area_mean = {}
    power_mean = {}
    delay_mean = {}
    
    area_max = {}
    power_max = {}
    delay_max = {}
    
    area_min = {}
    power_min = {}
    delay_min = {}
    
    area_entropy = {}
    delay_entropy = {}
    power_entropy = {}
    
    factor = 10 ** 3
    
    for d in design_list:
        tmp = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics','mongo_data_'+str(d)+'_route_Statistics.csv'))
        area_data[d] = tmp['total_area']
        power_data[d] = tmp['leakage_power']
        delay_data[d] = tmp['worst_arrival_time']

        area_mean[d] = np.mean(area_data[d])
        area_max[d] = np.max(area_data[d])
        area_min[d] = np.min(area_data[d])
        
        power_mean[d] = np.mean(area_data[d])
        power_max[d] = np.max(area_data[d])
        power_min[d] = np.min(area_data[d])
        
        delay_mean[d] = np.mean(area_data[d])
        delay_max[d] = np.max(area_data[d])
        delay_min[d] = np.min(area_data[d])
        
        if norm == '01':
            area_data[d] = [(x - area_min[d]) / (area_max[d] - area_min[d]) for x in area_data[d]]
            power_data[d] = [(x - power_min[d]) / (power_max[d] - power_min[d]) for x in power_data[d]]
            delay_data[d] = [(x - delay_min[d]) / (delay_max[d] - delay_min[d]) for x in delay_data[d]]
            
        elif norm == 'zscore':
            area_data[d] = zscore(area_data[d])
            power_data[d] = zscore(power_data[d])
            delay_data[d] = zscore(delay_data[d])
            
        area_entropy[d] = round_up(wasserstein_distance(area_data[design_list[0]],area_data[d]),3)
        delay_entropy[d] = round_up(wasserstein_distance(delay_data[design_list[0]],delay_data[d]),3)
        power_entropy[d] = round_up(wasserstein_distance(power_data[design_list[0]],power_data[d]),3)
        
    dictionary = {
        # 'Circuit': design_list,
        'Area': area_entropy,
        'Cpath': delay_entropy,
        # 'Csw': csw_entropy,
        'Pleak': power_entropy
        }

    dataframe = pd.DataFrame(dictionary,index=design_list) 
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/Wasserstein_'+norm+'.csv')

def wass_dist2():

    datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_minimal_final_route_Statistics.csv')
    design_list = datadict['circuit'].tolist()
    
    area_data = {}
    power_data = {}
    delay_data = {}
    
    area_norm = {}
    power_norm = {}
    delay_norm = {}
    
    area_mean = {}
    power_mean = {}
    delay_mean = {}
    
    area_max = {}
    power_max = {}
    delay_max = {}
    
    area_min = {}
    power_min = {}
    delay_min = {}
    
    area_entropy = {}
    delay_entropy = {}
    power_entropy = {}
    
    factor = 10 ** 3
    
    for d in design_list:
        tmp = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics','mongo_data_'+str(d)+'_route_Statistics.csv'))
        area_data[d] = tmp['total_area']
        power_data[d] = tmp['leakage_power']
        delay_data[d] = tmp['worst_arrival_time']

        area_mean[d] = np.mean(area_data[d])
        area_max[d] = np.max(area_data[d])
        area_min[d] = np.min(area_data[d])
        
        power_mean[d] = np.mean(area_data[d])
        power_max[d] = np.max(area_data[d])
        power_min[d] = np.min(area_data[d])
        
        delay_mean[d] = np.mean(area_data[d])
        delay_max[d] = np.max(area_data[d])
        delay_min[d] = np.min(area_data[d])
        
        if norm == '01':
            area_data[d] = [(x - area_min[d]) / (area_max[d] - area_min[d]) for x in area_data[d]]
            power_data[d] = [(x - power_min[d]) / (power_max[d] - power_min[d]) for x in power_data[d]]
            delay_data[d] = [(x - delay_min[d]) / (delay_max[d] - delay_min[d]) for x in delay_data[d]]
            
        elif norm == 'zscore':
            area_data[d] = zscore(area_data[d])
            power_data[d] = zscore(power_data[d])
            delay_data[d] = zscore(delay_data[d])
            
        area_entropy[d] = round_up(wasserstein_distance(area_data[design_list[0]],area_data[d]),3)
        delay_entropy[d] = round_up(wasserstein_distance(delay_data[design_list[0]],delay_data[d]),3)
        power_entropy[d] = round_up(wasserstein_distance(power_data[design_list[0]],power_data[d]),3)
        
    dictionary = {
        # 'Circuit': design_list,
        'Area': area_entropy,
        'Cpath': delay_entropy,
        # 'Csw': csw_entropy,
        'Pleak': power_entropy
        }

    dataframe = pd.DataFrame(dictionary,index=design_list) 
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/Wasserstein_'+norm+'.csv')

def wass_dist3():
    
    design = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_minimal_final_route_Statistics.csv'))
    design_list = design['circuit'].tolist()
    
    df = {
        'design':design_list,
        'area_floorplan2place':[],
        'area_place2cts':[],
        'area_cts2route':[],
        'cpath_floorplan2place':[],
        'cpath_place2cts':[],
        'cpath_cts2route':[],
        'pleak_floorplan2place':[],
        'pleak_place2cts':[],
        'pleak_cts2route':[]
    }
    
    for d in design_list:
        # tmp = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics','mongo_data_'+str(d)+'_route_Statistics.csv'))
        statsDict = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/designs/',str(d)+'_Statistics.csv'))
        
        area,cpath,pleak = [],[],[]
        area.append(statsDict.loc[(statsDict['phase']=='floorplan'),'total_area'].to_list())
        area.append(statsDict.loc[(statsDict['phase']=='place'),'total_area'].to_list())
        area.append(statsDict.loc[(statsDict['phase']=='cts'),'total_area'].to_list())
        area.append(statsDict.loc[(statsDict['phase']=='route'),'total_area'].to_list())
        
        cpath.append(statsDict.loc[(statsDict['phase']=='floorplan'),'worst_arrival_time'].to_list())
        cpath.append(statsDict.loc[(statsDict['phase']=='place'),'worst_arrival_time'].to_list())
        cpath.append(statsDict.loc[(statsDict['phase']=='cts'),'worst_arrival_time'].to_list())
        cpath.append(statsDict.loc[(statsDict['phase']=='route'),'worst_arrival_time'].to_list())
        
        pleak.append(statsDict.loc[(statsDict['phase']=='floorplan'),'leakage_power'].to_list())
        pleak.append(statsDict.loc[(statsDict['phase']=='place'),'leakage_power'].to_list())
        pleak.append(statsDict.loc[(statsDict['phase']=='cts'),'leakage_power'].to_list())
        pleak.append(statsDict.loc[(statsDict['phase']=='route'),'leakage_power'].to_list())
        
        df['area_floorplan2place'].append(round_up(wasserstein_distance(np.array(area[0]),np.array(area[1])),5))
        df['area_place2cts'].append(round_up(wasserstein_distance(np.array(area[1]),np.array(area[2])),5))
        df['area_cts2route'].append(round_up(wasserstein_distance(np.array(area[2]),np.array(area[3])),5))
        df['cpath_floorplan2place'].append(round_up(wasserstein_distance(np.array(cpath[0]),np.array(cpath[1])),10))
        df['cpath_place2cts'].append(round_up(wasserstein_distance(np.array(cpath[1]),np.array(cpath[2])),10))
        df['cpath_cts2route'].append(round_up(wasserstein_distance(np.array(cpath[2]),np.array(cpath[3])),10))
        df['pleak_floorplan2place'].append(round_up(wasserstein_distance(np.array(pleak[0]),np.array(pleak[1])),15))
        df['pleak_place2cts'].append(round_up(wasserstein_distance(np.array(pleak[1]),np.array(pleak[2])),15))
        df['pleak_cts2route'].append(round_up(wasserstein_distance(np.array(pleak[2]),np.array(pleak[3])),15))
        
        
    dataframe = pd.DataFrame(df,index=design_list) 
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/Wasserstein_between_stages.csv')

def parseArgs():
    
    # Parser setup
    parser = argparse.ArgumentParser(prog='rel_ent', description="Execution for relative entropy")
    
    # # Basic Parameters
    # parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Preliminary")
    # parser.add_argument('--norm', required = True, type = str, help = "The method to normalize the dataset. Ex) Norm_scale, Norm_mean")
    
    return parser.parse_args()

def main():
    # cmdArgs = parseArgs()
    # norm = cmdArgs.norm
    # wass_dist(cmdArgs.norm)
    # wass_dist2()
    wass_dist3()

if __name__ == '__main__':
    main()