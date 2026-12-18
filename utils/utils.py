from statistics import mean
from webbrowser import get
import torch
from sklearn.metrics import mean_squared_error,mean_absolute_error,mean_absolute_percentage_error
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import os,re
import pandas as pd
import numpy as np
from collections import defaultdict


# idc_list = {
#     'Area': 3, 'Cdelay': 4, 'Pleak': 7
# }

idc_list = {
    'floor_area':0, 'floor_delay':1, 'floor_pleak':2,
    'place_area':3, 'place_delay':4, 'place_pleak':5,
    'cts_area':6, 'cts_delay':7, 'cts_pleak':8,
    'route_area':9, 'route_delay':10, 'route_pleak':11
}

net_id_list = {
    'id-000001':0,'id-000002':1,'id-000003':2,'id-000004':3,'id-000005':4,'id-000006':5,'id-000007':6,'id-000008':7,'id-000009':8,'id-000010':9,
    'id-000011':10,'id-000012':11,'id-000013':12,'id-000014':13,'id-000015':14,'id-000016':15,'id-000017':16,'id-000018':17,'id-000019':18,'id-000020':19,
    'id-000021':20,'id-000022':21,'id-000023':22,'id-000024':23,'id-000025':24,'id-000026':25,'id-000027':26,'id-000028':27,'id-000029':28,'id-000030':29,
    'id-000031':30,'id-000032':31,'id-000033':32,'id-000034':33,'id-000035':34,'id-000036':35,'id-000037':36,'id-000038':37,'id-000039':38,'id-000040':39,
    'id-000041':40,'id-000042':41,'id-000043':42,'id-000044':43,'id-000045':44,'id-000046':45,'id-000047':46,'id-000048':47
}

edge_dict = {
    'rise_delay':0,
    'fall_delay':1
}

def addNormalizedTargets(data,targetStatsDict,meanDict,stdDict):
    sid = int(net_id_list[data.net_id[0]])
    desName = data.desname[0]
    normdict = {}
    
    targets = idc_list.keys()
    for des in targets:
        if not stdDict[desName][idc_list[des]] == 0:
            normdict[des] = torch.tensor([(targetStatsDict[desName][idc_list[des]][sid] - meanDict[desName][idc_list[des]]) / stdDict[desName][idc_list[des]]])
        else:
            normdict[des] = torch.tensor([0])
    
    listsize = list(normdict[des].size())
    tmp_data = torch.empty(size = (len(normdict),listsize[0]),dtype=torch.float32)
    
    i = 0
    for des in normdict.keys():
        tmp_data[i] = normdict[des]
        i +=1
    data.target = torch.t(tmp_data)
        # if not data.target:
        #     data.target = normdict[des]
        # else:
        #     data.target = torch.vstack((data.target,normdict[des]))
    
    # data.target = torch.t(data.target)

    return data

def denormalizeTargets(data,desname,meanDict,stdDict):
    # print(f'targets type {type(data)} shape {data.shape} x type {type(x)} shape {x.shape}')
    # Area = data[:,0]*SCALE_FACTORS['Area']
    # Cdelay = data[:,1]*SCALE_FACTORS['Cdelay']
    # Csw = data[:,2]*SCALE_FACTORS['csw']
    # Pleak = data[:,3]*SCALE_FACTORS['Pleak']
    denormdict = {}
    targets = idc_list.keys()
    for des in targets:
        denormdict[des] = []
    for j in range(data.size(0)):
        desName = desname[j][0]
        i = 0
        for des in targets:
            denormdict[des].append(data[j][i]*stdDict[desName][idc_list[des]] + meanDict[desName][idc_list[des]])
            i +=1
    
    
    # desName = data.desname[0]
    
        
    # i = 0
    # for des in targets:
    #     print(denormdict[des])
    #     print(data[:,i])
    #     print(stdDict[idc_list[des]])
    #     denormdict[des] = data[:,i]*stdDict[desName][idc_list[des]] + meanDict[desName][idc_list[des]]
    #     i += 1
    
    listsize = len(denormdict[des])
    tmp_data = torch.empty(size = (len(denormdict),listsize),dtype=torch.float32)
    # denormdict = torch.FloatTensor(denormdict)
    k = 0
    for des in denormdict.keys():
        tmp_data[k] = torch.tensor(denormdict[des])
        k +=1
    data = torch.t(tmp_data)
    
    # for des in denormdict.keys():
    #     data = torch.vstack((data,denormdict[des]))
    # data = data[len(targets):]
    # data = torch.t(data)
    
    return data

def denormalizeTargets_EGAT(data,desname,meanDict,stdDict):
    denormdict = {}
    targets = idc_list.keys()
    for des in targets:
        denormdict[des] = []
    for j in range(data.size(0)):
        desName = desname[j][0]
        i = 0
        for des in targets:
            denormdict[des].append(data[j][i]*stdDict[desName][idc_list[des]] + meanDict[desName][idc_list[des]])
            i +=1
    
    listsize = len(denormdict[des])
    tmp_data = torch.empty(size = (len(denormdict),listsize),dtype=torch.float32)
    # denormdict = torch.FloatTensor(denormdict)
    k = 0
    for des in denormdict.keys():
        tmp_data[k] = torch.tensor(denormdict[des])
        k +=1
    data = torch.t(tmp_data)
    
    # for des in denormdict.keys():
    #     data = torch.vstack((data,denormdict[des]))
    # data = data[len(targets):]
    # data = torch.t(data)
    
    return data


# def doScatterPlot(desnameList,actualDenorm,predictionDenorm,dumpDir,trainMode):
#     scatterPlotDF={}
#     targets = idc_list.keys()
#     for i in range(len(desnameList)):
#         for des in targets:
#             scatterPlotDF['pred_'+des] = predictionDenorm[:,idc_list[des]].tolist()
#             scatterPlotDF['actual_'+des] = actualDenorm[:,idc_list[des]].tolist()
            
            
#     scatterPlotDF['designs'] = [item for sublist in desnameList for item in sublist]
#     scatterPlotDF = pd.DataFrame(scatterPlotDF)
#     uniqueDesignList = scatterPlotDF.designs.unique()

#     for d in uniqueDesignList:
#         for des in targets:
#             designDF = scatterPlotDF[scatterPlotDF.designs == d]
#             designDF.plot.scatter(x='actual_'+des, y='pred_'+des, c='DarkBlue')
#             plt.plot([designDF['actual_'+des].min(), designDF['actual_'+des].max()],
#                      [designDF['actual_'+des].min(), designDF['actual_'+des].max()], color = 'black',linestyle='--')
#             # designDF.plot.line(x='actual_'+des, y='actual_'+des)
#             plt.title(d)
#             fileName = os.path.join(dumpDir,'Plot',"scatterPlot_"+trainMode,"scatterPlot_"+trainMode+"_"+d+"_"+des+".png")
#             #else:
#             #    fileName = os.path.join(dumpDir,"scatterPlot_test_"+d+".png")
#             plt.savefig(fileName,format='png',bbox_inches='tight')
#             plt.close()

def doScatterPlot(desnameList,actualDenorm,predictionDenorm,dumpDir,trainMode,split):
    scatterPlotDF={}
    targets = idc_list.keys()
    # for i in range(len(desnameList)):
    for des in targets:
        scatterPlotDF['pred_'+des] = predictionDenorm[:,idc_list[des]].tolist()
        scatterPlotDF['actual_'+des] = actualDenorm[:,idc_list[des]].tolist()
            
            
    scatterPlotDF['designs'] = [item for sublist in desnameList for item in sublist]
    scatterPlotDF = pd.DataFrame(scatterPlotDF)
    uniqueDesignList = scatterPlotDF.designs.unique()

    for d in uniqueDesignList:
        for des in targets:
            designDF = scatterPlotDF[scatterPlotDF.designs == d]
            designDF.plot.scatter(x='actual_'+des, y='pred_'+des, c='DarkBlue')
            plt.plot([designDF['actual_'+des].min(), designDF['actual_'+des].max()],
                     [designDF['actual_'+des].min(), designDF['actual_'+des].max()], color = 'black',linestyle='--')
            # designDF.plot.line(x='actual_'+des, y='actual_'+des)
            plt.title(d)
            fileName = os.path.join(dumpDir,'Plot',"scatterPlot_"+trainMode,"scatterPlot_"+trainMode+"_"+d+"_"+des+"_"+str(split)+".png")
            #else:
            #    fileName = os.path.join(dumpDir,"scatterPlot_test_"+d+".png")
            plt.savefig(fileName,format='png',bbox_inches='tight')
            plt.close()

def doScatterPlot_Edge(actualDenorm,predictionDenorm,dumpDir,trainMode,split):
    scatterPlotDF={}
    targets = edge_dict.keys()
    for des in targets:
        scatterPlotDF['pred_'+des] = predictionDenorm[:,edge_dict[des]].tolist()
        scatterPlotDF['actual_'+des] = actualDenorm[:,edge_dict[des]].tolist()
            
    scatterPlotDF = pd.DataFrame(scatterPlotDF)
    for des in targets:
        scatterPlotDF.plot.scatter(x='actual_'+des, y='pred_'+des, c='DarkBlue')
        plt.plot([scatterPlotDF['actual_'+des].min(), scatterPlotDF['actual_'+des].max()],
                    [scatterPlotDF['actual_'+des].min(), scatterPlotDF['actual_'+des].max()], color = 'black',linestyle='--')
        # designDF.plot.line(x='actual_'+des, y='actual_'+des)
        plt.title(des+' scatter plot')
        fileName = os.path.join(dumpDir,'Plot',"scatterPlot_"+trainMode,"scatterPlot_"+trainMode+"_"+des+"_"+str(split)+".png")
        #else:
        #    fileName = os.path.join(dumpDir,"scatterPlot_test_"+d+".png")
        plt.savefig(fileName,format='png',bbox_inches='tight')
        plt.close()

def plotHistogram(data,minapeScore,maxapeScore,ape05Conf,ape95Conf,DIR,split,num_classes,trainMode):
    bins = np.linspace(minapeScore,maxapeScore,num=10)
    # Filter Nan and Inf
    mask = np.isfinite(data).all(axis=1)
    data = data[mask]

    tmp_mean,tmp_std,c1,c2 = [],[],[],[]
    k_idx=list(idc_list.keys())
    for i in range(num_classes):
        tmp_mean.append(np.mean(data[:,i]))
        tmp_std.append(np.std(data[:,i]))
        c1.append(tmp_mean[-1] - 2*tmp_std[-1])
        c2.append(tmp_mean[-1] + 2*tmp_std[-1])
        plt.figure()
        height,__,__ = plt.hist(data[:,i],bins,label=str(k_idx[i]))
        plt.fill_betweenx([0,height.max()],c1[-1],c2[-1],color='g',alpha = 0.1,label=str(k_idx[i])+'Confidence interval')
        plt.fill_betweenx([0,height.max()/2],ape05Conf[-1],ape95Conf[-1],color='y',alpha = 0.3,label=str(k_idx[i])+'Confidence interval actual')
        plt.axvline(tmp_mean[-1], color='k', linestyle='dashed', linewidth=1, label=str(k_idx[i])+' Mean')
        plt.legend(loc='upper right')
        plt.xlabel('MAPE')
        plt.title('MAPE_Base_model_APE_'+str(k_idx[i])+'_Histogram')
        plt.savefig(os.path.join(DIR,'Plot/Hist/','Hist_'+trainMode,'plot_'+trainMode+'_Hisotgram_APE_'+str(split)+'_'+str(k_idx[i])+'.png'),bbox_inches='tight')
        plt.close()

def plotHistogram_Edge(data,minapeScore,maxapeScore,ape05Conf,ape95Conf,DIR,split,trainMode):
    bins = np.linspace(minapeScore,maxapeScore,num=10)
    # Filter Nan and Inf
    mask = np.isfinite(data).all(axis=1)
    data = data[mask]
    
    tmp_mean,tmp_std,c1,c2 = [],[],[],[]
    k_idx=['rise_delay','fall_delay']
    for i in range(2):
        tmp_mean.append(np.mean(data[:,i]))
        tmp_std.append(np.std(data[:,i]))
        c1.append(tmp_mean[-1] - 2*tmp_std[-1])
        c2.append(tmp_mean[-1] + 2*tmp_std[-1])
        plt.figure()
        height,__,__ = plt.hist(data[:,i],bins,label=str(k_idx[i]))
        plt.fill_betweenx([0,height.max()],c1[-1],c2[-1],color='g',alpha = 0.1,label=str(k_idx[i])+' Confidence interval')
        plt.fill_betweenx([0,height.max()/2],ape05Conf[-1],ape95Conf[-1],color='y',alpha = 0.3,label=str(k_idx[i])+' Confidence interval actual')
        plt.axvline(tmp_mean[-1], color='k', linestyle='dashed', linewidth=1, label=str(k_idx[i])+' Mean')
        plt.legend(loc='upper right')
        plt.xlabel('MAPE')
        plt.title('MAPE_Base_model_APE_'+str(k_idx[i])+'_Histogram')
        plt.savefig(os.path.join(DIR,'Plot/Hist/','Hist_'+trainMode,'plot_'+trainMode+'_Hisotgram_APE_'+str(split)+'_'+str(k_idx[i])+'.png'),bbox_inches='tight')
        plt.close()

def confidencePercentile(data,target,num_classes):
    '''Usage: value, fraction = confidencePercentile(data,target), 
    where [data] is the set of values 
    and [target] is the percentile target (between 0 and 1)
    Interpret the results as "[fraction] of the data is less than [value]"
    where [fraction] is between 0 and 1'''
    conf = []
    pct = []
    for i in range(num_classes):
        d,index=torch.sort(data.t()[i])
        increment=1/len(d)
        index=min(int(target/increment),len(d)-1)
        conf.append(d[index])
        pct.append(index*increment)
    return conf,pct

def confidencePercentile_Edge(data,target):
    '''Usage: value, fraction = confidencePercentile(data,target), 
    where [data] is the set of values 
    and [target] is the percentile target (between 0 and 1)
    Interpret the results as "[fraction] of the data is less than [value]"
    where [fraction] is between 0 and 1'''
    conf = []
    pct = []
    for i in range(2):
        d,index=torch.sort(data.t()[i])
        increment=1/len(d)
        index=min(int(target/increment),len(d)-1)
        conf.append(d[index])
        pct.append(index*increment)
    return conf,pct

def confidenceResultPercentile(data,num_classes):
    '''Usage: value, fraction = confidencePercentile(data,target), 
    where [data] is the set of values 
    and [target] is the percentile target (between 0 and 1)
    Interpret the results as "[fraction] of the data is less than [value]"
    where [fraction] is between 0 and 1'''
    d=data.copy()
    increment=1/len(d)
    d.sort()
    index=min(int(num_classes/increment),len(d)-1)
    return d[index],index*increment

def plotChart(DUMP_DIR,x,y,x1,y1,xlabel,ylabel,leg_label,leg_label1,title):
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
        plt.savefig(os.path.join(DUMP_DIR,'Plot',title+'.png'), format='png', bbox_inches='tight')
        plt.close()

def save_stats(dictionary,absPctErr,desnameList,actualDenorm, predictionDenorm,mode,target):
    # Save Stats for GNN
    # mode: Train & Test
    # target: Graph & Edge
    dictionary['MAPE_'+mode+'_'+target] = torch.mean(absPctErr).item()
    dictionary['MaxAPE_'+mode+'_'+target] = absPctErr.max().item()
    
    if target =='Graph':
        dictionary['Floor_Area_MAPE_'+mode] = np.mean(np.array(absPctErr[:,0]))
        dictionary['Floor_Cdelay_MAPE_'+mode] = np.mean(np.array(absPctErr[:,1]))
        dictionary['Floor_Pleak_MAPE_'+mode] = np.mean(np.array(absPctErr[:,2]))
        dictionary['Place_Area_MAPE_'+mode] = np.mean(np.array(absPctErr[:,3]))
        dictionary['Place_Cdelay_MAPE_'+mode] = np.mean(np.array(absPctErr[:,4]))
        dictionary['Place_Pleak_MAPE_'+mode] = np.mean(np.array(absPctErr[:,5]))
        dictionary['Cts_Area_MAPE_'+mode] = np.mean(np.array(absPctErr[:,6]))
        dictionary['Cts_Cdelay_MAPE_'+mode] = np.mean(np.array(absPctErr[:,7]))
        dictionary['Cts_Pleak_MAPE_'+mode] = np.mean(np.array(absPctErr[:,8]))
        dictionary['Route_Area_MAPE_'+mode] = np.mean(np.array(absPctErr[:,9]))
        dictionary['Route_Cdelay_MAPE_'+mode] = np.mean(np.array(absPctErr[:,10]))
        dictionary['Route_Pleak_MAPE_'+mode] = np.mean(np.array(absPctErr[:,11]))
        
        data_by_design = defaultdict(lambda: {'preds': [], 'trues': []})
        desnameList = [item for sublist in desnameList for item in sublist]
        for d, p, t in zip(desnameList, predictionDenorm, actualDenorm):
            data_by_design[d]['preds'].append(p)
            data_by_design[d]['trues'].append(t)

        # Compute MAPE per design (sorted by name)
        for d in sorted(data_by_design.keys()):
            p = torch.stack(data_by_design[d]['preds'])
            t = torch.stack(data_by_design[d]['trues'])
            mape = torch.mean(torch.abs((t - p) / t),dim=0)
            dictionary['Floor_'+str(d)+'_Area_MAPE_'+mode+'_'+target] = mape[0].item()
            dictionary['Floor_'+str(d)+'_Cdelay_MAPE_'+mode+'_'+target] = mape[1].item()
            dictionary['Floor_'+str(d)+'_Pleak_MAPE_'+mode+'_'+target] = mape[2].item()
            dictionary['Place_'+str(d)+'_Area_MAPE_'+mode+'_'+target] = mape[3].item()
            dictionary['Place_'+str(d)+'_Cdelay_MAPE_'+mode+'_'+target] = mape[4].item()
            dictionary['Place_'+str(d)+'_Pleak_MAPE_'+mode+'_'+target] = mape[5].item()
            dictionary['Cts_'+str(d)+'_Area_MAPE_'+mode+'_'+target] = mape[6].item()
            dictionary['Cts_'+str(d)+'_Cdelay_MAPE_'+mode+'_'+target] = mape[7].item()
            dictionary['Cts_'+str(d)+'_Pleak_MAPE_'+mode+'_'+target] = mape[8].item()
            dictionary['Route_'+str(d)+'_Area_MAPE_'+mode+'_'+target] = mape[9].item()
            dictionary['Route_'+str(d)+'_Cdelay_MAPE_'+mode+'_'+target] = mape[10].item()
            dictionary['Route_'+str(d)+'_Pleak_MAPE_'+mode+'_'+target] = mape[11].item()
                        
        # dictionary['R2'] = r2.detach().cpu().numpy()
        # print(r2)
        if mode=='Test':
            y_mean = torch.mean(actualDenorm, dim=0, keepdim=True)

            # total sum of squares (TSS) and residual sum of squares (RSS)
            ss_tot = torch.sum((actualDenorm - y_mean) ** 2, dim=0)
            ss_res = torch.sum((actualDenorm - predictionDenorm) ** 2, dim=0)

            # R² per column
            r2_total = 1 - ss_res / ss_tot
            
            dictionary['Floor_Area_R2_Score_'+mode] = r2_total[0].item()
            dictionary['Floor_Cdelay_R2_Score_'+mode] = r2_total[1].item()
            dictionary['Floor_Pleak_R2_Score_'+mode] = r2_total[2].item()
            dictionary['Place_Area_R2_Score_'+mode] = r2_total[3].item()
            dictionary['Place_Cdelay_R2_Score_'+mode] = r2_total[4].item()
            dictionary['Place_Pleak_R2_Score_'+mode] = r2_total[5].item()
            dictionary['Cts_Area_R2_Score_'+mode] = r2_total[6].item()
            dictionary['Cts_Cdelay_R2_Score_'+mode] = r2_total[7].item()
            dictionary['Cts_Pleak_R2_Score_'+mode] = r2_total[8].item()
            dictionary['Route_Area_R2_Score_'+mode] = r2_total[9].item()
            dictionary['Route_Cdelay_R2_Score_'+mode] = r2_total[10].item()
            dictionary['Route_Pleak_R2_Score_'+mode] = r2_total[11].item()
            
            for d in sorted(data_by_design.keys()):
                p = torch.stack(data_by_design[d]['preds'])
                t = torch.stack(data_by_design[d]['trues'])
                # mape = torch.mean(torch.abs((t - p) / t),dim=0)
                y_mean = torch.mean(t, dim=0, keepdim=True)

                # total sum of squares (TSS) and residual sum of squares (RSS)
                ss_tot = torch.sum((t - y_mean) ** 2, dim=0)
                ss_res = torch.sum((t - p) ** 2, dim=0)

                # R² per column
                r2_per_col = 1 - ss_res / ss_tot
                
                dictionary['Floor_'+str(d)+'_Area_R2_score_'+mode+'_'+target] = r2_per_col[0].item()
                dictionary['Floor_'+str(d)+'_Cdelay_R2_score_'+mode+'_'+target] = r2_per_col[1].item()
                dictionary['Floor_'+str(d)+'_Pleak_R2_score_'+mode+'_'+target] = r2_per_col[2].item()
                dictionary['Place_'+str(d)+'_Area_R2_score_'+mode+'_'+target] = r2_per_col[3].item()
                dictionary['Place_'+str(d)+'_Cdelay_R2_score_'+mode+'_'+target] = r2_per_col[4].item()
                dictionary['Place_'+str(d)+'_Pleak_R2_score_'+mode+'_'+target] = r2_per_col[5].item()
                dictionary['Cts_'+str(d)+'_Area_R2_score_'+mode+'_'+target] = r2_per_col[6].item()
                dictionary['Cts_'+str(d)+'_Cdelay_R2_score_'+mode+'_'+target] = r2_per_col[7].item()
                dictionary['Cts_'+str(d)+'_Pleak_R2_score_'+mode+'_'+target] = r2_per_col[8].item()
                dictionary['Route_'+str(d)+'_Area_R2_score_'+mode+'_'+target] = r2_per_col[9].item()
                dictionary['Route_'+str(d)+'_Cdelay_R2_score_'+mode+'_'+target] = r2_per_col[10].item()
                dictionary['Route_'+str(d)+'_Pleak_R2_score_'+mode+'_'+target] = r2_per_col[11].item()
                                
    elif target == 'Edge':
        dictionary['Rise_delay_MAPE_'+mode] = np.mean(np.array(absPctErr[:,0]))
        dictionary['Fall_delay_MAPE_'+mode] = np.mean(np.array(absPctErr[:,0]))
        if mode=='Test':
            y_mean = torch.mean(actualDenorm, dim=0, keepdim=True)

            # total sum of squares (TSS) and residual sum of squares (RSS)
            ss_tot = torch.sum((actualDenorm - y_mean) ** 2, dim=0)
            ss_res = torch.sum((actualDenorm - predictionDenorm) ** 2, dim=0)

            # R² per column
            r2_total = 1 - ss_res / ss_tot
            
            dictionary['R2_Score_'+mode+'_rise_delay_'+target] = r2_total[0].item()
            dictionary['R2_Score_'+mode+'_fall_delay_'+target] = r2_total[1].item()
    
    return dictionary

def pick_highest_epoch_per_split(path):
    # rx = re.compile(r"^cpath_cv_(\d+)-epoch-(\d+)-val_loss-([0-9.]+)\.pt$")
    rx = re.compile(r"^cpath_cv_(\d+)-epoch-(\d+)-val_loss_graph-([0-9.]+)\-val_loss_edge-([0-9.]+)\.pt$")
    best = {}  # split -> dict(file, epoch, val_loss, mtime)

    for fname in os.listdir(path):
        m = rx.match(fname)
        if not m:
            continue

        split = int(m.group(1))
        # if split < 0 or split >= num_splits:
        #     continue

        epoch = int(m.group(2))
        # val_loss = float(m.group(3))
        full  = os.path.join(path, fname)
        mtime = os.path.getmtime(full)

        prev = best.get(split)
        if (
            prev is None
            or epoch > prev["epoch"]
            or (epoch == prev["epoch"] and mtime > prev["mtime"])
        ):
            best[split] = {"file": fname, "epoch": epoch, "mtime": mtime}

    # list of selected files (ordered by split)
    selected_files = [best[s]["file"] for s in sorted(best.keys())]
    return selected_files, best