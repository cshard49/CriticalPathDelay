import os,argparse
import numpy as np
import pandas as pd


# from eda_schema.dataset import Dataset
# from eda_schema.db import MongoDB

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


import warnings
warnings.filterwarnings('ignore')

def plot_data():
    path = '/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics'

    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()
    phase = ["floorplan","place","cts","route"]
    # netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
    #               'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
    #               'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
    #               'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
    #               'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005']

    datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_Statistics.csv')
    for d in design_name:
        area_list = []
        cpath_list = []
        plt.figure()
        plt.xlabel('Critical_Path_Delay')
        plt.ylabel('Total_Area')
        plt.title(str(d)+'_Critical_Path_vs_Total_Area')

        for n in netlist_id:

            for p in phase:
                tmp = datadict[(datadict['phase']==p)&(datadict['circuit']==d)&(datadict['netlist_id']==n)]
                # print(tmp)
                area_tmp = tmp.iloc[0]['total_area']
                cpath_tmp = tmp.iloc[0]['worst_arrival_time']
                # print(area_tmp)
                # print(cpath_tmp)
                area_list.append(area_tmp)
                cpath_list.append(cpath_tmp)
            
            plt.plot(cpath_list, area_list,ls = ':')

        # plt.legend(loc='upper right')
        plt.savefig(os.path.join(path,'plot_stats','cpath_vs_area_plot',str(d)+'_Critical_Path_vs_Total_Area_partial.png'))
        plt.close()

def plot_data2():
    path = '/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics'

    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()
    phase = ["floorplan","place","cts","route"]
    # netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
    #               'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
    #               'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
    #               'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
    #               'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005']

    datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_Statistics.csv')
    for d in design_name:
        plt.figure()
        plt.xlabel('Stages')
        plt.ylabel('Total_Area')
        plt.title(str(d)+'_Stages_vs_Total_Area')
        for n in netlist_id:
            area_list = []
            for p in phase:
                tmp = datadict[(datadict['phase']==p)&(datadict['circuit']==d)&(datadict['netlist_id']==n)]
                area_tmp = tmp.iloc[0]['total_area']
                area_list.append(area_tmp)            
            plt.plot(phase, area_list,ls = ':')
        # plt.legend(loc='upper right')
        plt.savefig(os.path.join(path,'plot_stats','stages_vs_area_plot',str(d)+'_Stages_vs_Total_Area_partial.png'))
        plt.close()
        
        plt.figure()
        plt.xlabel('Stages')
        plt.ylabel('Critical_Path')
        plt.title(str(d)+'_Stages_vs_Critical_Path')
        for n in netlist_id:
            cpath_list = []
            for p in phase:
                tmp = datadict[(datadict['phase']==p)&(datadict['circuit']==d)&(datadict['netlist_id']==n)]
                cpath_tmp = tmp.iloc[0]['worst_arrival_time']
                cpath_list.append(cpath_tmp)
            
            plt.plot(phase, cpath_list,ls = ':')
        # plt.legend(loc='upper right')
        plt.savefig(os.path.join(path,'plot_stats','stages_vs_cpath_plot',str(d)+'_Stages_vs_Critical_Path_partial.png'))
        plt.close()

        plt.figure()
        plt.xlabel('Stages')
        plt.ylabel('Leakage_Power')
        plt.title(str(d)+'_Stages_vs_Leakage_Power')
        for n in netlist_id:
            pleak_list = []
            for p in phase:
                tmp = datadict[(datadict['phase']==p)&(datadict['circuit']==d)&(datadict['netlist_id']==n)]
                pleak_tmp = tmp.iloc[0]['leakage_power']
                pleak_list.append(pleak_tmp)
            
            plt.plot(phase, pleak_list,ls = ':')
        # plt.legend(loc='upper right')
        plt.savefig(os.path.join(path,'plot_stats','stages_vs_pleak_plot',str(d)+'_Stages_vs_Leakage_Power_partial.png'))
        plt.close()

def plot_box_data():
    # mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad")
    # dataset = Dataset(mongo_db_obj)
    path = '/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics'

    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    # column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()
    phase = ["floorplan","place","cts","route"]
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
                  'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
                  'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
                  'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
                  'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']
    # netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005']

    datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_Statistics.csv')
    for d in design_name:
        area_list = []
        cpath_list = []
        plt.figure()
        plt.ylabel('Critical_Path_Delay')
        plt.xlabel('Stage')
        plt.title(str(d)+'_Critical_Path_vs_Total_Area')

        for n in netlist_id:

            for p in phase:
                tmp = datadict[(datadict['phase']==p)&(datadict['circuit']==d)&(datadict['netlist_id']==n)]
                # print(tmp)
                area_tmp = tmp.iloc[0]['total_area']
                cpath_tmp = tmp.iloc[0]['worst_arrival_time']
                # print(area_tmp)
                # print(cpath_tmp)
                area_list.append(area_tmp)
                cpath_list.append(cpath_tmp)
            
            plt.plot(cpath_list, area_list,ls = ':')

        # plt.legend(loc='upper right')
        plt.savefig(os.path.join(path,'Boxplot',str(d)+'_Critical_Path_box_plot.png'))
        plt.close()

def plotBoxplot():
    design = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_minimal_final_route_Statistics.csv'))
    design_name = design['circuit'].tolist()
    
    phase = ["floorplan","place","cts","route"]
        
    for d in design_name:
        area_list,cpath_list,pleak_list  = [],[],[]
        area_mean_list,cpath_mean_list,pleak_mean_list  = [],[],[]
        for p in phase:
            datadict = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/designs',p,d+'_Statistics.csv'))
            datadict_numeric = datadict.apply(pd.to_numeric, errors='coerce')
            # print(datadict_numeric)
            # var = datadict_numeric.sum(axis=1)
            area_list.append(datadict_numeric['total_area'].tolist())
            cpath_list.append(datadict_numeric['worst_arrival_time'].tolist())
            pleak_list.append(datadict_numeric['leakage_power'].tolist())
            area_mean_list.append(np.mean(datadict_numeric['total_area'].tolist()))
            cpath_mean_list.append(np.mean(datadict_numeric['worst_arrival_time'].tolist()))
            pleak_mean_list.append(np.mean(datadict_numeric['leakage_power'].tolist()))
        
        plt.figure()
        plt.boxplot(area_list,labels=phase)
        plt.plot([1, 2, 3, 4],area_mean_list, marker='o', color='green')
        plt.xticks([1, 2, 3, 4], phase)
        plt.title(d+'_Boxplot')
        plt.xlabel('Phase')
        plt.ylabel('Total_Area')
        plt.savefig(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis','ppa_plot',d+'_area_Boxplot.png'),bbox_inches='tight')
        plt.close()
        
        plt.figure()
        plt.boxplot(cpath_list,labels=phase)
        plt.plot([1, 2, 3, 4],cpath_mean_list, marker='o', color='green')
        plt.xticks([1, 2, 3, 4], phase)
        plt.title(d+'_Boxplot')
        plt.xlabel('Phase')
        plt.ylabel('Worst_arrival_Time')
        plt.savefig(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis','ppa_plot',d+'_cpath_Boxplot.png'),bbox_inches='tight')
        plt.close()
        
        plt.figure()
        plt.boxplot(pleak_list,labels=phase)
        plt.plot([1, 2, 3, 4],pleak_mean_list, marker='o', color='green')
        plt.xticks([1, 2, 3, 4], phase)
        plt.title(d+'_Boxplot')
        plt.xlabel('Phase')
        plt.ylabel('Leakage_Power')
        plt.savefig(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis','ppa_plot',d+'_pleak_Boxplot.png'),bbox_inches='tight')
        plt.close()

def appendPlots():
    design = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_minimal_final_route_Statistics.csv'))
    design_name = design['circuit'].tolist()
    
    # phase = ["floorplan","place","cts","route"]
    
    # Load images
    for d in design_name:
        img1 = mpimg.imread(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/gates/statistics','plot',d+'_Boxplot.png'))
        img2 = mpimg.imread(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis','ppa_plot',d+'_area_Boxplot.png'))
        img3 = mpimg.imread(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis','ppa_plot',d+'_cpath_Boxplot.png'))
        img4 = mpimg.imread(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis','ppa_plot',d+'_pleak_Boxplot.png'))
    
        # Create 2x2 subplot
        # plt.figure()
        fig, axs = plt.subplots(2, 2, figsize=(10, 8))

        # Plot each image
        axs[0, 0].imshow(img1)
        # axs[0, 0].axis('off')
        # axs[0, 0].set_title('Plot 1')

        axs[0, 1].imshow(img2)
        # axs[0, 1].axis('off')
        # axs[0, 1].set_title('Plot 2')

        axs[1, 0].imshow(img3)
        # axs[1, 0].axis('off')
        # axs[1, 0].set_title('Plot 3')

        axs[1, 1].imshow(img4)
        # axs[1, 1].axis('off')
        # axs[1, 1].set_title('Plot 4')

        # Adjust layout
        # plt.tight_layout()
        plt.savefig(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis','ppa_plot',d+'_total_plot.png'),bbox_inches='tight')
        plt.close()

def ComparisonBoxplot():
    # design = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_minimal_final_route_Statistics.csv'))
    # design_name = design['circuit'].tolist()
    
    tmp_design = ['vga_lcd','ethernet','tv80','spi']
    
    phase = ["floorplan","place","cts","route"]
    colors = ['skyblue', 'lightgreen', 'salmon', 'plum']
    i = 0
    fig,ax = plt.subplots()    
    for d in tmp_design:
        cpath_list = []
        cpath_mean_list  = []
        for p in phase:
            datadict = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/designs',p,d+'_Statistics.csv'))
            datadict_numeric = datadict.apply(pd.to_numeric, errors='coerce')
            cpath_list.append(datadict_numeric['worst_arrival_time'].tolist())
            cpath_mean_list.append(np.mean(datadict_numeric['worst_arrival_time'].tolist()))
        
        
        ax.boxplot(cpath_list,label=d,patch_artist=True,
                    boxprops=dict(facecolor=colors[i], color=colors[i]),
                    capprops=dict(color=colors[i]),
                    whiskerprops=dict(color=colors[i]),
                    flierprops=dict(color=colors[i], markeredgecolor=colors[i]),
                    medianprops=dict(color=colors[i]),)
        ax.plot([1, 2, 3, 4],cpath_mean_list, marker='o',color = 'black')
        i +=1
    
    plt.xticks([1, 2, 3, 4], phase)
    plt.title('cpath_comparison_Boxplot')
    plt.xlabel('Phase')
    plt.ylabel('Worst_arrival_Time')
    ax.legend()
    # plt.legend(tmp_design,labelcolor=colors,loc='upper right')
    plt.savefig(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis','cpath_comparison_Boxplot.png'),bbox_inches='tight')
    plt.close()
        
def makeHist(cmdArgs):
    path = os.path.join(cmdArgs.home_dir,'results','pin2node_Lopera','GCN','cpath_cv','Statistics')
    datadict = pd.read_csv(os.path.join(path,'Graph_evaluate_Statistics.csv'))

    data_var = ['Train','Test']
    ppa_var = ['Area','Cdelay','Pleak']
    for d in data_var:
        for p in ppa_var:
            hist_data = datadict['Route_'+str(p)+'_MAPE_'+str(d)].tolist()
            bins = np.linspace(min(hist_data),max(hist_data),num=10)
            # Filter Nan and Inf
            # mask = np.isfinite(data).all(axis=1)
            # data = data[mask]

            tmp_mean,tmp_std,c1,c2 = [],[],[],[]
            tmp_mean.append(np.mean(hist_data))
            tmp_std.append(np.std(hist_data))
            c1.append(tmp_mean[-1] - 2*tmp_std[-1])
            c2.append(tmp_mean[-1] + 2*tmp_std[-1])
            plt.figure()
            height,__,__ = plt.hist(hist_data,bins,label=p)
            plt.fill_betweenx([0,height.max()],c1[-1],c2[-1],color='g',alpha = 0.1,label='Confidence interval')
            # plt.fill_betweenx([0,height.max()/2],ape05Conf[-1],ape95Conf[-1],color='y',alpha = 0.3,label=str(k_idx[i])+'Confidence interval actual')
            plt.axvline(tmp_mean[-1], color='k', linestyle='dashed', linewidth=1, label='Mean')
            plt.legend(loc='upper right')
            plt.xlabel('MAPE')
            plt.title('MAPE_Histogram')
            plt.savefig(os.path.join(path,d+'_'+p+'_MAPE_Histogram.png'),bbox_inches='tight')
            plt.close()

def plotdesHist():
    design = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_minimal_final_route_Statistics.csv'))
    design_name = design['circuit'].tolist()
    
    for d in design_name:
        datadict = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/designs','route',d+'_Statistics.csv'))
    

def parseCmdLineArgs():
    parser = argparse.ArgumentParser(prog='Pytorch-geometric data conversion', description="Circuit characteristics")
    parser.add_argument('--version',action='version', version='1.0.0')
    parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Github/Preliminary")

    return parser.parse_args()

def main():
    cmdArgs = parseCmdLineArgs()    
    # plot_data()
    # plot_data2()
    # plot_box_data()
    makeHist(cmdArgs)
    # ComparisonBoxplot()

if __name__ == '__main__':
    main()