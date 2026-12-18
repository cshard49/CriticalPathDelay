import os, torch, glob, fnmatch, heapq
import numpy as np
import pandas as pd

import networkx as nx
import matplotlib.patches as mpatches
from networkx.drawing.nx_agraph import graphviz_layout
from scipy.stats import wasserstein_distance,zscore
# from eda_schema.dataset import Dataset
# from eda_schema.db import MongoDB

import warnings
warnings.filterwarnings('ignore')

def dataset2csv_total():
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad")
    dataset = Dataset(mongo_db_obj)
    path = '/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics'

    netlists_data = mongo_db_obj.get_table_data("netlists")
    dataframe = pd.DataFrame(netlists_data) 
    dataframe.to_csv(os.path.join(path,'entity','mongo_data_netlists_Statistics.csv'))

    cell_metrics_data = mongo_db_obj.get_table_data("cell_metrics")
    dataframe = pd.DataFrame(cell_metrics_data) 
    dataframe.to_csv(os.path.join(path,'entity','mongo_data_cell_metrics_Statistics.csv'))

    area_metrics_data = mongo_db_obj.get_table_data("area_metrics")
    dataframe = pd.DataFrame(area_metrics_data) 
    dataframe.to_csv(os.path.join(path,'entity','mongo_data_area_Statistics.csv'))

    power_metrics_data = mongo_db_obj.get_table_data("power_metrics")
    dataframe = pd.DataFrame(power_metrics_data) 
    dataframe.to_csv(os.path.join(path,'entity','mongo_data_power_Statistics.csv'))

    critical_path_metrics_data = pd.read_csv(os.path.join(path,'entity','test.csv'))
    critical_path_metrics_data.to_csv(os.path.join(path,'entity','mongo_data_critical_path_Statistics.csv'))

    dataframe = pd.merge(netlists_data,cell_metrics_data,on=['circuit','netlist_id','phase'])
    dataframe = pd.merge(dataframe,area_metrics_data,on=['circuit','netlist_id','phase'])
    dataframe = pd.merge(dataframe,power_metrics_data,on=['circuit','netlist_id','phase'])
    dataframe = pd.merge(dataframe,critical_path_metrics_data,on=['circuit','netlist_id','phase'])
    dataframe.to_csv(os.path.join(path,'total','mongo_data_Statistics.csv'))

def dataset2csv():
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad")
    dataset = Dataset(mongo_db_obj)
    path = '/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics'
    
    phase = ["floorplan","place","cts","route"]
    # phase = ["floorplan"]
    
    for p in phase:
        netlists_data = mongo_db_obj.get_table_data("netlists", phase=p)
        dataframe = pd.DataFrame(netlists_data) 
        dataframe.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_netlists_Statistics.csv'))

        cell_metrics_data = mongo_db_obj.get_table_data("cell_metrics", phase=p)
        dataframe = pd.DataFrame(cell_metrics_data) 
        dataframe.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_cell_metrics_Statistics.csv'))

        area_metrics_data = mongo_db_obj.get_table_data("area_metrics", phase=p)
        dataframe = pd.DataFrame(area_metrics_data) 
        dataframe.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_area_Statistics.csv'))

        power_metrics_data = mongo_db_obj.get_table_data("power_metrics", phase=p)
        dataframe = pd.DataFrame(power_metrics_data) 
        dataframe.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_power_Statistics.csv'))

        # critical_path_metrics_data = mongo_db_obj.get_table_data("critical_path_metrics", phase=p)
        # dataframe = pd.DataFrame(critical_path_metrics_data) 
        # dataframe.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_critical_path_Statistics1.csv'))
        
        # critical_path_metrics_data = mongo_db_obj.get_table_data("timing_paths", phase=p,is_critical_path=True)
        # dataframe = pd.DataFrame(critical_path_metrics_data) 
        # dataframe.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_timing_paths_Statistics.csv'))
        # print(critical_path_metrics_data)
        # critical_path_metrics_data = mongo_db_obj.get_table_data("timing_points", phase=p)
        # dataframe = pd.DataFrame(critical_path_metrics_data) 
        # dataframe.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_timing_points_Statistics.csv'))
        
        
        critical_path_metrics_data_tmp = pd.read_csv(os.path.join(path,'entity','test.csv'))
        critical_path_metrics_data = critical_path_metrics_data_tmp[critical_path_metrics_data_tmp['phase']==p]
        critical_path_metrics_data.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_critical_path_Statistics.csv'))
        # critical_path_metrics_data2 = pd.read_csv(os.path.join(path,'entity','mongo_data_'+p+'_critical_path_Statistics2.csv'))
        # critical_path_metrics_data = pd.merge(critical_path_metrics_data1,critical_path_metrics_data2,on=['circuit','netlist_id','phase','startpoint','endpoint','worst_slack','no_of_slack_violations','total_negative_slack'])
        
        # key_to_delete = ['path_type','Unnamed: 0','worst_negative_slack','no_of_setup_violations','worst_setup_violation','total_setup_violation','no_of_hold_violations','worst_hold_violation','total_hold_violation']
        # for key in key_to_delete:
        #     del critical_path_metrics_data[key]
        # # del critical_path_metrics_data['path_type','Unnamed: 0','worst_negative_slack','no_of_setup_violations','worst_setup_violation','total_setup_violation','no_of_hold_violations','worst_hold_violation','total_hold_violation']
        # dataframe = pd.DataFrame(critical_path_metrics_data) 
        # dataframe.to_csv(os.path.join(path,'entity','mongo_data_'+p+'_critical_path_Statistics.csv'))

        dataframe = pd.merge(netlists_data,cell_metrics_data,on=['circuit','netlist_id','phase'])
        dataframe = pd.merge(dataframe,area_metrics_data,on=['circuit','netlist_id','phase'])
        dataframe = pd.merge(dataframe,power_metrics_data,on=['circuit','netlist_id','phase'])
        dataframe = pd.merge(dataframe,critical_path_metrics_data,on=['circuit','netlist_id','phase'])
        dataframe.to_csv(os.path.join(path,'total','mongo_data_'+p+'_Statistics.csv'))

    # netlists_data = mongo_db_obj.get_table_data("netlists", phase="route")
    # dataframe = pd.DataFrame(netlists_data) 
    # dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_netlists_Statistics.csv')

    # cell_metrics_data = mongo_db_obj.get_table_data("cell_metrics", phase="route")
    # dataframe = pd.DataFrame(cell_metrics_data) 
    # dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_cell_metrics_Statistics.csv')

    # area_metrics_data = mongo_db_obj.get_table_data("area_metrics", phase="route")
    # dataframe = pd.DataFrame(area_metrics_data) 
    # dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_area_Statistics.csv')

    # power_metrics_data = mongo_db_obj.get_table_data("power_metrics", phase="route")
    # dataframe = pd.DataFrame(power_metrics_data) 
    # dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_power_Statistics.csv')

    # # critical_path_metrics_data = mongo_db_obj.get_table_data("critical_path_metrics", phase="route")
    # # print(critical_path_metrics_data)
    # # critical_path_metrics_data = mongo_db_obj.get_table_data("timing_paths", phase="route",is_critical_path=True)
    # # dataframe = pd.DataFrame(critical_path_metrics_data) 
    # # dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_timing_points_Statistics.csv')
    
    # # tmp = mongo_db_obj.get_table_row("timing_points",phase="route",circuit="i2c")
    # # print(tmp.keys())
    
    # critical_path_metrics_data1 = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_critical_path_Statistics1.csv')
    # critical_path_metrics_data2 = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_critical_path_Statistics2.csv')
    # critical_path_metrics_data = pd.merge(critical_path_metrics_data1,critical_path_metrics_data2,on=['circuit','netlist_id','phase','startpoint','endpoint','worst_slack','no_of_slack_violations','total_negative_slack'])
    
    # key_to_delete = ['path_type','Unnamed: 0','worst_negative_slack','no_of_setup_violations','worst_setup_violation','total_setup_violation','no_of_hold_violations','worst_hold_violation','total_hold_violation']
    # for key in key_to_delete:
    #     del critical_path_metrics_data[key]
    # # del critical_path_metrics_data['path_type','Unnamed: 0','worst_negative_slack','no_of_setup_violations','worst_setup_violation','total_setup_violation','no_of_hold_violations','worst_hold_violation','total_hold_violation']
    # dataframe = pd.DataFrame(critical_path_metrics_data) 
    # dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_critical_path_Statistics.csv')

    # dataframe = pd.merge(netlists_data,cell_metrics_data,on=['circuit','netlist_id','phase'])
    # dataframe = pd.merge(dataframe,area_metrics_data,on=['circuit','netlist_id','phase'])
    # dataframe = pd.merge(dataframe,power_metrics_data,on=['circuit','netlist_id','phase'])
    # dataframe = pd.merge(dataframe,critical_path_metrics_data,on=['circuit','netlist_id','phase'])
    # dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_Statistics.csv')

def dataset2csv_minimal_final():
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad_minimal")
    dataset = Dataset(mongo_db_obj)

    netlists_data = mongo_db_obj.get_table_data("netlists", phase="route")
    dataframe = pd.DataFrame(netlists_data) 
    dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_netlists_Statistics.csv')

    cell_metrics_data = mongo_db_obj.get_table_data("cell_metrics", phase="route")
    dataframe = pd.DataFrame(cell_metrics_data) 
    dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_cell_metrics_Statistics.csv')

    area_metrics_data = mongo_db_obj.get_table_data("area_metrics", phase="route")
    dataframe = pd.DataFrame(area_metrics_data) 
    dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_area_Statistics.csv')

    power_metrics_data = mongo_db_obj.get_table_data("power_metrics", phase="route")
    dataframe = pd.DataFrame(power_metrics_data) 
    dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_power_Statistics.csv')

    critical_path_metrics_data = mongo_db_obj.get_table_data("critical_path_metrics", phase="route")
    dataframe = pd.DataFrame(critical_path_metrics_data) 
    dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_critical_path_Statistics.csv')

    dataframe = pd.merge(netlists_data,cell_metrics_data,on=['circuit','netlist_id','phase'])
    dataframe = pd.merge(dataframe,area_metrics_data,on=['circuit','netlist_id','phase'])
    dataframe = pd.merge(dataframe,power_metrics_data,on=['circuit','netlist_id','phase'])
    dataframe = pd.merge(dataframe,critical_path_metrics_data,on=['circuit','netlist_id','phase'])
    dataframe.to_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')

def dataset2csv_minimal_tmp():
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad")
    dataset = Dataset(mongo_db_obj)
    
    netlists_data = mongo_db_obj.get_table_data("nets", phase="route")
    dataframe = pd.DataFrame(netlists_data)
    dataframe.to_csv('nets.csv')

    netlist_graph = mongo_db_obj.get_graph_data("netlists","ac97_ctrl-id-000020-route")
    # dataframe = pd.DataFrame(netlists_data) 
    # dataframe.to_csv('tmp2.csv')
    df = pd.read_csv('nets.csv')
    df_mod = df.set_index("name")
    node = netlist_graph["nodes"][0]
    
    print(df_mod)
    print(df_mod[node])
    print(**df_mod[node])

def dataset2csv_design():
    # mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad")
    # dataset = Dataset(mongo_db_obj)
    
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
                  'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
                  'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
                  'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
                  'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048','id-000049']
    
    dataset = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_route_Statistics.csv')
    
    for d in design_name:
        dataframe = pd.DataFrame(columns=column_name)
        dataframe = dataset[dataset['circuit'] == d]
        del dataframe['Unnamed: 0']
    
        dataframe.to_csv(os.path.join('/home/dkoh2/Github/mongoDB','mongo_data_'+d+'_route_Statistics.csv'))

def datasetDivide():
    datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_Statistics.csv')
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()
    for design_name in design_name:
        filtered_design = datadict[datadict['circuit']==design_name]
        del filtered_design['circuit']
        del filtered_design['Unnamed: 0']
        # filtered_design.drop(filtered_design.columns[[0,1]],axis=1)
        # print(filtered_design.columns)
        filtered_design.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/designs/'+design_name+'_Statistics.csv')
    
def graph_dict():
    # Prints Dict format of Graph
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad_minimal")
    netlists_data = mongo_db_obj.get_graph_data("netlists","simple_spi-id-000020-route")
    
    # Dict contains Key(ex: simple_spi-id-000020-route), Nodes, Edges, Node_types(PORT,GATE,INTERCONNECT), and _id
    print(netlists_data)
    # print(netlists_data["edges"])
    # print(netlists_data["nodes"])
    # print(netlists_data["node_types"])
    # print(netlists_data["key"])

def graph_netlist():
    # Graph netlist example
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad_minimal")
    dataset = Dataset(mongo_db_obj)
    netlist = dataset.load_netlist({'circuit': 'usb_phy', 'netlist_id': 'id-000020', 'phase': 'route'})
    for node in netlist.nodes:
        entity = netlist.nodes[node]["entity"]
        entity_type = netlist.nodes[node]["type"]
        if entity_type == "PORT" and entity.direction == "INPUT":
            print("Input port Entity (Capacitance)")
            print(entity.capacitance)
        if entity_type == "PORT" and entity.direction == "OUTPUT":
            print("Output port Entity (Capacitance)")
            print(entity.capacitance)
        if entity_type == "GATE":
            print("Gate Entity (Gate name)")
            print(entity.standard_cell)
        if entity_type == "INTERCONNECT":
            print("Interconnect Entity (Capacitance)")
            print(entity.capacitance)
            
    print("Design cpath metrics (worst_slack)")
    print(netlist.critical_path_metrics.worst_slack)
    print("Design cell metrics (no_of_total_cells)")
    print(netlist.cell_metrics.no_of_total_cells)
    print("Design area metrics (total_area)")
    print(netlist.area_metrics.total_area)
    print("Design power metrics (leakage_power)")
    print(netlist.power_metrics.leakage_power)
    
def graph_load_dataset():
    # df = pd.read_csv(os.path.join('/home/dkoh2','Github','mongoDB','mongo_data_minimal_final_route_Statistics.csv'))
    # for i in range(2,len(df['circuit'])):
    #     print(i) 
    # print(i for i in range(df['circuit']))
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad_minimal")
    
    # dataset = Dataset(mongo_db_obj)
    
    # dataset.load_standard_cells()
    # dataset.load_dataset()
    # circuit = '\''+df.loc[74,'circuit']+'\''
    # netlist_id = '\''+df.loc[74,'netlist_id']+'\''
    # print(circuit)
    # print(netlist_id)
    # netlist = dataset.load_netlist({'circuit': 'usb_phy', 'netlist_id': 'id-000020', 'phase': 'route'})
    
    dictionary = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics','mongo_data_minimal_final_route_Statistics.csv'))
    df = dictionary.iloc[0]
    arg = {'circuit': df['circuit'], 'netlist_id': df['netlist_id'], 'phase': 'route'}
    print("arg is: ")
    print(arg)
    netlist_key_str = "-".join(arg.values())
    print("key for graph data is: ")
    print(netlist_key_str)
    netlist_graph = mongo_db_obj.get_graph_data("netlists", netlist_key_str)
    # kwargs = {'circuit': 'usb_phy', 'netlist_id': 'id-000020', 'phase': 'route', 'name': '_616_'}
    # for edge in netlist_graph["edges"]:
    edge = netlist_graph["edges"][2000]
    print("source node for first edge is: "+edge[0])
    print("target node for first edge is: "+edge[1])
    arg["name"] = edge[0]
    pin_data = mongo_db_obj.get_table_data("timing_points", **arg)
    if pin_data.empty:
        print("No slew data for this node")
    else:
        print("Table data for source edge is: ")
        print(pin_data)
        print("Slew data for source edge is: ")
        print(pin_data["slew"])
        print("First slew data for source edge is: ")
        print(pin_data['slew'].iloc[0])
        tmp = np.mean(pin_data['slew'])
        print("mean slew of the edge is: ")
        print(tmp)
        print(type(tmp))
    df = dictionary.iloc[3]
    arg = {'circuit': df['circuit'], 'netlist_id': df['netlist_id'], 'phase': 'route'}
    pin_data = mongo_db_obj.get_table_data("timing_points", **arg)
    print("maximum value for slew is:")
    print((pin_data['slew']))
    
    # timing_point_entity = netlist.timing_paths[("_616_", "_684_")]
    # print(timing_point_entity.nodes)
    # print(timing_point_entity.edges)
    
    
    # for edge in netlist.edges:
    #     if netlist.timing_paths[(edge[0],edge[1])]:
    #         print(edge)
    # print(netlist.timing_paths[("_616_", "_684_")])
    # netlist = dataset.load_netlist({'circuit': df.loc[0,'circuit'], 'netlist_id': df.loc[0,'netlist_id'], 'phase': 'route'})
    # print("netlist data loaded")
    # for node in netlist.nodes:
    #     entity = netlist.nodes[node]["entity"]
    #     entity_type = netlist.nodes[node]["type"]
    #     if entity_type == "GATE":
    #         print("Gate Entity (Gate name)")
    #         print(entity.standard_cell)
    #         print("Cell Entity (leakage_power_provided)")
    #         print(dataset.standard_cells[entity.standard_cell].leakage_power_provided)
            
    # for (source,target) in netlist.edges:
    #     # print("source is "+source+" and target is "+target)
    #     source_entity = netlist.nodes[source]["entity"]
    #     source_entity_type = netlist.nodes[source]["type"]
        
    #     if netlist.timing_paths[(source,target)] is not None:
    #         print("Gate Entity ")
    # print(netlist.timing_paths)
    # for edge in netlist.edges:
    #     print("source is "+edge[0]+" and target is "+edge[1])

def trainModel():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using {} device".format(device))
    
    # Load train and test datasets
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad_minimal")
    dataset = Dataset(mongo_db_obj)
    
    trainDS = dataset.load_netlist({'circuit': ['usb_phy','vga_lcd'], 'netlist_id': ['id-000020','id-000020'], 'phase': ['route','route']})

    
    # trainDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][0])
    # testDS = NetlistGraphDataset(root=self.DATA_DIR,filePath=datasetDict[self.args.dataset][1])

    # # Load data statistics
    # if self.IS_STATS_AVAILABLE:
    #     with open(osp.join(self.DATA_DIR,'statistics.pickle'),'rb') as f:
    #         statistics = pickle.load(f)
    #     with open(osp.join(self.DATA_DIR,'graphData.pickle'),'rb') as f:
    #         graphData = pickle.load(f)
    # else:
    #     print("\nNo file found for number of gates")
    #     exit(0)
        
    # # for target in self.targets:
    # # meanVarNodesDict = computeMeanAndVarianceOfTargets(numGatesAndLPStats,targetVar=self.targets)
    # trainDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,statistics,graphData,self.targets)])
    # testDS.transform = transforms.Compose([lambda data: addNormalizedTargets(data,statistics,graphData,self.targets)])
        
    # loss_fn = torch.nn.MSELoss()
    # num_classes = len(self.targets)
    # dictionary = {}

    # # Define the model
    # node_encoder = NodeEncoder(emb_dim=self.nodeEmbeddingDim)
    # # synthesis_encoder = SynthFlowEncoder(emb_dim=synthEncodingDim)

    # model = SynthNet_mod(node_encoder=node_encoder,n_classes=num_classes,node_input_dim=self.nodeEmbeddingDim)
    # optimizer = torch.optim.Adam(model.parameters(),lr=self.learning_rate)
    # scheduler = ReduceLROnPlateau(optimizer, 'min',verbose=True)
            
    # model = model.to(device)

    # # Split the training data into training and validation dataset
    # # training_validation_samples = [int(0.8*len(trainDS)),len(trainDS)-int(0.8*len(trainDS))]
    # # train_DS,valid_DS = random_split(trainDS,training_validation_samples)


    # # Initialize the dataloaders
    # # train_dl = DataLoader(train_DS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
    # # valid_dl = DataLoader(valid_DS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
    # train_dl = DataLoader(trainDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)
    # test_dl = DataLoader(testDS,shuffle=True,batch_size=self.batchSize,pin_memory=True,num_workers=4)


    # # Monitor the loss parameters
    # valid_curve = []
    # train_loss = []


    # for ep in range(1, self.num_epochs + 1):
    #     print("\nEpoch [{}/{}]".format(ep, self.num_epochs))
    #     print("\nTraining..")
    #     trainLoss = self.train(model, device, train_dl, optimizer, loss_fn, num_classes, 'train')

    #     print("\nEvaluation..")
    #     validLoss = self.train(model, device, train_dl,optimizer, loss_fn, num_classes, 'test')
    #     scheduler.step(validLoss)
    #     print({'Train loss': trainLoss,'Validation loss': validLoss})
    #     if len(valid_curve) == 0 or min(valid_curve) > validLoss:
    #         # triggertimes += 1
    #         # print('Trigger Times:', triggertimes)
    #         # if triggertimes >= patience:
    #         #     print('Early Stopping Triggered!')
    #         torch.save(model.state_dict(), osp.join(self.DUMP_DIR, '{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.args.dataset, ep, validLoss)))
    #         # epochs_stop = t+1
    #         # valid_loss_stop = validLoss
    #         # train_loss_stop = trainLoss
    #         validLoss_end = validLoss
    #         trainLoss_end = trainLoss
    #         Epoch_end = ep
    #     # elif ep == self.num_epochs :
    #     #     torch.save(model.state_dict(), osp.join(self.DUMP_DIR, 'gcn-epoch-{}-val_loss-{:.3f}.pt'.format(ep, validLoss)))
    #     #     Epoch_end = ep
    #     valid_curve.append(validLoss)
    #     train_loss.append(trainLoss)
    
    # model.load_state_dict(torch.load(os.path.join(self.DUMP_DIR,'{}-epoch-{}-val_loss-{:.3f}.pt'.format(self.args.dataset, Epoch_end, validLoss_end))))
    # # best_val_epoch = np.argmax(np.array(valid_curve))
    # test_loss, mapeScore, maxapeScore, absPctErr = self.test(model, device, test_dl,loss_fn,num_classes,meanDict)
    # # test_loss = self.test(model, device, test_dl,loss_fn,num_classes)
    # print("\nTest loss.. :"+str(test_loss))
    
    # dictionary['Epochs'] = Epoch_end
    # dictionary['Train samples'] = len(pd.read_csv(osp.join(self.DATA_DIR,datasetDict[self.args.dataset][0])))
    # dictionary['Test samples'] = len(pd.read_csv(osp.join(self.DATA_DIR,datasetDict[self.args.dataset][1])))
    # dictionary['Train loss end'] = trainLoss_end
    # dictionary['Validation loss end'] = validLoss_end
    # dictionary['Test loss end'] = test_loss
    # dictionary['MAPE'] = mapeScore.detach().cpu().numpy()
    # dictionary['MaxAPE'] = maxapeScore.detach().cpu().numpy()
    # if self.args.targets >= 1:
    #     dictionary[self.targets[0]+' MAPE'] = np.mean(np.array(absPctErr[:,0]))
    # if self.args.targets >= 2:
    #     dictionary[self.targets[1]+' MAPE'] = np.mean(np.array(absPctErr[:,1]))
    # if self.args.targets >= 3:
    #     dictionary[self.targets[2]+' MAPE'] = np.mean(np.array(absPctErr[:,2]))

    
    # dataframe = pd.DataFrame(dictionary,index=[0]) 
    # dataframe.to_csv(self.DUMP_DIR+'/Statistics.csv')

    # ##### EVALUATION ######
    # self.plotChart([i+1 for i in range(len(valid_curve))],valid_curve,Epoch_end,validLoss_end,"# Epochs","Loss (log10 nMSE)","valid_loss","valid_loss_end","Validation loss")
    # self.plotChart([i+1 for i in range(len(train_loss))],train_loss,Epoch_end,trainLoss_end,"# Epochs","Loss (log10 nMSE)","train_loss","train_loss_end","Training loss")

def graph_dump_dataset():
    mongo_db_obj = MongoDB(None, "iwls05_sky130_openroad_minimal")
    
    dataset = Dataset(mongo_db_obj)
    
    dataset.load_standard_cells()
    dataset.load_dataset()
    
    for key in dataset:
        print(key)
    
    
    # netlist = dataset.load_netlist({'circuit': 'usb_phy', 'netlist_id': 'id-000020', 'phase': 'route'})
    # for node in netlist.nodes:
    #     entity = netlist.nodes[node]["entity"]
    #     entity_type = netlist.nodes[node]["type"]
    #     if entity_type == "GATE":
    #         print("Gate Entity (Gate name)")
    #         print(entity.standard_cell)
    #         print("Cell Entity (leakage_power_provided)")
    #         print(dataset.standard_cells[entity.standard_cell].leakage_power_provided)

def pandas_example():
    df = pd.read_csv(os.path.join('/home/dkoh2','Github','mongoDB','mongo_data_route_Statistics.csv'))
    print(df.loc[0,'circuit'])
    print(df.loc[0,'netlist_id'])
    print(df.loc[0,'phase'])
    print(df.loc[0,'width'])
    print(df.loc[1,'circuit'])
    print(df.loc[1,'netlist_id'])
    print(df.loc[1,'phase'])
    print(df.loc[1,'width'])
    # print(type(df.loc[0,'circuit']))
    # for i in range(len(df['circuit'])):
    #     print(i)
    
def export2csv():
    # Connect to MongoDB
    client = pymongo.MongoClient("mongodb://localhost:27018/")
    db = client["iwls05_sky130_openroad"]
    collection = db["critical_path_metrics_tabular"]

    # Fetch the data from MongoDB collection
    arg = {"phase": "route"}
    data = list(collection.find(arg))

    # Convert the data to a DataFrame
    df = pd.DataFrame(data)

    # Drop the MongoDB '_id' field if it exists
    if '_id' in df.columns:
        df = df.drop('_id', axis=1)

    # Export the DataFrame to CSV
    df.to_csv("tmp.csv", index=False)

def generate_gnn_csv():
    # directory_path = '/home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node/processed'
    # home_dir = '/home/dkoh2/Github/Preliminary/dataset/pyG_data/my_orig/LUT_slew'
    # home_dir = ['/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_LUT_slew',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera']
    home_dir = ['/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node',
                '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera']
    # directory_path = home_dir+'/processed'
    file_pattern = ['*id-000030*.pt','*id-000031*.pt','*id-000032*.pt','*id-000033*.pt','*id-000034*.pt','*id-000035*.pt',
                    '*id-000036*.pt','*id-000037*.pt','*id-000038*.pt','*id-000039*.pt','*id-000040*.pt','*id-000041*.pt',
                    '*id-000042*.pt','*id-000043*.pt','*id-000044*.pt','*id-000045*.pt','*id-000046*.pt','*id-000047*.pt',
                    '*id-000048*.pt']  # Matches file1.txt, file2.txt, etc.
    # file_pattern2 = ['*id-000001*.pt','*id-000002*.pt','*id-000003*.pt','*id-000004*.pt','*id-000005*.pt','*id-000006*.pt',
    #                 '*id-00000*.pt','*id-000031*.pt','*id-000032*.pt','*id-000033*.pt','*id-000034*.pt','*id-000035*.pt',
    #                 '*id-000036*.pt','*id-000037*.pt','*id-000038*.pt','*id-000039*.pt','*id-000040*.pt','*id-000041*.pt',
    #                 '*id-000042*.pt','*id-000043*.pt','*id-000044*.pt','*id-000045*.pt','*id-000046*.pt','*id-000047*.pt',
    #                 '*id-000048*.pt']  # Matches file1.txt, file2.txt, etc.
    
    for hd in home_dir:
        directory_path = hd+'/processed'
        
        matching_files = []
        not_matching_files = []
        for filename in os.listdir(directory_path):
            for pattern in file_pattern:
                if fnmatch.fnmatch(filename, pattern):
                    matching_files.append(filename)
        for filename in os.listdir(directory_path):
            if filename not in matching_files:
                not_matching_files.append(filename)
        
        not_matching_files.remove('pre_filter.pt')
        not_matching_files.remove('pre_transform.pt')
        df1 = {'fileName':matching_files}
        dataframe = pd.DataFrame(df1) 
        dataframe.to_csv(hd+'/test1.csv',index=False)
        df2 = {'fileName':not_matching_files}
        dataframe = pd.DataFrame(df2) 
        dataframe.to_csv(hd+'/train1.csv',index=False)
    
    # matching_files = []
    # not_matching_files = []
    # for filename in os.listdir(directory_path):
    #     for pattern in file_pattern:
    #         if fnmatch.fnmatch(filename, pattern):
    #             matching_files.append(filename)
                
    # for filename in os.listdir(directory_path):
    #     if filename not in matching_files:
    #         not_matching_files.append(filename)
    
    # not_matching_files.remove('pre_filter.pt')
    # not_matching_files.remove('pre_transform.pt')
    
    # df1 = {'fileName':matching_files}
    # dataframe = pd.DataFrame(df1) 
    # dataframe.to_csv(home_dir+'/test_pin2node.csv',index=False)
    
    # df2 = {'fileName':not_matching_files}
    # dataframe = pd.DataFrame(df2) 
    # dataframe.to_csv(home_dir+'/train_pin2node.csv',index=False)
        
def generate_ppa_change_stats():
    path = '/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics'

    design = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_minimal_final_route_Statistics.csv')
    column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()
    phase = ["floorplan","place","cts","route"]
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
                  'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
                  'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
                  'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
                  'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']
    # netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005']

    datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_Statistics.csv')
    
    df2 = {
        'design':design_name,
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
    df3 = {
        'design':design_name,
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
    change_area_dict,change_cpath_dict,change_pleak_dict = {},{},{}
    for d in design_name:
        area_list,cpath_list,pleak_list  = [],[],[]
        for p in phase:
            # tmp = datadict[(datadict['phase']==p)&(datadict['circuit']==d)&(datadict['netlist_id']==n)]
            tmp = datadict[(datadict['phase']==p)&(datadict['circuit']==d)]
            # area_tmp = tmp.iloc[0]['total_area']
            area_tmp = tmp['total_area'].tolist()
            area_list.append(area_tmp)    
            # cpath_tmp = tmp.iloc[0]['worst_arrival_time']
            cpath_tmp = tmp['worst_arrival_time'].tolist()
            cpath_list.append(cpath_tmp) 
            # pleak_tmp = tmp.iloc[0]['leakage_power']
            pleak_tmp = tmp['leakage_power'].tolist()
            pleak_list.append(pleak_tmp)
            
        # print(area_list)
        change_area_dict[d]=[]
        change_cpath_dict[d]=[]
        change_pleak_dict[d]=[]
        for i in range(len(area_list)-1):
            change_area_dict[d].append(wasserstein_distance(area_list[i+1],area_list[i]))
            change_cpath_dict[d].append(wasserstein_distance(cpath_list[i+1],cpath_list[i]))
            change_pleak_dict[d].append(wasserstein_distance(pleak_list[i+1],pleak_list[i]))
        
        # df = {
        #     'netlist_id': netlist_id,
        #     'area_floorplan2place':[v[0] for v in change_area_dict.values()],
        #     'area_place2cts':[v[1] for v in change_area_dict.values()],
        #     'area_cts2route':[v[2] for v in change_area_dict.values()],
        #     'cpath_floorplan2place':[v[0] for v in change_cpath_dict.values()],
        #     'cpath_place2cts':[v[1] for v in change_cpath_dict.values()],
        #     'cpath_cts2route':[v[2] for v in change_cpath_dict.values()],
        #     'pleak_floorplan2place':[v[0] for v in change_pleak_dict.values()],
        #     'pleak_place2cts':[v[1] for v in change_pleak_dict.values()],
        #     'pleak_cts2route':[v[2] for v in change_pleak_dict.values()]
        # }
    # print(change_area_dict)
    # print(len(change_area_dict))
    df = {
        'netlist_id': design_name,
        'area_floorplan2place': [v[0] for v in change_area_dict.values()],
        'area_place2cts':[v[1] for v in change_area_dict.values()],
        'area_cts2route':[v[2] for v in change_area_dict.values()],
        'cpath_floorplan2place':[v[0] for v in change_cpath_dict.values()],
        'cpath_place2cts':[v[1] for v in change_cpath_dict.values()],
        'cpath_cts2route':[v[2] for v in change_cpath_dict.values()],
        'pleak_floorplan2place':[v[0] for v in change_pleak_dict.values()],
        'pleak_place2cts':[v[1] for v in change_pleak_dict.values()],
        'pleak_cts2route':[v[2] for v in change_pleak_dict.values()],
    }
    dataframe = pd.DataFrame(df) 
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/Wasserstein_ppa_change_stats/Wasserstein_ppa_change_stats.csv',index=False)
    
        #     for i in range(len(area_list)-1):
        #         change_area_dict[n].append(area_list[i+1]-area_list[i])
        #         change_cpath_dict[n].append(cpath_list[i+1]-cpath_list[i])
        #         change_pleak_dict[n].append(pleak_list[i+1]-pleak_list[i])
        
        # df = {
        #     'netlist_id': netlist_id,
        #     'area_floorplan2place':[v[0] for v in change_area_dict.values()],
        #     'area_place2cts':[v[1] for v in change_area_dict.values()],
        #     'area_cts2route':[v[2] for v in change_area_dict.values()],
        #     'cpath_floorplan2place':[v[0] for v in change_cpath_dict.values()],
        #     'cpath_place2cts':[v[1] for v in change_cpath_dict.values()],
        #     'cpath_cts2route':[v[2] for v in change_cpath_dict.values()],
        #     'pleak_floorplan2place':[v[0] for v in change_pleak_dict.values()],
        #     'pleak_place2cts':[v[1] for v in change_pleak_dict.values()],
        #     'pleak_cts2route':[v[2] for v in change_pleak_dict.values()]
        # }
        # dataframe = pd.DataFrame(df) 
        # dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/ppa_change_stats/'+d+'_ppa_change_stats.csv',index=False)
        
            
        
    #     df2['area_floorplan2place'].append(np.mean(np.array(df['area_floorplan2place'])))
    #     df2['area_place2cts'].append(np.mean(np.array(df['area_place2cts'])))
    #     df2['area_cts2route'].append(np.mean(np.array(df['area_cts2route'])))
    #     df2['cpath_floorplan2place'].append(np.mean(np.array(df['cpath_floorplan2place'])))
    #     df2['cpath_place2cts'].append(np.mean(np.array(df['cpath_place2cts'])))
    #     df2['cpath_cts2route'].append(np.mean(np.array(df['cpath_cts2route'])))
    #     df2['pleak_floorplan2place'].append(np.mean(np.array(df['pleak_floorplan2place'])))
    #     df2['pleak_place2cts'].append(np.mean(np.array(df['pleak_place2cts'])))
    #     df2['pleak_cts2route'].append(np.mean(np.array(df['pleak_cts2route'])))
        
    #     df3['area_floorplan2place'].append(np.std(np.array(df['area_floorplan2place'])))
    #     df3['area_place2cts'].append(np.std(np.array(df['area_place2cts'])))
    #     df3['area_cts2route'].append(np.std(np.array(df['area_cts2route'])))
    #     df3['cpath_floorplan2place'].append(np.std(np.array(df['cpath_floorplan2place'])))
    #     df3['cpath_place2cts'].append(np.std(np.array(df['cpath_place2cts'])))
    #     df3['cpath_cts2route'].append(np.std(np.array(df['cpath_cts2route'])))
    #     df3['pleak_floorplan2place'].append(np.std(np.array(df['pleak_floorplan2place'])))
    #     df3['pleak_place2cts'].append(np.std(np.array(df['pleak_place2cts'])))
    #     df3['pleak_cts2route'].append(np.std(np.array(df['pleak_cts2route'])))
    
    # mean_dict = pd.DataFrame(df2) 
    # mean_dict.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/mean_ppa_change_stats/mean_ppa_change_stats.csv',index=False)
    
    # std_dict = pd.DataFrame(df3) 
    # std_dict.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/mean_ppa_change_stats/std_ppa_change_stats.csv',index=False)


def get_5_max_std():
    path = '/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics'

    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()

    df3 = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/mean_ppa_change_stats/std_ppa_change_stats.csv')
    df4 = {
        'rank':[1,2,3,4,5,6,7,8],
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
    
    for key,value in df3.items():
        if not key == 'design':
            max_8_values = heapq.nlargest(8,value)
            for val in max_8_values:
                df4[key].append(df3.loc[df3[key]==val,'design'].values[0])
    
    max_std_dict = pd.DataFrame(df4)
    max_std_dict.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/mean_ppa_change_stats/max_8_std_ppa_change_stats.csv',index=False)

    df3 = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/mean_ppa_change_stats/std_ppa_change_stats.csv').set_index('design')
    df5 = df3.T
    # df4['stages'] = df3.keys().to_list()
    df5.insert(loc = 0,
          column = 'stages',
          value = df3.keys().to_list())
    df5.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/mean_ppa_change_stats/std_ppa_change_stats_designs.csv')

    
    area_dict, cpath_dict, pleak_dict = {},{},{}
    for des in df5.keys():
        area_dict[des]=[]
        cpath_dict[des]=[]
        pleak_dict[des]=[]
    
    for key,value in df5.items():
        if not key == 'stages':
            # print(value.values)
            area_dict[key].extend(value.values[:2])
            cpath_dict[key].extend(value.values[3:6])
            pleak_dict[key].extend(value.values[6:8])
    
    area_list,cpath_list,pleak_list=[],[],[]
    for key in area_dict:
        # print(area_dict[key])
        area_list.extend(area_dict[key])
        cpath_list.extend(cpath_dict[key])
        pleak_list.extend(pleak_dict[key])
    # print(area_list)
    area_list.sort(reverse=True)
    cpath_list.sort(reverse=True)
    pleak_list.sort(reverse=True)
    print(area_list)
    
    data1, data2, data3 = [], [], []
    for i in range(10):
        for key in area_dict:
            if area_list[i] in area_dict[key]:
                if len(data1) < 9:
                    data1.append(key)
                    data1 = list(set(data1))
            if cpath_list[i] in cpath_dict[key]:
                if len(data2) < 9:
                    data2.append(key)
                    data2 = list(set(data2))
            if pleak_list[i] in pleak_dict[key]:
                if len(data3) < 9:
                    data3.append(key)
                    data3 = list(set(data3))
        
    # data1, data2, data3 = [], [], []
    # for key,value in df4.items():
    #     print(key)
    #     if not key == 'rank':
    #         if 'area' in key:
    #             data1 += value
    #         elif 'cpath' in key:
    #             data2 += value
    #         elif 'pleak' in key:
    #             data3 += value
    
    print("Designs for testing area")
    print(data1)
    print("Designs for testing cpath")
    print(data2)
    print("Designs for testing pleak")
    print(data3)

def compare_w_mean_dict():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()
    phase = ["floorplan","place","cts","route"]
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
                  'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
                  'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
                  'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
                  'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']
    
    mean_dict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/mean_ppa_change_stats/mean_ppa_change_stats.csv')
    # mean_dict.drop(columns=['design'])
    mean_compare_w_mean_dict = {}
    mean_compare_w_mean_dict['design']=design_name
    for keys in mean_dict.keys():
        if not keys == 'design':
            mean_compare_w_mean_dict[keys] = []
    
    for d in design_name:
        datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/ppa_change_stats/'+d+'_ppa_change_stats.csv')
        compare_w_mean_dict = {}
        for keys in mean_dict.keys():
            if not keys == 'design':
                compare_w_mean_dict[keys] = []
        for n in netlist_id:
            for keys in mean_dict.keys():
                if not keys == 'design':
                    tmp = datadict[datadict['netlist_id']==n].iloc[0][keys] - mean_dict[mean_dict['design'] == d].iloc[0][keys]
                    compare_w_mean_dict[keys].append(tmp)
    
        compare_w_mean_dict['netlist_id'] = netlist_id
        compare_dict = pd.DataFrame(compare_w_mean_dict) 
        compare_dict.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/compare_w_mean_dict/'+d+'_compare_w_mean_ppa_change_stats.csv',index=False)
        
        for keys in mean_dict.keys():
            if not keys == 'design':
                mean_compare_w_mean_dict[keys].append(np.mean(np.array(compare_w_mean_dict[keys])))
    
    mean_compare_dict = pd.DataFrame(mean_compare_w_mean_dict)
    mean_compare_dict.to_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/analysis/mean_compare_w_mean_dict/mean_compare_w_mean_ppa_change_stats.csv',index=False)
        
def generate_gnn_csv2():
    # directory_path = '/home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node/processed'
    # home_dir = ['/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_LUT_slew',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera']
    home_dir = ['/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node',
                '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera']
    area_file_pattern = ['*_vga_lcd_*.pt','*_ethernet_*.pt','*_des3_perf_*.pt','*_pci_*.pt',
                         '*_ac97_ctrl_*.pt','*_fpu_*.pt','*_usb_funct_*.pt','*_mem_ctrl_*.pt']
    cpath_file_pattern = ['*_vga_lcd_*.pt','*_ethernet_*.pt','*_pci_*.pt','*1v80_spi_*.pt',
                         '*_ac97_ctrl_*.pt','*_fpu_*.pt','*_tv80_*.pt','*_mem_ctrl_*.pt']
    pleak_file_pattern = ['*_vga_lcd_*.pt','*_ethernet_*.pt','*_des3_perf_*.pt','*_pci_*.pt',
                         '*_ac97_ctrl_*.pt','*_fpu_*.pt','*_usb_funct_*.pt','*_systemcaes_*.pt']
    # file_pattern2 = ['*id-000001*.pt','*id-000002*.pt','*id-000003*.pt','*id-000004*.pt','*id-000005*.pt','*id-000006*.pt',
    #                 '*id-00000*.pt','*id-000031*.pt','*id-000032*.pt','*id-000033*.pt','*id-000034*.pt','*id-000035*.pt',
    #                 '*id-000036*.pt','*id-000037*.pt','*id-000038*.pt','*id-000039*.pt','*id-000040*.pt','*id-000041*.pt',
    #                 '*id-000042*.pt','*id-000043*.pt','*id-000044*.pt','*id-000045*.pt','*id-000046*.pt','*id-000047*.pt',
    #                 '*id-000048*.pt']  # Matches file1.txt, file2.txt, etc.
    
    for hd in home_dir:
        directory_path = hd+'/processed'
        
        matching_files = []
        not_matching_files = []
        for filename in os.listdir(directory_path):
            for pattern in area_file_pattern:
                if fnmatch.fnmatch(filename, pattern):
                    matching_files.append(filename)
        for filename in os.listdir(directory_path):
            if filename not in matching_files:
                not_matching_files.append(filename)
        
        not_matching_files.remove('pre_filter.pt')
        not_matching_files.remove('pre_transform.pt')
        df1 = {'fileName':matching_files}
        dataframe = pd.DataFrame(df1) 
        dataframe.to_csv(hd+'/area_test1.csv',index=False)
        df2 = {'fileName':not_matching_files}
        dataframe = pd.DataFrame(df2) 
        dataframe.to_csv(hd+'/area_train1.csv',index=False)
        
        matching_files = []
        not_matching_files = []
        for filename in os.listdir(directory_path):
            for pattern in cpath_file_pattern:
                if fnmatch.fnmatch(filename, pattern):
                    matching_files.append(filename)
        for filename in os.listdir(directory_path):
            if filename not in matching_files:
                not_matching_files.append(filename)
        
        not_matching_files.remove('pre_filter.pt')
        not_matching_files.remove('pre_transform.pt')
        df1 = {'fileName':matching_files}
        dataframe = pd.DataFrame(df1) 
        dataframe.to_csv(hd+'/cpath_test1.csv',index=False)
        df2 = {'fileName':not_matching_files}
        dataframe = pd.DataFrame(df2) 
        dataframe.to_csv(hd+'/cpath_train1.csv',index=False)
        
        matching_files = []
        not_matching_files = []
        for filename in os.listdir(directory_path):
            for pattern in pleak_file_pattern:
                if fnmatch.fnmatch(filename, pattern):
                    matching_files.append(filename)
        for filename in os.listdir(directory_path):
            if filename not in matching_files:
                not_matching_files.append(filename)
        not_matching_files.remove('pre_filter.pt')
        not_matching_files.remove('pre_transform.pt')
        df1 = {'fileName':matching_files}
        dataframe = pd.DataFrame(df1) 
        dataframe.to_csv(hd+'/pleak_test1.csv',index=False)
        df2 = {'fileName':not_matching_files}
        dataframe = pd.DataFrame(df2) 
        dataframe.to_csv(hd+'/pleak_train1.csv',index=False)

def generate_gnn_csv3():
    # directory_path = '/home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node/processed'
    # home_dir = '/home/dkoh2/Github/Preliminary/dataset/pyG_data/my_orig/LUT_slew'
    # home_dir = ['/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/my_orig/LUT_slew',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera']
    home_dir = ['/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node',
                '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera']
    
    for hd in home_dir:
        directory_path = hd+'/processed'
        
        matching_files = []
        for filename in os.listdir(directory_path):
            matching_files.append(filename)
    
        matching_files.remove('pre_filter.pt')
        matching_files.remove('pre_transform.pt')
        df1 = {'fileName':matching_files}
        dataframe = pd.DataFrame(df1) 
        dataframe.to_csv(hd+'/cv1.csv',index=False)
 
def generate_gnn_csv4():
    # directory_path = '/home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node/processed'
    # home_dir = ['/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_LUT_slew',
    #             '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera']
    home_dir = '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera'
    cpath_file_pattern = ['*_vga_lcd_*.pt','*_ethernet_*.pt','*_pci_*.pt','*1v80_spi_*.pt',
                         '*_ac97_ctrl_*.pt','*_fpu_*.pt','*_tv80_*.pt','*_mem_ctrl_*.pt']
    cpath_designs = ['vga_lcd','ethernet','pci','spi','ac97_ctrl','fpu','tv80','mem_ctrl']
    
    # for hd in home_dir:
    directory_path = home_dir+'/processed'
    
    i = 0
    for i in range(len(cpath_file_pattern)):
        matching_files = []
        for filename in os.listdir(directory_path):
            if fnmatch.fnmatch(filename, cpath_file_pattern[i]):
                matching_files.append(filename)
        
        df1 = {'fileName':matching_files}
        dataframe = pd.DataFrame(df1) 
        dataframe.to_csv(os.path.join(home_dir,cpath_designs[i]+'_cpath_test_1.csv'),index=False)
        
        i+=1
    
def generate_gnn_csv5():
    all_file_pattern = ['*_ac97_ctrl_*.pt','*_aes_core_*.pt','*_des3_area_*.pt','*_sasc_*.pt','*_simple_spi_*.pt',
        '*_ss_pcm_*.pt','*_tv80_*.pt','*_usb_funct_*.pt','*_usb_phy_*.pt','*_des3_perf_*.pt','*_fpu_*.pt',
        '*_vga_lcd_*.pt'
        ]
    cpath_file_pattern = ['*_ac97_ctrl_*.pt','*_aes_core_*.pt','*_des3_area_*.pt','*_sasc_*.pt','*_simple_spi_*.pt',
        '*_ss_pcm_*.pt','*_tv80_*.pt','*_usb_funct_*.pt','*_usb_phy_*.pt']
    not_cpath_file_pattern = ['*_des3_perf_*.pt','*_fpu_*.pt','*_vga_lcd_*.pt']
    # file_pattern2 = ['*id-000001*.pt','*id-000002*.pt','*id-000003*.pt','*id-000004*.pt','*id-000005*.pt','*id-000006*.pt',
    #                 '*id-00000*.pt','*id-000031*.pt','*id-000032*.pt','*id-000033*.pt','*id-000034*.pt','*id-000035*.pt',
    #                 '*id-000036*.pt','*id-000037*.pt','*id-000038*.pt','*id-000039*.pt','*id-000040*.pt','*id-000041*.pt',
    #                 '*id-000042*.pt','*id-000043*.pt','*id-000044*.pt','*id-000045*.pt','*id-000046*.pt','*id-000047*.pt',
    #                 '*id-000048*.pt']  # Matches file1.txt, file2.txt, etc.
    hd = '/home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera'
    directory_path = hd+'/processed'
    
    matching_files = []
    for filename in os.listdir(directory_path):
        for pattern in all_file_pattern:
            if fnmatch.fnmatch(filename, pattern):
                matching_files.append(filename)
    
    df1 = {'fileName':matching_files}
    dataframe = pd.DataFrame(df1) 
    dataframe.to_csv(hd+'/cv2.csv',index=False)
    
    matching_files = []
    for filename in os.listdir(directory_path):
        for pattern in cpath_file_pattern:
            if fnmatch.fnmatch(filename, pattern):
                matching_files.append(filename)
    
    df1 = {'fileName':matching_files}
    dataframe = pd.DataFrame(df1) 
    dataframe.to_csv(hd+'/cpath_train2.csv',index=False)
    
    matching_files = []
    for filename in os.listdir(directory_path):
        for pattern in not_cpath_file_pattern:
            if fnmatch.fnmatch(filename, pattern):
                matching_files.append(filename)
    
    df1 = {'fileName':matching_files}
    dataframe = pd.DataFrame(df1) 
    dataframe.to_csv(hd+'/cpath_test2.csv',index=False)
    
    
def generate_design_phase_csv():
    path = '/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics'

    # design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    design = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_minimal_final_route_Statistics.csv'))
    # column_name = design.columns.tolist()
    design_name = design['circuit'].tolist()
    phase = ["floorplan","place","cts","route"]
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
                  'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
                  'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
                  'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
                  'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']

    datadict = pd.read_csv('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/total/mongo_data_Statistics.csv')
    
    for d in design_name:
        for p in phase:
            area_list,cpath_list,pleak_list  = [],[],[]
            for n in netlist_id:
                tmp = datadict[(datadict['phase']==p)&(datadict['circuit']==d)&(datadict['netlist_id']==n)]
                area_tmp = tmp.iloc[0]['total_area']
                area_list.append(area_tmp)    
                cpath_tmp = tmp.iloc[0]['worst_arrival_time']
                cpath_list.append(cpath_tmp) 
                pleak_tmp = tmp.iloc[0]['leakage_power']
                pleak_list.append(pleak_tmp)
                
            df = {
                'netlist_id': netlist_id,
                'total_area':area_list,
                'worst_arrival_time':cpath_list,
                'leakage_power':pleak_list
            }
            dataframe = pd.DataFrame(df) 
            dataframe.to_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/designs',p,d+'_Statistics.csv'),index=False)

def gathercsvCV():
    path = '/home/dkoh2/Github/Preliminary'
    train_data = []
    
    for i in range(384):
        datadict = pd.read_csv(os.path.join(path,'results/pin2node_Lopera/EGAT/cpath_1/cpath_cv/csv','Model_cpath_cv_train_'+str(i)+'.csv'))
        train_data.append(datadict['fileName'].tolist()[0])
    
    df = {'train_data':train_data}
    dataframe = pd.DataFrame(df)
    dataframe.to_csv(os.path.join(path,'results/pin2node_Lopera/EGAT/cpath_1/cpath_cv/Statistics','Model_cpath_cv_train_list.csv'))

def getdesigndata():
    home_dir = '/home/dkoh2/Github/Preliminary'
    cpath_designs = ['vga_lcd','ethernet','pci','spi','ac97_ctrl','fpu','tv80','mem_ctrl']
    
    for design in cpath_designs:
        cpath_list = []
        
        datadict = pd.read_csv(os.path.join(home_dir,'dataset/mongoDB_statistics/designs/route',design+'_Statistics.csv'))
        cpath_data = datadict['worst_arrival_time'].tolist()
        cpath_min = datadict[(datadict['worst_arrival_time']==min(cpath_data))].iloc[0]['netlist_id']
        cpath_max = datadict[(datadict['worst_arrival_time']==max(cpath_data))].iloc[0]['netlist_id']
        cpath_min = 'sky130hd_tt_025C_1v80_'+str(design)+'_'+str(cpath_min)+'_pin2node_Lopera.pt'
        cpath_max = 'sky130hd_tt_025C_1v80_'+str(design)+'_'+str(cpath_max)+'_pin2node_Lopera.pt'
        
        cpathpyGdict = pd.read_csv(os.path.join(home_dir,'dataset/pyG_data/pin2node_Lopera',design+'_cpath_test_2.csv'))
        cpathpyGdict = cpathpyGdict[cpathpyGdict['fileName'] != cpath_min]
        cpathpyGdict = cpathpyGdict[cpathpyGdict['fileName'] != cpath_max]
        del cpathpyGdict['Unnamed: 0']
        cpathpyGdict.to_csv(os.path.join(home_dir,'dataset/pyG_data/pin2node_Lopera',design+'_cpath_test_2.csv'),index=False)
        
        cpath_list.append(cpath_min)
        cpath_list.append(cpath_max)
        df = {'fileName':cpath_list}
        dataframe = pd.DataFrame(df)
        dataframe.to_csv(os.path.join(home_dir,'dataset/pyG_data/pin2node_Lopera',design+'_cpath_train_2.csv'),index=False)
        
    

def main():    
    # Get graph in dict format
    # graph_dict()
    
    # Get statistics for dataset
    # dataset2csv_minimal_final()
    # dataset2csv()
    # dataset2csv_design()
        
    # Get route stage statistics for dataset
    # datasetDivide()
    
    # Graph netlist example
    # graph_netlist()
    
    # Graph netlist load example
    # graph_load_dataset()
    
    # Train Model
    # graph_dump_dataset()
    
    # Pandas read_csv example
    # pandas_example()
    
    # export2csv()
    
    # dataset2csv_minimal_tmp()
    # dataset2csv_total()
    # generate_gnn_csv()
    generate_ppa_change_stats()
    # get_5_max_std()
    # compare_w_mean_dict()
    # generate_gnn_csv2()
    # generate_gnn_csv3()
    # gathercsvCV()
    # generate_gnn_csv4()
    # generate_gnn_csv5()
    # getdesigndata()
    
if __name__ == '__main__':
    main()