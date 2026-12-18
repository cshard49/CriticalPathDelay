# Coded by Donghyeon Koh
# cshard49@gmail.com

import argparse,os,pickle,glob
import pandas as pd
import numpy as np
from igraph import Graph
import networkx as nx
# import igraph
# import sys
# from torch import Tensor
# from torch.utils.dlpack import to_dlpack, from_dlpack
# import scipy.sparse
# import zipfile
import torch
import torch_geometric
import torch_geometric.data
from torch_geometric.data import Dataset, download_url

from joblib import Parallel, delayed

#############################################################
#Node types: 0-PI, 1-PO, 2-Internal
#Gate type: 0-Unassigned, 1-NOT, 2-AND, 0-BUFF
# 0- Node type, 1- Gate type, 2- Predecessors, 3- Successors
#############################################################

netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
                  'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
                  'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
                  'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
                  'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']

idc_list = {
    'CLOCK_PERIOD':0, 'CORE_ASPECT_RATIO':1, 'CORE_UTILIZATION':2,
    'MAX_SKEW':3, 'MAX_FANOUT':4, 'CTS_MAX_CAP':5
}


def normalize_graph_features(data,constraints_csv,desname,net_id,meanGraphfeature,stdGraphfeature):
    # for i in range(batched_data.clock_period.size(0)):
    #     desName = batched_data.desname[0]
    conditions = (constraints_csv['circuit'] == desname) & (constraints_csv['id'] == net_id)
    graph_features = idc_list.keys()
    for des in graph_features:
        if not stdGraphfeature[desname][idc_list[des]] == 0:
            data[des] = (constraints_csv.loc[conditions,des].values[0] - meanGraphfeature[desname][idc_list[des]]) / stdGraphfeature[desname][idc_list[des]]
        else:
            data[des] = 0
    return data
    # data['clock_period'] = (constraints_csv.loc[conditions,'CLOCK_PERIOD'].values[0] - meanGraphfeature[desName][0]) / stdGraphfeature[desName][0]
    # data['aspect_ratio'] = (constraints_csv.loc[conditions,'CORE_ASPECT_RATIO'].values[0] - meanGraphfeature[desName][0]) / stdGraphfeature[desName][0]
    # data['max_utilization'] = (constraints_csv.loc[conditions,'CORE_UTILIZATION'].values[0] - meanGraphfeature[desName][0]) / stdGraphfeature[desName][0]
    # data['max_skew'] = (constraints_csv.loc[conditions,'MAX_SKEW'].values[0] - meanGraphfeature[desName][0]) / stdGraphfeature[desName][0]
    # data['max_fanout'] = (constraints_csv.loc[conditions,'MAX_FANOUT'].values[0] - meanGraphfeature[desName][0]) / stdGraphfeature[desName][0]
    # data['max_clock_network_capacitance'] = (constraints_csv.loc[conditions,'CTS_MAX_CAP'].values[0] - meanGraphfeature[desName][0]) / stdGraphfeature[desName][0]


def pygDataFromNetworkx(G,node_type):
    r"""Converts a :obj:`networkx.Graph` or :obj:`networkx.DiGraph` to a
    :class:`torch_geometric.data.Data` instance.
    Args:
        G (networkx.Graph or networkx.DiGraph): A networkx graph.
    """
    G = nx.convert_node_labels_to_integers(G)
    G = G.to_directed() if not nx.is_directed(G) else G
    edge_index = torch.LongTensor(list(G.edges)).t().contiguous()

    data = {}
    # nodeCountDict = {"PI": 0, "PO": 0, "Internal": 0}
    # edgeCountDict = {'BUFF': 0, 'NOT': 0}

    for i, (_, feat_dict) in enumerate(G.nodes(data=True)):
        for key, value in feat_dict.items():
            data[str(key)] = [value] if i == 0 else data[str(key)] + [value]
        # nodeCountDict[nodeType[feat_dict['node_type']]] += 1

    for i, (_, _, feat_dict) in enumerate(G.edges(data=True)):
        for key, value in feat_dict.items():
            data[str(key)] = [value] if i == 0 else data[str(key)] + [value]
        # edgeCountDict[edgeType[feat_dict['edge_type']]] += 1
    
    # conditions = (constraints_csv['circuit'] == desname) & (constraints_csv['id'] == net_id)
    data['longest_path'] = nx.dag_longest_path_length(G)
    
    # data['max_latency'] = constraints_csv[(constraints_csv['circuit'] == desname) & (constraints_csv['id'] == desname),'CLOCK_PERIOD'].values[0]
    # data['and_nodes'] = nodeCountDict["Internal"]
    # data['pi'] = nodeCountDict["PI"]
    # data['po'] = nodeCountDict["PO"]
    # data['not_edges'] = edgeCountDict["NOT"]

    for key, item in data.items():
        try:
            data[key] = torch.tensor(item)
        except ValueError:
            pass
    
    if node_type == 'pin2node':
        data['delay'] = torch.cat([data['rise_start'].reshape(1,-1),data['rise_end'].reshape(1,-1),data['fall_start'].reshape(1,-1),data['fall_end'].reshape(1,-1)],dim=0)
        data['delay'] = torch.t(data['delay'])
        del data['rise_start']
        del data['rise_end']
        del data['fall_start']
        del data['fall_end']
    elif node_type == 'pin2node_Lopera':
        data['delay'] = torch.cat([data['rise_delay'].reshape(1,-1),data['fall_delay'].reshape(1,-1)],dim=0)
        data['delay'] = torch.t(data['delay'])
        data['edge_label'] = torch.cat([data['rise_delay_label'].reshape(1,-1),data['fall_delay_label'].reshape(1,-1)],dim=0)
        data['edge_label'] = torch.t(data['edge_label'])
        del data['rise_delay']
        del data['fall_delay']
        del data['rise_delay_label']
        del data['fall_delay_label']

    data['edge_index'] = edge_index.view(2, -1)
    data = torch_geometric.data.Data.from_dict(data)
    data.num_nodes = G.number_of_nodes()
    return data


def pygDataFromIgraph(G):
    # r"""Converts a :obj:`igraph.Graph` to a
    # :class:`torch_geometric.data.Data` instance.
    # Args:
    #     G (igraph.Graph): An igraph graph.
    # """
    edge_index = torch.LongTensor(G.get_edgelist()).t().contiguous()
    data = {}
    # nodeCountDict = {"PI": 0, "PO": 0, "Internal": 0}
    # edgeCountDict = {'BUFF': 0, 'NOT': 0}

    data['node_id'] = []
    data['node_type'] = []
    data['edge_type'] = []
    data['num_inverted_predecessors'] = []

    for i in G.vs["node_type"]:
    #     # nodeCountDict[nodeType[i]] += 1
        data['node_type'] += [i]

    for i in G.es["edge_type"]:
        # edgeCountDict[edgeType[i]] += 1
        data['edge_type'] += [i]

    # for i in G.vs["node_id"]:
    #     data['node_id'] += [i]
    
    # for i in G.vs["num_inverted_predecessors"]:
    #     data['num_inverted_predecessors'] += [i]

    data['longest_path'] = G.diameter()
    # data['and_nodes'] = nodeCountDict["Internal"]
    # data['pi'] = nodeCountDict["PI"]
    # data['po'] = nodeCountDict["PO"]
    # data['not_edges'] = edgeCountDict["NOT"]

    for key, item in data.items():
        if key == "node_id":
            pass
        else:
            data[key] = torch.tensor(item).to(torch.int64)

    data['edge_index'] = edge_index.view(2, -1)
    data = torch_geometric.data.Data.from_dict(data)
    data.num_nodes = G.vcount()
    return data


def preprocessGraphData(home_dir,filename,corners,tech,node_type):
    graphmlfile = os.path.join(home_dir,'dataset','graphml',node_type,corners,filename+'_'+node_type+'.graphml')
    # print(graphmlfile)
    if tech == 'igraph':
            G = Graph.Read_GraphML(graphmlfile)
            data = pygDataFromIgraph(G)
    elif tech == 'networkx':
        G = nx.read_graphml(graphmlfile)
        data = pygDataFromNetworkx(G,node_type)
        
    return data
    
def normprocessGraphData(data,home_dir,filename,processed_dir,desname,node_type,net_id,meanGraphfeature,stdGraphfeature):
    constraints_csv = pd.read_csv(os.path.join(home_dir,'dataset','mongoDB_statistics','constraints.csv'))
    data = normalize_graph_features(data,constraints_csv,desname,net_id,meanGraphfeature,stdGraphfeature)
    data.desname = [desname]
    data.net_id = [net_id]
    # destFilePath = osp.join(processedDir, desName + '_syn{}_step{}.pt'.format(synID,stepID))
    destFilePath = os.path.join(processed_dir, filename+'_'+net_id+'_'+node_type + '.pt')
    torch.save(data, destFilePath)


class NetlistGraphDataset(Dataset):
    def __init__(self,root,home_dir,desname,corners,tech,node_type,transform=None, pre_transform=None):
        self.home_dir = home_dir
        self.filename = 'sky130hd_'+corners+'_'+desname
        # self.graphmlfile = os.path.join(home_dir,'dataset','graphml',node_type,corners,self.filename+'_'+node_type+'.graphml')
        # self.pyfilename = 'sky130hd_'+corners+'_'+desname+'_'+net_id+'_'+node_type
        self.desname = desname
        self.tech = tech
        self.node_type = node_type
        self.corners = corners
        super(NetlistGraphDataset, self).__init__(root,transform,pre_transform)

    @property
    def raw_file_names(self):
        rawFolder = os.path.join(self.root,'raw')
        gmlfile = glob.glob(rawFolder+os.sep+self.filename+'_'+self.node_type+".graphml")
        return gmlfile

    @property
    def processed_file_names(self):
        processedFiles = []
        for i in netlist_id:
            processedFiles.append(self.filename+'_'+str(i)+'_'+self.node_type + '.pt')
        return processedFiles

    def process(self):
        with open(os.path.join(self.home_dir,'dataset','mongoDB_statistics','mongoDB_graphfeature_meanDict.pickle'),'rb') as f:
            meanGraphfeature = pickle.load(f)
        with open(os.path.join(self.home_dir,'dataset','mongoDB_statistics','mongoDB_graphfeature_stdDict.pickle'),'rb') as f:
            stdGraphfeature = pickle.load(f)
        # meanGraphfeature,stdGraphfeature
        data = preprocessGraphData(self.home_dir,self.filename,self.corners,self.tech,self.node_type)
        
        Parallel(n_jobs=10)(delayed(normprocessGraphData)(data,self.home_dir,self.filename,self.processed_dir,self.desname,
                                                         self.node_type,net_id,meanGraphfeature,stdGraphfeature) for net_id in netlist_id)
        
        
        # Parallel(n_jobs=10)(delayed(preprocessGraphData)(self.home_dir,self.filename,self.processed_dir,self.desname,self.corners,
        #                                                  self.tech,self.node_type,net_id,meanGraphfeature,stdGraphfeature) for net_id in netlist_id)

    def len(self):
        return len(self.processed_file_names)

    def get(self,idx):
        data = torch.load(os.path.join(self.processed_dir, self.filename+'_{}_'+self.node_type + '.pt'.format(idx)))
        # data = torch.load(osp.join(self.processed_dir, self.pyfilename+'.pt'))
        return data


def parseCmdLineArgs():
    parser = argparse.ArgumentParser(prog='Pytorch-geometric data conversion', description="Circuit characteristics")
    parser.add_argument('--version',action='version', version='1.0.0')
    parser.add_argument('--dataset_dir',required=True, help="PyG dataset directory ex) /home/dkoh2/Preliminary/dataset/pyG_data/(node_type)")
    parser.add_argument('--home_dir',required=True, help="Graphml file path ex) /home/dkoh2/Preliminary/dataset/graphml")
    parser.add_argument('--desname',required=True, help="Design name ex) RocketTile")
    parser.add_argument('--corners', required=True, help="Corners ex)ff_n40C_1v95 or ss_n40C_1v60")
    parser.add_argument('--tech', required=True, help="Tech to use ex)igraph, networkx")
    parser.add_argument('--node_type', required=True, help="Type of the node ex)gate2node, pin2node")
    
    return parser.parse_args()

def main():
    # Get the parser
    cmdArgs = parseCmdLineArgs()
    # Generate PyG file
    aigDataset = NetlistGraphDataset(cmdArgs.dataset_dir,cmdArgs.home_dir,cmdArgs.desname,cmdArgs.corners,cmdArgs.tech,cmdArgs.node_type)
    # rawFolder = os.path.join(sys.argv[1], 'raw')
#    shutil.rmtree(rawFolder)
    


if __name__ == '__main__':
    main()