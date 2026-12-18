import torch,os,sys
import torch_geometric
from torch.nn import Linear, Parameter
from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.utils import add_self_loops, degree
import torch.nn.functional as F
import pandas as pd

GIT_HUB = os.environ["GIT_HUB"] if "GIT_HUB" in os.environ else "/home/dkoh2/Github/"
sys.path.insert(0, GIT_HUB)
from Preliminary.model.common_model import *

pin_setting = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
pin_setting=pin_setting.iloc[0].to_dict()
del pin_setting['Unnamed: 0']
allowable_features = {
    'node_type' : [i for i in range(len(pin_setting.keys()))]
}
def get_node_feature_dims():
    return list(map(len, [
        allowable_features['node_type']
    ]))
full_node_feature_dims = get_node_feature_dims()


class NodeEncoder_pin2node(torch.nn.Module):

    def __init__(self, emb_dim):
        super(NodeEncoder_pin2node, self).__init__()

        self.node_type_embedding = torch.nn.Embedding(full_node_feature_dims[0], emb_dim)
        torch.nn.init.xavier_uniform_(self.node_type_embedding.weight.data)

    def forward(self, x):
        # First feature is node type, second feature is inverted predecessor
        x_embedding = self.node_type_embedding(x)
        x_embedding = x_embedding.reshape(x_embedding.size(0),-1)
        return x_embedding


class GCN_node_pin2node(torch.nn.Module):
    """
    Output:
        node representations
    """

    def __init__(self, node_encoder, node_enc_out_dim, num_layer=3, emb_dim = 128):
        '''
            node_encoder (model): node encoder model
            node_enc_out_dim (int): node embedding output dimension = GCN_node input dimension (Already added 2)
        '''
        super(GCN_node_pin2node, self).__init__()
        
        self.node_encoder = node_encoder
        self.num_layer = num_layer

        ###List of GNNs
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        
        self.convs.append(GCNConv(node_enc_out_dim, emb_dim))
        self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

        for layer in range(1, self.num_layer):
            self.convs.append(GCNConv(emb_dim, emb_dim))
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))     

    def forward(self, batched_data):

        #gate_type, node_type, edge_index = batched_data.gate_type, batched_data.node_type, batched_data.edge_index
        edge_index = batched_data.edge_index
        # print(batched_data.flag.reshape(-1, 1))

        # x = torch.cat([batched_data.flag.reshape(-1, 1),batched_data.cell_area.reshape(-1, 1),batched_data.cell_leakage_power.reshape(-1,1)], dim=1)
        x = batched_data.flag.reshape(-1,1)
        h = self.node_encoder(x)

        for layer in range(self.num_layer):
            h = self.convs[layer](h, edge_index)
            h = self.batch_norms[layer](h)
            if layer != self.num_layer - 1:
                h = F.relu(h)
        return h


class GAT_node_pin2node(torch.nn.Module):
    """
    Output:
        node representations
    """

    def __init__(self, node_encoder, node_enc_out_dim, num_layer=3, emb_dim = 128):
        '''
            node_encoder (model): node encoder model
            node_enc_out_dim (int): node embedding output dimension = GCN_node input dimension (Already added 2)
        '''
        super(GAT_node_pin2node, self).__init__()
        
        self.node_encoder = node_encoder
        self.num_layer = num_layer

        ###List of GNNs
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        
        self.convs.append(GATLayer(node_enc_out_dim, emb_dim))
        self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

        for layer in range(1, self.num_layer):
            self.convs.append(GATLayer(emb_dim, emb_dim))
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))     

    def forward(self, batched_data):

        #gate_type, node_type, edge_index = batched_data.gate_type, batched_data.node_type, batched_data.edge_index
        edge_index = batched_data.edge_index
        # print(batched_data.flag.reshape(-1, 1))

        # x = torch.cat([batched_data.flag.reshape(-1, 1),batched_data.cell_area.reshape(-1, 1),batched_data.cell_leakage_power.reshape(-1,1)], dim=1)
        x = batched_data.flag.reshape(-1,1)
        h = self.node_encoder(x)

        for layer in range(self.num_layer):
            h = self.convs[layer](h, edge_index)
            h = self.batch_norms[layer](h)
            if layer != self.num_layer - 1:
                h = F.relu(h)
        return h


class EGAT_node_pin2node(torch.nn.Module):
    """
    Output:
        node representations
    """

    def __init__(self, node_encoder, node_enc_out_dim, edge_feat_num, num_layer=3, emb_dim = 128):
        '''
            node_encoder (model): node encoder model
            node_enc_out_dim (int): node embedding output dimension = GCN_node input dimension (Already added 2)
        '''
        super(EGAT_node_pin2node, self).__init__()
        
        self.node_encoder = node_encoder
        self.num_layer = num_layer
        self.emb_dim = emb_dim

        ###List of GNNs
        self.convs = torch.nn.ModuleList()
        # self.batch_norms = torch.nn.ModuleList()
        
        self.convs.append(EGATLayer(node_enc_out_dim, emb_dim, edge_feat_num,heads=3))
        # self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim * 3))

        # for layer in range(0, self.num_layer-1):
        self.convs.append(EGATLayer(emb_dim * 3, emb_dim, edge_feat_num,heads=3))
        # self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim * 3))
        
        self.convs.append(EGATLayer(emb_dim * 3, emb_dim, edge_feat_num,heads=1))
        # self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))     

    def forward(self, batched_data):

        #gate_type, node_type, edge_index = batched_data.gate_type, batched_data.node_type, batched_data.edge_index
        edge_index = batched_data.edge_index
        edge_attr = batched_data.delay
        # print(batched_data.flag.reshape(-1, 1))

        # x = torch.cat([batched_data.flag.reshape(-1, 1),batched_data.cell_area.reshape(-1, 1),batched_data.cell_leakage_power.reshape(-1,1)], dim=1)
        x = batched_data.flag.reshape(-1,1)
        h = self.node_encoder(x)

        for layer in range(self.num_layer - 1):
            # print("h.shape",h.shape)
            h = self.convs[layer](h, edge_index, edge_attr)
            h = h.view(-1, 3* self.emb_dim)
            # h = self.batch_norms[layer](h)
            # if layer != self.num_layer - 1:
                # h = F.relu(h)
        h = self.convs[2](h, edge_index, edge_attr) 
        h = h.view(-1, self.emb_dim)
        # h = self.batch_norms[2](h)
        h = F.relu(h)   
        
        return h