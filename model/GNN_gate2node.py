import torch,os,sys
import torch_geometric
import torch.nn.functional as F
import pandas as pd

GIT_HUB = os.environ["GIT_HUB"] if "GIT_HUB" in os.environ else "/home/dkoh2/Github/"
sys.path.insert(0, GIT_HUB)
from Preliminary.model.common_model import *

allowable_features = {
    'node_type' : [0,1,2]
}
def get_node_feature_dims():
    return list(map(len, [
        allowable_features['node_type']
    ]))
full_node_feature_dims = get_node_feature_dims()


class NodeEncoder_gate2node(torch.nn.Module):

    def __init__(self, emb_dim):
        super(NodeEncoder_gate2node, self).__init__()

        self.node_type_embedding = torch.nn.Embedding(full_node_feature_dims[0], emb_dim)
        torch.nn.init.xavier_uniform_(self.node_type_embedding.weight.data)

    def forward(self, x):
        # First feature is node type, second feature is inverted predecessor
        y = x[:, 0].long()
        x_embedding = self.node_type_embedding(y)
        x_embedding = torch.cat((x_embedding,x[:,1].reshape(-1,1),x[:,2].reshape(-1,1)), dim=1)
        # x_embedding = self.node_type_embedding(x)
        return x_embedding


class GCN_node_gate2node(torch.nn.Module):
    """
    Output:
        node representations
    """

    def __init__(self, node_encoder, node_enc_out_dim, num_layer=3, emb_dim = 128):
        '''
            node_encoder (model): node encoder model
            node_enc_out_dim (int): node embedding output dimension = GCN_node input dimension (Already added 2)
        '''
        super(GCN_node_gate2node, self).__init__()
        
        self.node_encoder = node_encoder
        self.num_layer = num_layer

        ###List of GNNs
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        
        self.convs.append(GCNConv(node_enc_out_dim + 2, emb_dim))
        self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

        for layer in range(1, self.num_layer):
            self.convs.append(GCNConv(emb_dim, emb_dim))
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))     

    def forward(self, batched_data):

        #gate_type, node_type, edge_index = batched_data.gate_type, batched_data.node_type, batched_data.edge_index
        edge_index = batched_data.edge_index
        # print(batched_data.flag.reshape(-1, 1))

        x = torch.cat([batched_data.flag.reshape(-1, 1),batched_data.cell_area.reshape(-1, 1),batched_data.cell_leakage_power.reshape(-1,1)], dim=1)
        h = self.node_encoder(x)

        for layer in range(self.num_layer):
            h = self.convs[layer](h, edge_index)
            h = self.batch_norms[layer](h)
            if layer != self.num_layer - 1:
                h = F.relu(h)
        return h
    

class GAT_node_gate2node(torch.nn.Module):
    """
    Output:
        node representations
    """

    def __init__(self, node_encoder, node_enc_out_dim, num_layer=3, emb_dim = 128):
        '''
            node_encoder (model): node encoder model
            node_enc_out_dim (int): node embedding output dimension = GCN_node input dimension (Already added 2)
        '''
        super(GAT_node_gate2node, self).__init__()
        
        self.node_encoder = node_encoder
        self.num_layer = num_layer

        ###List of GNNs
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        
        self.convs.append(GATLayer(node_enc_out_dim + 2, emb_dim))
        self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

        for layer in range(1, self.num_layer):
            self.convs.append(GATLayer(emb_dim, emb_dim))
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))     

    def forward(self, batched_data):

        #gate_type, node_type, edge_index = batched_data.gate_type, batched_data.node_type, batched_data.edge_index
        edge_index = batched_data.edge_index
        # print(batched_data.flag.reshape(-1, 1))

        x = torch.cat([batched_data.flag.reshape(-1, 1),batched_data.cell_area.reshape(-1, 1),batched_data.cell_leakage_power.reshape(-1,1)], dim=1)
        h = self.node_encoder(x)

        for layer in range(self.num_layer):
            h = self.convs[layer](h, edge_index)
            h = self.batch_norms[layer](h)
            if layer != self.num_layer - 1:
                h = F.relu(h)
        return h
    

class EGAT_node_gate2node(torch.nn.Module):
    """
    Output:
        node representations
    """

    def __init__(self, node_encoder, node_enc_out_dim, edge_feat_num, num_layer=3, emb_dim = 128):
        '''
            node_encoder (model): node encoder model
            node_enc_out_dim (int): node embedding output dimension = GCN_node input dimension (Already added 2)
        '''
        super(EGAT_node_gate2node, self).__init__()
        
        self.node_encoder = node_encoder
        self.num_layer = num_layer

        ###List of GNNs
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        
        self.convs.append(EGATLayer(node_enc_out_dim + 2, emb_dim, edge_feat_num))
        self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

        for layer in range(1, self.num_layer):
            self.convs.append(EGATLayer(emb_dim, emb_dim, edge_feat_num))
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))     

    def forward(self, batched_data):

        #gate_type, node_type, edge_index = batched_data.gate_type, batched_data.node_type, batched_data.edge_index
        edge_index = batched_data.edge_index
        # print(batched_data.flag.reshape(-1, 1))

        x = torch.cat([batched_data.flag.reshape(-1, 1),batched_data.cell_area.reshape(-1, 1),batched_data.cell_leakage_power.reshape(-1,1)], dim=1)
        h = self.node_encoder(x)

        for layer in range(self.num_layer):
            h = self.convs[layer](h, edge_index)
            h = self.batch_norms[layer](h)
            if layer != self.num_layer - 1:
                h = F.relu(h)
        return h