import torch
import torch_geometric
from torch.nn import Linear, Parameter
from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.utils import add_self_loops, degree
import torch.nn.functional as F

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


class GCNConv_gate2node(MessagePassing):
    def __init__(self, in_channel, out_channel):
        super(GCNConv_gate2node, self).__init__(aggr='add')
        self.lin = torch.nn.Linear(in_channel, out_channel)
        self.bias = Parameter(torch.empty(out_channel))

        self.reset_parameters()
        
    def reset_parameters(self):
        self.lin.reset_parameters()
        self.bias.data.zero_()

    def forward(self, x, edge_index):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        x = self.lin(x)
        row, col = edge_index

        # edge_weight = torch.ones((edge_index.size(1), ), device=edge_index.device)
        deg = degree(row, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        
        out = self.propagate(edge_index, x=x, norm=norm)
        out = out + self.bias

        return out

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class GNN_node_gate2node(torch.nn.Module):
    """
    Output:
        node representations
    """

    def __init__(self, node_encoder, node_enc_out_dim, num_layer=3, emb_dim = 128):
        '''
            node_encoder (model): node encoder model
            node_enc_out_dim (int): node embedding output dimension = GCN_node input dimension (Already added 2)
        '''
        super(GNN_node_gate2node, self).__init__()
        
        self.node_encoder = node_encoder
        self.num_layer = num_layer

        ###List of GNNs
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        
        self.convs.append(GCNConv_gate2node(node_enc_out_dim, emb_dim))
        self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

        for layer in range(1, self.num_layer):
            self.convs.append(GCNConv_gate2node(emb_dim, emb_dim))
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


class GNN_gate2node(torch.nn.Module):

    def __init__(self, node_encoder, node_enc_out_dim, n_class, num_layer = 3, fc_num_layer = 3, emb_dim = 262, hidden_dim = 128):
        super(GNN_gate2node, self).__init__()
        
        self.node_encoder = node_encoder
        self.node_enc_out_dim = node_enc_out_dim
        self.n_class = n_class
        
        self.num_layer = num_layer
        self.fc_num_layer = fc_num_layer
        
        self.gnn_node = GNN_node_gate2node(self.node_encoder,self.node_enc_out_dim+2)
        self.fcs = torch.nn.ModuleList()
        self.pool1 = global_mean_pool
        self.pool2 = global_add_pool
        
        self.fcs.append(torch.nn.Linear(emb_dim,hidden_dim))
        
        for layer in range(1, self.fc_num_layer-1):
            self.fcs.append(torch.nn.Linear(hidden_dim,hidden_dim))
            #self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

        self.fcs.append(torch.nn.Linear(hidden_dim, n_class))

    def forward(self, batched_data):
        h_node = self.gnn_node(batched_data)
        h_graph1 = self.pool1(h_node, batched_data.batch)
        h_graph2 = self.pool2(h_node,batched_data.batch)
        
        h = torch.cat([h_graph1,h_graph2],dim=1)
        # x = torch.cat([h,batched_data.clock_period.view(-1, 1),batched_data.aspect_ratio.view(-1, 1),
        #                batched_data.max_utilization.view(-1, 1),batched_data.max_skew.view(-1, 1)
        #                ,batched_data.max_fanout.view(-1, 1),batched_data.max_clock_network_capacitance.view(-1, 1)],dim=1)
        x = torch.cat([h,batched_data.CLOCK_PERIOD.view(-1, 1),batched_data.CORE_ASPECT_RATIO.view(-1, 1),
                       batched_data.CORE_UTILIZATION.view(-1, 1),batched_data.MAX_SKEW.view(-1, 1)
                       ,batched_data.MAX_FANOUT.view(-1, 1),batched_data.CTS_MAX_CAP.view(-1, 1)],dim=1)
        x = x.float()
        x = F.relu(self.fcs[0](x))
        for layer in range(1, self.fc_num_layer - 1):
            x = F.relu(self.fcs[layer](x))

        x = self.fcs[-1](x)
        
        return x