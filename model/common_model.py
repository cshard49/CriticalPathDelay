import torch,os
import torch_geometric
from torch.nn import Linear, Parameter
from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.utils import add_self_loops, degree, softmax
import torch.nn.functional as F
import pandas as pd


class GCNConv(MessagePassing):
    def __init__(self, in_channel, out_channel):
        super(GCNConv, self).__init__(aggr='add')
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


class GATLayer(MessagePassing):
    def __init__(self, in_channels, out_channels, dropout=0.6, concat=True, negative_slope=0.2):
        super().__init__(aggr='add')  # "add" aggregation
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.concat = concat
        self.dropout = dropout
        self.negative_slope = negative_slope

        # Linear transformation
        self.lin = Linear(in_channels, out_channels, bias=False)

        # Attention parameters
        self.att_l = Parameter(torch.Tensor(out_channels))
        self.att_r = Parameter(torch.Tensor(out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.lin.weight)
        torch.nn.init.xavier_uniform_(self.att_l.unsqueeze(0))
        torch.nn.init.xavier_uniform_(self.att_r.unsqueeze(0))

    def forward(self, x, edge_index):
        x = self.lin(x)  # [N, out_channels]
        return self.propagate(edge_index, x=x)

    def message(self, x_i, x_j, edge_index, size_i):
        # Compute attention coefficients
        alpha = (x_i * self.att_l).sum(dim=-1) + (x_j * self.att_r).sum(dim=-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, edge_index[0], num_nodes=size_i)

        # Apply dropout to attention weights
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        return x_j * alpha.unsqueeze(-1)

    def update(self, aggr_out):
        return aggr_out if self.concat else aggr_out.mean(dim=1)


class EGATLayer(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_dim, heads=1, concat=True, dropout=0.0):
        super().__init__(aggr='add')  # Aggregation: sum or mean
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.dropout = dropout

        # Linear projections
        self.lin_node = Linear(in_channels, heads * out_channels, bias=False)
        self.lin_edge = Linear(edge_dim, heads * out_channels, bias=False)
        # self.att = Parameter(torch.Tensor(1, heads, out_channels))
        self.attn_l = Parameter(torch.Tensor(1, heads, out_channels))
        self.attn_r = Parameter(torch.Tensor(1, heads, out_channels))
        self.attn_e = Parameter(torch.Tensor(1, heads, out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.lin_node.weight)
        torch.nn.init.xavier_uniform_(self.lin_edge.weight)
        torch.nn.init.xavier_uniform_(self.attn_l)
        torch.nn.init.xavier_uniform_(self.attn_r)
        torch.nn.init.xavier_uniform_(self.attn_e)

    def forward(self, x, edge_index, edge_attr):
        # x: [N, in_channels]
        # edge_attr: [E, edge_dim]
        x = self.lin_node(x)  # [N, heads * out_channels]
        edge_attr = self.lin_edge(edge_attr)  # [E, heads * out_channels]

        # Reshape for multi-head attention
        # x = x.view(-1, self.heads, self.out_channels)
        # edge_attr = edge_attr.view(-1, self.heads, self.out_channels)
        # x = x.view(-1, self.out_channels)
        # edge_attr = edge_attr.view(-1, self.out_channels)
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        # Compute attention coefficients
        # x_i, x_j, edge_attr: [E, heads, out_channels]
        x_i = x_i.view(-1, self.heads, self.out_channels)
        x_j = x_j.view(-1, self.heads, self.out_channels)
        edge_attr = edge_attr.view(-1, self.heads, self.out_channels)

        alpha = (
            (x_i * self.attn_l).sum(dim=-1) +
            (x_j * self.attn_r).sum(dim=-1) +
            (edge_attr * self.attn_e).sum(dim=-1)
        )  # [E, heads]

        # alpha = (x_i + x_j + edge_attr) * self.att  # [E, heads, out_channels]
        # alpha = alpha.sum(dim=-1)  # [E, heads]
        alpha = F.leaky_relu(alpha, 0.2)
        alpha = softmax(alpha, index, ptr, num_nodes=size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # Multiply by attention
        message = (x_j + edge_attr) * alpha.unsqueeze(-1)
        return message.view(-1,self.heads * self.out_channels)

    def update(self, aggr_out):
        if self.concat:
            return aggr_out.view(-1, self.heads * self.out_channels)
        else:
            return aggr_out.mean(dim=1)


class GNN(torch.nn.Module):

    def __init__(self, node_encoder, gnn_node, n_class, num_layer = 3, fc_num_layer = 3, emb_dim = 262, hidden_dim = 128):
        super(GNN, self).__init__()
        
        self.node_encoder = node_encoder
        self.n_class = n_class
        
        self.num_layer = num_layer
        self.fc_num_layer = fc_num_layer
        
        self.gnn_node = gnn_node
        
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
        
        x = torch.cat([h,batched_data.CLOCK_PERIOD.view(-1, 1),batched_data.CORE_ASPECT_RATIO.view(-1, 1),
                       batched_data.CORE_UTILIZATION.view(-1, 1),batched_data.MAX_SKEW.view(-1, 1)
                       ,batched_data.MAX_FANOUT.view(-1, 1),batched_data.CTS_MAX_CAP.view(-1, 1)],dim=1)
        x = x.float()
        x = F.relu(self.fcs[0](x))
        for layer in range(1, self.fc_num_layer - 1):
            x = F.relu(self.fcs[layer](x))

        x = self.fcs[-1](x)
        
        return x


class GNN_EGAT(torch.nn.Module):

    def __init__(self, node_encoder, gnn_node, n_class, edge_dim, num_layer = 3, fc_num_layer = 3, emb_dim = 262, hidden_dim = 128):
        super(GNN_EGAT, self).__init__()
        
        self.node_encoder = node_encoder
        self.n_class = n_class
        
        self.num_layer = num_layer
        self.fc_num_layer = fc_num_layer
        
        self.gnn_node = gnn_node
        
        self.edge_reg = torch.nn.Sequential(
            torch.nn.Linear(edge_dim + 2 * hidden_dim,edge_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(edge_dim, 2)
        )
        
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
        
        row, col = batched_data.edge_index
        edge_input = torch.cat([h_node[row], h_node[col], batched_data.delay], dim=-1)
        y = self.edge_reg(edge_input)
        
        
        x = torch.cat([h,batched_data.CLOCK_PERIOD.view(-1, 1),batched_data.CORE_ASPECT_RATIO.view(-1, 1),
                       batched_data.CORE_UTILIZATION.view(-1, 1),batched_data.MAX_SKEW.view(-1, 1)
                       ,batched_data.MAX_FANOUT.view(-1, 1),batched_data.CTS_MAX_CAP.view(-1, 1)],dim=1)
        x = x.float()
        x = F.relu(self.fcs[0](x))
        for layer in range(1, self.fc_num_layer - 1):
            x = F.relu(self.fcs[layer](x))

        x = self.fcs[-1](x)
        
        return x, y