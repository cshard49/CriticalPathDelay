# Coded by Donghyeon Koh
# cshard49@gmail.com

import networkx as nx
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#############################################################
#Node types: 0-PI, 1-PO, 2-Internal
#Gate type: 0-Unassigned, 1-NOT, 2-AND, 0-BUFF
# 0- Node type, 1- Gate type, 2- Predecessors, 3- Successors
#############################################################


def PrintNodeandEdges(cmdArgs):
    # Read csv file
    constraint_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/constraint_data/'+cmdArgs.desname+'_constraint_reports.csv')
    cell_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_cell_reports.csv')
    cell_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_pin_reports.csv')
    # sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_cell_reports.csv')    
    # sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_pin_reports.csv')

    # sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_'+'sky130_fd_sc_hs_cell_reports.csv')
    # sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sram_pin_report.csv')

    # Set node type for one hot encoding
    pin_setting = {
        "PI" : 0,
        "PO" : 1
    }
    pin_setting_list = np.array(cell_pin_setting['pin_name'].values)
    for index, pin_set in enumerate(pin_setting_list):
        pin_setting[pin_set] = index+2
        
    cell_name_setting = {
        "PI" : 0,
        "PO" : 1
    }
    cell_name_setting_list = np.array(cell_setting["name"].values)
    for index, cell_set in enumerate(cell_name_setting_list):
        cell_name_setting[cell_set] = index+2
    
    
    G = nx.read_graphml(cmdArgs.home_dir+'/dataset/graphml/'+cmdArgs.graphmlfile+'.graphml')
    
    Print_node = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.graphmlfile+"_print_node.txt","w+")
    Print_edge = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.graphmlfile+"_print_edge.txt","w+")
    delim = "\n"
    
    for _, (j, node_dict) in enumerate(G.nodes(data=True)):
        Print_node.write("Node: "+j+delim)
        for key, value in node_dict.items():
            Print_node.write(key+": "+str(value)+delim)
    
    for _, (i,j,edge_dict) in enumerate(G.edges(data=True)):
        Print_edge.write("Edges from "+j+" to "+i+delim)
        for key, value in edge_dict.items():
            Print_node.write(key+": "+str(value)+delim)                   

    Print_node.close()
    Print_edge.close()
    nx.draw(G)
    plt.savefig(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.graphmlfile+"_graph.png")


# def EditNodeandEdges(cmdArgs):
#     Synth_orig = open(cmdArgs.home_dir+'/dataset/synth_data/'+'sky130hs_'+cmdArgs.desname+"_synth.v","r")
#     Node_orig = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.desname+"_print_node.txt","r")
#     Edge_orig = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.desname+"_print_edge.txt","r")
    
    
    


def parseCmdLineArgs():
    parser = argparse.ArgumentParser(prog='Pytorch-geometric data conversion', description="Circuit characteristics")
    parser.add_argument('--version',action='version', version='1.0.0')
    parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Preliminary")
    parser.add_argument('--graphmlfile',required=True, help="Synthesized file name ex) RocketTile_gate2node")
    parser.add_argument('--desname',required=True, help="Design name ex) coyote_tc")
    parser.add_argument('--corners', required=True, help="Corners ex)ff_n40C_1v95 or ss_n40C_1v60")

    return parser.parse_args()

def main():
    # Get the parser
    cmdArgs = parseCmdLineArgs()
    # Get graph from the verilog file
    PrintNodeandEdges(cmdArgs)
    # EditNodeandEdges(cmdArgs)
    # Get graph statistics    

if __name__ == '__main__':
    main()