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
    G = nx.read_graphml(cmdArgs.home_dir+'/dataset/graphml/'+cmdArgs.graphmlfile_cyclic+'.graphml')
    H = nx.read_graphml(cmdArgs.home_dir+'/dataset/graphml/'+cmdArgs.graphmlfile_acyclic+'.graphml')
    R = nx.difference(H,G)
    
    Print_node = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/Comparison_'+cmdArgs.graphmlfile_cyclic+"_and_"+cmdArgs.graphmlfile_acyclic+"_print_node.txt","w+")
    Print_edge = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/Comparison_'+cmdArgs.graphmlfile_cyclic+"_and_"+cmdArgs.graphmlfile_acyclic+"_print_edge.txt","w+")
    delim = "\n"
    
    for _, (j, node_dict) in enumerate(R.nodes(data=True)):
        Print_node.write("Node: "+j+delim)
        for key, value in node_dict.items():
            Print_node.write(key+": "+str(value)+delim)
    
    for _, (i,j,edge_dict) in enumerate(R.edges(data=True)):
        Print_edge.write("Edges from "+j+" to "+i+delim)
        for key, value in edge_dict.items():
            Print_node.write(key+": "+str(value)+delim)                   

    Print_node.close()
    Print_edge.close()
    

# def EditNodeandEdges(cmdArgs):
#     Synth_orig = open(cmdArgs.home_dir+'/dataset/synth_data/'+'sky130hs_'+cmdArgs.desname+"_synth.v","r")
#     Node_orig = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.desname+"_print_node.txt","r")
#     Edge_orig = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.desname+"_print_edge.txt","r")
    
    
    


def parseCmdLineArgs():
    parser = argparse.ArgumentParser(prog='Pytorch-geometric data conversion', description="Circuit characteristics")
    parser.add_argument('--version',action='version', version='1.0.0')
    parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Preliminary")
    parser.add_argument('--graphmlfile_cyclic',required=True, help="Graphml file name 1 ex) RocketTile_gate2node")
    parser.add_argument('--graphmlfile_acyclic',required=True, help="Graphml file name 2 ex) coyote_tc")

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