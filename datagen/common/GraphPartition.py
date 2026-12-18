# Packages for Graph Partitioning
import community
import metis
import leidenalg as la

# General Packages
import networkx as nx
import argparse,os,re
import os.path as osp
import pandas as pd
import random
import numpy as np

def graphPartitionLouvain():
    
    
    partitioned_graph =community.best_partition(nxDAG)
    
def graphPartitionLeiden():
    
    partitioned_graph = la.find_partition(nxDAG, la.ModularityVertexPartition)
    

def dumpGMLGraph(nxDAG,cmdArgs):
    if nx.is_directed(nxDAG):
        print("Graph is directed")
        if nx.is_directed_acyclic_graph(nxDAG):
            nx.write_graphml(nxDAG, cmdArgs.home_dir+'/dataset/graphml/'+cmdArgs.desname+'.graphml')
        else:
            print("Graph is not acyclic")
    else:
        print("Graph is not directed")
    nx.write_graphml(nxDAG, cmdArgs.home_dir+'/dataset/graphml/'+cmdArgs.desname+'.graphml')


def parseCmdLineArgs():
    parser = argparse.ArgumentParser(prog='Pytorch-geometric data conversion', description="Circuit characteristics")
    parser.add_argument('--version',action='version', version='1.0.0')
    parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Preliminary")
    parser.add_argument('--graphmlfile',required=True, help="Synthesized file name ex) sky130hd_coyote_tc_synth.v")
    parser.add_argument('--desname',required=True, help="Design name ex) coyote_tc")
    parser.add_argument('--corners', required=True, help="Corners ex)ff_n40C_1v95 or ss_n40C_1v60")

    return parser.parse_args()


def main():
    # Get the parser
    cmdArgs = parseCmdLineArgs()
    # Get graph from the verilog file
    if cmdArgs.partition == "louvain":
        nxDAG = graphPartitionLouvain(cmdArgs)
    elif cmdArgs.partition == "leiden":
        nxDAG = graphPartitionLeiden(cmdArgs)
    else:
        print("Graph partition not executed.")
    # Get graph statistics    
    dumpGMLGraph(nxDAG,cmdArgs)

if __name__ == '__main__':
    main()