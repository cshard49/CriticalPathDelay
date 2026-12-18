# Coded by Donghyeon Koh
# cshard49@gmail.com

import networkx as nx
import argparse,os,re
import os.path as osp
import pandas as pd
import random
import numpy as np
import pickle

pipoFlag = {
    "PI" : 0,
    "PO" : 1,
    "Internal": 2
}

def connectGates(with_clock_cell_list,
                 inputgateDict,outputgateDict,gateIDMapping,
                 PIIDMapping,POIDMapping,DAG):

    for node_number in inputgateDict.keys():
        for in2gate_wire in inputgateDict[node_number]:
            if in2gate_wire in PIIDMapping.keys() and not DAG.nodes[gateIDMapping[node_number]]["node_type"] in with_clock_cell_list:
                srcIdx = PIIDMapping[in2gate_wire]
                targetIdx = gateIDMapping[node_number]
                DAG.add_edge(targetIdx,srcIdx)
                DAG.nodes[targetIdx]["num_inputs"] += 1
                DAG.nodes[srcIdx]["num_outputs"] += 1
        
        for out_name in outputgateDict.keys():
            intersection = [x for x in inputgateDict[node_number] if x in outputgateDict[out_name]]
            if intersection and not DAG.nodes[gateIDMapping[node_number]]["node_type"] in with_clock_cell_list:
                for x in range(len(intersection)):
                    srcIdx = gateIDMapping[out_name]
                    targetIdx = gateIDMapping[node_number]
                    DAG.add_edge(targetIdx,srcIdx)
                    DAG.nodes[targetIdx]["num_inputs"] += 1
                    DAG.nodes[srcIdx]["num_outputs"] += 1

    for out_name in outputgateDict.keys():
        for out2gate_wire in outputgateDict[out_name]:
            if out2gate_wire in POIDMapping.keys():
                srcIdx = gateIDMapping[out_name]
                targetIdx = POIDMapping[out2gate_wire]
                DAG.add_edge(targetIdx,srcIdx)
                DAG.nodes[targetIdx]["num_inputs"] += 1
                DAG.nodes[srcIdx]["num_outputs"] += 1
        


def parseSynthesizedAndCreateGraph(cmdArgs):
    # Synthesized file to graph
    # Read csv file
    # constraint_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/constraint_data/'+cmdArgs.desname+'_constraint_reports.csv')
    cell_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_data','sky130_fd_sc_hs__'+cmdArgs.corners+'_cell_reports.csv'))
    # sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_'+'sky130_fd_sc_hs_cell_reports.csv')
    sram_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_data','sky130hs_sram_cell_reports.csv'))
    # sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_cell_reports.csv')
    # sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_pin_reports.csv')    
    # sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sram_pin_report.csv')
    exception_list = ['sky130_fd_sc_hs__conb_1']
    with open(os.path.join(str(cmdArgs.home_dir)+'dataset','cell_data','sky130hs_clock_cell.pickle'),'rb') as fp:
        with_clock_cell_list = pickle.load(fp)
    
    # Read in synthesized verilog file
    VerilogFile = open(os.path.join(cmdArgs.home_dir+'dataset','synth_data','sky130hs_'+cmdArgs.desname+'_synth.v'),'r+')
    VerilogFileLines = VerilogFile.readlines()
    VerilogFile.close()
    
    # Define 
    PIIDMapping = {}
    POIDMapping = {}
    gateIDMapping = {}
    inputgateDict = {}
    outputgateDict = {}
    cell_name = None
    input_num = None
    
    # Define for sram
    sram_name = None
    
    DAG = nx.DiGraph()
    idxCounter = 0
    for line in VerilogFileLines:
        line = line.replace("\\","")
        # print(line)
        if len(line) == 0 or line.__contains__("module") or line.__contains__("/*") or line.__contains__("endmodule"):
            # print("Skipped the line")
            continue
        # elif line.__contains__("input"):
        #     if line.__contains__("["):
        p1 = re.search(r"\s+input\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line))
        m1 = re.search(r"\s+input\s+(\S+)\;",str(line))
        if p1:
            pi = p1.group(3)
            pi_max = p1.group(1)
            pi_min = p1.group(2)
            for x in range(int(pi_min),int(pi_max)+1):
                tmp_node_id = str(pi)+'['+str(x)+']'
                nodeAttributedDict = {
                "node_id": tmp_node_id,
                "pi/po_flag": pipoFlag["PI"],
                "node_type": "PI",
                "num_inputs": 0,
                "num_outputs": 0,
                "cell_area": 0,
                "cell_leakage_power": 0
                }
                DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
                PIIDMapping[tmp_node_id] = idxCounter
                # in2gateDict[tmp_node_id]=[]
                # out2gateDict[tmp_node_id] = []
                idxCounter+=1
        # else:
        #     m1 = re.search(r"\s+input\s+(\S+)\;",str(line))
        if m1:
            pi = m1.group(1)
            nodeAttributedDict = {
            "node_id": pi,
            "pi/po_flag": pipoFlag["PI"],
            "node_type": "PI",
            "num_inputs": 0,
            "num_outputs": 0,
            "cell_area": 0,
            "cell_leakage_power": 0
            }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            PIIDMapping[pi] = idxCounter
            # in2gateDict[pi]=[]
            # out2gateDict[pi] = []
            idxCounter+=1
        # if line.__contains__("output"):
        #     if line.__contains__("["):
        p2 = re.search(r"\s+output\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line))
        m2 = re.search(r"\s+output\s+(\S+)\;",str(line))
        if p2:
            po = p2.group(3)
            po_max = p2.group(1)
            po_min = p2.group(2)
            for x in range(int(po_min),int(po_max)+1):
                tmp_node_id = str(po)+'['+str(x)+']'
                nodeAttributedDict = {
                "node_id": tmp_node_id,
                "pi/po_flag": pipoFlag["PO"],
                "node_type": "PO",
                "num_inputs": 0,
                "num_outputs": 0,
                "cell_area": 0,
                "cell_leakage_power": 0
                }
                DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
                POIDMapping[tmp_node_id] = idxCounter
                # in2gateDict[tmp_node_id] = []
                # out2gateDict[tmp_node_id]=[]
                idxCounter+=1
        # else:
        #     m2 = re.search(r"\s+output\s+(\S+)\;",str(line))
        if m2:
            po = m2.group(1)
            nodeAttributedDict = {
            "node_id": po,
            "pi/po_flag": pipoFlag["PO"],
            "node_type": "PO",
            "num_inputs": 0,
            "num_outputs": 0,
            "cell_area": 0,
            "cell_leakage_power": 0
            }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            POIDMapping[po] = idxCounter
            # in2gateDict[po] = []
            # out2gateDict[po]=[]
            idxCounter+=1
                
        if line.__contains__("wire "):
            line = line.replace(" ","")
            wi = re.search("wire(.*?)\;",str(line)).group(1)
            # in2gateDict[wi]=[]
            # out2gateDict[wi]=[]
            continue
        
        if line.__contains__(");"):
            if cell_name:
                cell_name = None
            elif sram_name:
                for name in sram_io_dict.keys():
                    if sram_setting[sram_setting['name'] == sram_name][name].values[0] == 0:
                        outputgateDict[sram_number].extend(sram_io_dict[name])
                    else:
                        inputgateDict[sram_number].extend(sram_io_dict[name])
                sram_name = None
                
        if line.__contains__("sky130_fd_sc_hs"):
            cell_name = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
            cell_number = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)
            nodeAttributedDict = {
                "node_id": cell_number,
                "pi/po_flag": pipoFlag["Internal"],
                "node_type": cell_name,
                "num_inputs": 0,
                "num_outputs": 0,
                "cell_area": cell_setting[cell_setting['name']==cell_name]["area"].values[0],
                "cell_leakage_power": cell_setting[cell_setting['name']==cell_name]["cell_leakage_power"].values[0]
                }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            gateIDMapping[cell_number] = idxCounter
            inputgateDict[cell_number] = []
            outputgateDict[cell_number]=[]
            idxCounter+=1

            # print(cell_setting[cell_setting['name']==cell_name]['num_inputs'].values)
            input_num = cell_setting[cell_setting['name']==cell_name]['num_inputs'].values[0]
            output_num = cell_setting[cell_setting['name']==cell_name]['num_outputs'].values[0]
            current_input_num = 0
            current_output_num = 0
        
        elif line.__contains__("sky130_sram"):
            sram_name =re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
            sram_number = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)
            nodeAttributedDict = {
                "node_id": sram_number,
                "pi/po_flag": pipoFlag["Internal"],
                "node_type": sram_name,
                "num_inputs": 0,
                "num_outputs": 0,
                "cell_area": sram_setting[sram_setting['name'] == sram_name]["area"].values[0],
                "cell_leakage_power": sram_setting[sram_setting['name'] == sram_name]["cell_leakage_power"].values[0]
                }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            gateIDMapping[sram_number] = idxCounter
            inputgateDict[sram_number] = []
            outputgateDict[sram_number]=[]
            sram_io_dict = {}
            idxCounter+=1
            
        else:
            if cell_name:
                line = line.replace(" ","")
                # print(cell_name)
                # print(line)
                if cell_name in exception_list:
                    # pin_name = re.search("\.(.*?)\((.*?)\)",str(line)).group(1)
                    pi = re.search("\.(.*?)\((.*?)\)",str(line)).group(2)
                    # pin_name_list[pi]=pin_name
                    inputgateDict[cell_number].append(pi)
                    current_input_num = input_num
                elif input_num == current_input_num and output_num-1 > current_output_num:
                    # pin_name = re.search("\.(.*?)\((.*?)\),",str(line)).group(1)
                    po = re.search("\.(.*?)\((.*?)\),",str(line)).group(2)
                    # pin_name_list[po]=pin_name
                    outputgateDict[cell_number].append(po)
                    current_output_num =+ 1
                elif input_num == current_input_num and output_num -1 == current_output_num :
                    # pin_name = re.search("\.(.*?)\((.*?)\)",str(line)).group(1)
                    po = re.search("\.(.*?)\((.*?)\)",str(line)).group(2)
                    # pin_name_list[po]=pin_name
                    outputgateDict[cell_number].append(po)
                elif input_num > current_input_num:
                    # pin_name = re.search("\.(.*?)\((.*?)\),",str(line)).group(1)
                    pi = re.search("\.(.*?)\((.*?)\),",str(line)).group(2)
                    # pin_name_list[pi]=pin_name
                    inputgateDict[cell_number].append(pi)
                    current_input_num += 1
            
            elif sram_name:
                line = line.replace(" ","")
                # search_reg = "\.(.*?)\("
                pin_name = re.search("\.(.*?)\(", str(line)).group(1)
                bitwidth = sram_setting[sram_setting['name'] == sram_name][pin_name+'_bitwidth'].values[0]
                sram_io_dict[pin_name] = []
                if bitwidth > 1:
                    search_reg = "\.(.*?)\({"
                    for idx in range(int(bitwidth)-1):
                        search_reg += "(.*?),"
                    search_reg += "(.*?)\}\),"
                    for idx in range(int(bitwidth)):
                        p = re.search(search_reg,str(line)).group(idx+2)
                        sram_io_dict[pin_name].append(p)
                elif bitwidth == 1:
                    p1 = re.search("\.(.*?)\((.*?)\),",str(line))
                    p2 = re.search("\.(.*?)\((.*?)\)",str(line))
                    if p1:
                        p = p1.group(2)
                    elif p2:
                        p = p2.group(2)
                    sram_io_dict[pin_name].append(p)
                else:
                    print("Critical Error Occured on loading SRAM setting.",line)
                    exit(1)
            else:
                # print("Skipped the line")
                continue
        # if line.__contains__("endmodule") or len(line) == 0 or line.__contains__("module"):
        #     continue

    # print("Connecting Gates with wires")
    connectGates(with_clock_cell_list,
                inputgateDict,outputgateDict,gateIDMapping,
                PIIDMapping,POIDMapping,DAG)
    return DAG


def dumpGMLGraph(nxDAG,cmdArgs):
    if nx.is_directed(nxDAG):
        print("Graph is directed")
        if nx.is_directed_acyclic_graph(nxDAG):
            # nx.write_graphml(nxDAG, cmdArgs.home_dir+'/dataset/graphml/'+cmdArgs.desname+'.graphml')
            print("Graph is acyclic")
        else:
            print("Graph is not acyclic")
            print(list(nx.find_cycle(nxDAG, orientation="ignore")))
    else:
        print("Graph is not directed")
    nx.write_graphml(nxDAG, os.path.join(cmdArgs.home_dir,'dataset','graphml','gate2node',str(cmdArgs.corners),'sky130hs_'+cmdArgs.corners+'_'+cmdArgs.desname+'_gate2node.graphml'))

def parseCmdLineArgs():
    parser = argparse.ArgumentParser(prog='Pytorch-geometric data conversion', description="Circuit characteristics")
    parser.add_argument('--version',action='version', version='1.0.0')
    parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Github/Preliminary/")
    parser.add_argument('--desname',required=True, help="Design name ex) coyote_tc")
    parser.add_argument('--corners', required=True, help="Corners ex)ff_n40C_1v95, ss_n40C_1v60, tt_100C_1v80, or tt_025C_1v80")

    return parser.parse_args()

def main():
    # Get the parser
    cmdArgs = parseCmdLineArgs()
    # Get graph from the verilog file
    nxDAG = parseSynthesizedAndCreateGraph(cmdArgs)
    # Get graph statistics    
    dumpGMLGraph(nxDAG,cmdArgs)

if __name__ == '__main__':
    main()