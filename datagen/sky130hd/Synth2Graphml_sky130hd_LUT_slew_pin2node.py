# Coded by Donghyeon Koh
# cshard49@gmail.com

import networkx as nx
import argparse,os,re
import os.path as osp
import pandas as pd
import random
import numpy as np
import pickle

#############################################################
#Node types: 0-PI, 1-PO, 2-Internal
#Gate type: 0-Unassigned, 1-NOT, 2-AND, 0-BUFF
# 0- Node type, 1- Gate type, 2- Predecessors, 3- Successors
#############################################################

# pipoFlag = {
#     "PI" : 0,
#     "PO" : 1,
#     "Internal": 2
# }

def processCellAssignment(cell_name,corners,input_list,output_list,pin_name_list,
                          cell_setting,timing_setting,pin_setting,cell_name_setting,
                          in2gateDict,out2gateDict,idxCounter,DAG):
    srcIdxMapping = {}
    for input_name in input_list:
        nodeAttributedDict = {
        "node_id": input_name,
        "flag": pin_setting[pin_name_list[input_name]],
        "node_type": cell_name,
        "num_inputs": 0,
        "num_outputs": 0,
        # "set_load": cell_setting[cell_setting['name']==cell_name][pin_name_list[input_name]].values[0]
        }
        DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
        srcIdxMapping[input_name] = idxCounter
        # print(in2gateDict.keys())
        in2gateDict[input_name].append(idxCounter)        
        idxCounter+=1
    
    for output_name in output_list:            
        nodeAttributedDict = {
        "node_id": output_name,
        "flag": pin_setting[pin_name_list[output_name]],
        "node_type": cell_name,
        "num_inputs": 0,
        "num_outputs": 0,
        # "set_load": constraint_setting[constraint_setting['corners']==corners]["set_load"].values[0]
        }
        DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
        out2gateDict[output_name].append(idxCounter)
        
        for input_name in input_list:
            srcIdx = srcIdxMapping[input_name]
            # edgeAttributedDict = {
            # (idxCounter,srcIdx):{
            # "delay": transition_time + constraint_setting[constraint_setting['corners']==corners]["set_output_delay"].values[0], # output delay
            # "cell_area":cell_setting[cell_setting['name']==cell_name]["area"].values[0],
            # "cell_leakage_power":cell_setting[cell_setting['name']==cell_name]["cell_leakage_power"].values[0],
            # }
            # }
            # DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
            # DAG.add_edge(idxCounter,srcIdx,delay=transition_time + constraint_setting[constraint_setting['corners']==corners]["set_output_delay"].values[0])
            delay = np.float(timing_setting.loc[(timing_setting['name']==cell_name),pin_name_list[output_name]].values[0])
            DAG.add_edge(srcIdx,idxCounter,delay=delay)
            DAG.nodes[idxCounter]["num_inputs"] += 1
            DAG.nodes[srcIdx]["num_outputs"] += 1
            
        idxCounter += 1
        
    return idxCounter,in2gateDict,out2gateDict

def processSramAssignment(sram_name,corners,sram_io_dict,
                          sram_setting,timing_setting,pin_setting,cell_name_setting,
                          in2gateDict,out2gateDict,idxCounter,DAG):
    input_list = []
    output_list = []
    srcIdxMapping = {}
    for name in sram_io_dict.keys():
        if sram_setting[sram_setting['name'] == sram_name][name].values[0] == 0:
            output_list.append(name)
        else:
            input_list.append(name)
            for node_id in sram_io_dict[name]:
                srcIdxMapping[node_id] = []

        # for node_id in sram_io_dict[name]:
        #     srcIdxMapping[node_id] = []
    
    for input_name in input_list:
        for nodeid in sram_io_dict[input_name]:
            nodeAttributedDict = {
            "node_id": nodeid,
            "flag": pin_setting[input_name],
            "node_type": sram_name,
            "num_inputs": 0,
            "num_outputs": 0,
            # "set_load": sram_setting[sram_setting['name'] == sram_name][input_name].values[0]
            }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            # if sram_io_dict[input_name][idx][0]=='\\':
            #     srcIdxMapping[sram_io_dict[input_name][idx]].append(idxCounter)
            #     in2gateDict[sram_io_dict[input_name][idx]].append(idxCounter)   
            # else:
            srcIdxMapping[nodeid].append(idxCounter)
            in2gateDict[nodeid].append(idxCounter)        
            idxCounter+=1
    
    for output_name in output_list:
        for node__id in sram_io_dict[output_name]:
            nodeAttributedDict = {
            "node_id": node__id,
            "flag": pin_setting[output_name],
            "node_type": sram_name,
            "num_inputs": 0,
            "num_outputs": 0,
            # "set_load": constraint_setting[constraint_setting['corners']==corners]["set_load"].values[0]
            }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            out2gateDict[node__id].append(idxCounter)
            
            for input_name in input_list:
                for index in sram_io_dict[input_name]:
                    for indx in srcIdxMapping[index]:
                        srcIdx = indx
                        # edgeAttributedDict = {
                        # (idxCounter,srcIdx):{
                        # "delay": transition_time + constraint_setting[constraint_setting['corners']==corners]["set_output_delay"].values[0], # output delay
                        # "cell_area":sram_setting[sram_setting['name'] == sram_name]["area"].values[0],
                        # "cell_leakage_power":sram_setting[sram_setting['name'] == sram_name]["cell_leakage_power"].values[0],
                        # }
                        # }
                        # DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
                        # DAG.add_edge(idxCounter,srcIdx,delay=transition_time + constraint_setting[constraint_setting['corners']==corners]["set_output_delay"].values[0])
                        # timing_setting
                        # delay = timing_setting.loc[(timing_setting['name']==cell_name),pin_name_list[output_name]].values[0]
                        DAG.add_edge(srcIdx,idxCounter,delay=np.float(0.5))
                        DAG.nodes[idxCounter]["num_inputs"] += 1
                        DAG.nodes[srcIdx]["num_outputs"] += 1
                
            idxCounter += 1
        
    return idxCounter,in2gateDict,out2gateDict

def connectGates(corners,with_clock_port_index,timing_setting,pin_setting,
                 in2gateDict,out2gateDict,
                 PIIDMapping,POIDMapping,DAG):
    cell_name = timing_setting['name'].to_list()
    # edgeAttributedDict = {
    # "delay": 0, 
    # # input delay: no clock = set_input_delay from dict, clock = 0
    # "cell_area": 0,
    # "cell_leakage_power": 0,
    # }
    for wire_name in in2gateDict.keys():
        if wire_name in PIIDMapping.keys():
            for in2gate_index in in2gateDict[wire_name]:
                if not DAG.nodes[in2gate_index]["flag"] in with_clock_port_index:
                    # edgeAttributedDict = {
                    # (in2gate_index,PIIDMapping[wire_name]):{
                    # "delay": transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
                    # "cell_area": 0,
                    # "cell_leakage_power": 0,
                    # }}
                    # tmp_delay = constraint_setting[constraint_setting['corners']==corners]["set_input_delay"].values[0] + transition_time
                    # DAG.add_edge(in2gate_index,PIIDMapping[wire_name],delay=tmp_delay)
                    if DAG.nodes[in2gate_index]["node_type"] in cell_name:
                        key, _ = list(pin_setting.items())[DAG.nodes[in2gate_index]["flag"]]
                        delay = np.float(timing_setting.loc[(timing_setting['name']==cell_name),key].values[0])
                    else:
                        delay = np.float(0.5)
                    DAG.add_edge(PIIDMapping[wire_name],in2gate_index,delay=delay)
                    DAG.nodes[in2gate_index]["num_inputs"] += 1
                    DAG.nodes[PIIDMapping[wire_name]]["num_outputs"] += 1
                                    
                # if DAG.nodes[in2gate_index]["node_type"] in with_clock_port_index:
                #     # edgeAttributedDict = {
                #     # (in2gate_index,PIIDMapping[wire_name]):{
                #     # "delay": transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
                #     # "cell_area": 0,
                #     # "cell_leakage_power": 0,
                #     # }}
                #     tmp_delay = transition_time
                # else:
                #     tmp_delay = constraint_setting[constraint_setting['corners']==corners]["set_input_delay"].values[0] + transition_time
                # #     edgeAttributedDict = {
                # #     (in2gate_index,PIIDMapping[wire_name]):{
                # #     "delay": constraint_setting[constraint_setting['corners']==corners]["set_input_delay"].values[0] + transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
                # #     "cell_area": 0,
                # #     "cell_leakage_power": 0,
                # #     }}
                # # DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
                # DAG.add_edge(in2gate_index,PIIDMapping[wire_name],delay=tmp_delay)
                # DAG.nodes[in2gate_index]["num_inputs"] += 1
                # DAG.nodes[PIIDMapping[wire_name]]["num_outputs"] += 1
        elif wire_name in out2gateDict.keys():
            for in2gate_index in in2gateDict[wire_name]:
                for out2gate_index in out2gateDict[wire_name]:
                    if not DAG.nodes[in2gate_index]["flag"] in with_clock_port_index:
                        # edgeAttributedDict = {
                        # (in2gate_index,out2gate_index):{
                        # "delay": transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
                        # "cell_area": 0,
                        # "cell_leakage_power": 0,
                        # }}
                        # tmp_delay = constraint_setting[constraint_setting['corners']==corners]["set_input_delay"].values[0] + transition_time
                        # DAG.add_edge(in2gate_index,out2gate_index,delay=tmp_delay)
                        if DAG.nodes[in2gate_index]["node_type"] in cell_name:
                            key, _ = list(pin_setting.items())[DAG.nodes[in2gate_index]["flag"]]
                            delay = np.float(timing_setting.loc[(timing_setting['name']==cell_name),key].values[0])
                        else:
                            delay = np.float(0.5)
                        timing_setting
                        DAG.add_edge(out2gate_index,in2gate_index,delay=delay)
                        DAG.nodes[in2gate_index]["num_inputs"] += 1
                        DAG.nodes[out2gate_index]["num_outputs"] += 1
                    
                    # if DAG.nodes[in2gate_index]["node_type"] in with_clock_port_index:
                    #     # edgeAttributedDict = {
                    #     # (in2gate_index,out2gate_index):{
                    #     # "delay": transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
                    #     # "cell_area": 0,
                    #     # "cell_leakage_power": 0,
                    #     # }}
                    #     tmp_delay = transition_time
                    # else:
                    #     tmp_delay = constraint_setting[constraint_setting['corners']==corners]["set_input_delay"].values[0] + transition_time
                    # #     edgeAttributedDict = {
                    # #     (in2gate_index,out2gate_index):{
                    # #     "delay": constraint_setting[constraint_setting['corners']==corners]["set_input_delay"].values[0] + transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
                    # #     "cell_area": 0,
                    # #     "cell_leakage_power": 0,
                    # #     }}
                    # # DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
                    # DAG.add_edge(in2gate_index,out2gate_index,delay=tmp_delay)
                    # DAG.nodes[in2gate_index]["num_inputs"] += 1
                    # DAG.nodes[out2gate_index]["num_outputs"] += 1

    for wire_name in out2gateDict.keys():
        if wire_name in POIDMapping.keys():
            for out2gate_index in out2gateDict[wire_name]:
                # edgeAttributedDict = {
                # (POIDMapping[wire_name],out2gate_index):{
                # "delay": transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
                # "cell_area": 0,
                # "cell_leakage_power": 0,
                # }}
                # DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
                # DAG.add_edge(POIDMapping[wire_name],out2gate_index,delay=transition_time)
                if DAG.nodes[POIDMapping[wire_name]]["node_type"] in cell_name:
                    key, _ = list(pin_setting.items())[DAG.nodes[POIDMapping[wire_name]]["flag"]]
                    delay = np.float(timing_setting.loc[(timing_setting['name']==cell_name),key].values[0])
                else:
                    delay = np.float(0.5)
                timing_setting
                DAG.add_edge(out2gate_index,POIDMapping[wire_name],delay=delay)
                DAG.nodes[POIDMapping[wire_name]]["num_inputs"] += 1
                DAG.nodes[out2gate_index]["num_outputs"] += 1
        
def parseSynthesizedAndCreateGraph(cmdArgs):
    # Synthesized file to graph
    # Read csv file
    # constraint_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','constraint_data',cmdArgs.desname+'_constraint_reports.csv'))
    cell_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_reports','sky130hd','sky130_fd_sc_hd__'+cmdArgs.corners+'_cell_reports.csv'))
    # cell_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_pin_reports.csv')
    sram_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_reports','sky130hd','sky130hd_sram_cell_reports.csv'))
    timing_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_reports','sky130hd','sky130_fd_sc_hd__'+cmdArgs.corners+'_timing_reports.csv'))
    # sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_cell_reports.csv')
    # sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_pin_reports.csv')
    pin_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
    cell_name_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_index','sky130hd','sky130hd_cell_index.csv'))
    pin_setting=pin_setting.iloc[0].to_dict()
    cell_name_setting=cell_name_setting.iloc[0].to_dict()
    del pin_setting['Unnamed: 0']
    del cell_name_setting['Unnamed: 0']
    with open(os.path.join(str(cmdArgs.home_dir),'dataset','cell_index','sky130hd','sky130hd_clock_port.pickle'),'rb') as fp:
        with_clock_port_index = pickle.load(fp)
    exception_list = ['sky130_fd_sc_hd__conb_1']
    
    # Read in synthesized verilog file
    VerilogFile = open(os.path.join(cmdArgs.home_dir,'dataset','synth_data','Pratik_data','sky130hd_'+cmdArgs.desname+'_synth.v'),'r+')
    VerilogFileLines = VerilogFile.readlines()
    VerilogFile.close()
    
    # Define 
    PIIDMapping = {}
    POIDMapping = {}
    in2gateDict = {}
    out2gateDict = {}
    cell_name = None
    input_num = None
    
    # Define for sram
    sram_name = None
    
    DAG = nx.DiGraph()
    idxCounter = 0
    for line in VerilogFileLines:
        line = line.replace("\\","")
        line = line.replace(" ;",";")
        if len(line) == 0 or line.__contains__("module") or line.__contains__("/*") or line.__contains__("endmodule"):
            continue
        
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
                "flag": pin_setting["PI"],
                "node_type": "PI",
                "num_inputs": 0,
                "num_outputs": 0,
                # "set_load": 0
                }
                DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
                PIIDMapping[tmp_node_id] = idxCounter
                in2gateDict[tmp_node_id]=[]
                out2gateDict[tmp_node_id] = []
                idxCounter+=1
        
        elif m1:
            pi = m1.group(1)
            nodeAttributedDict = {
            "node_id": pi,
            "flag": pin_setting["PI"],
            "node_type": "PI",
            "num_inputs": 0,
            "num_outputs": 0,
            # "set_load": 0
            }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            PIIDMapping[pi] = idxCounter
            in2gateDict[pi]=[]
            out2gateDict[pi] = []
            idxCounter+=1
        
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
                "flag": pin_setting["PO"],
                "node_type": "PO",
                "num_inputs": 0,
                "num_outputs": 0,
                # "set_load": 0 # PO output_load?
                }
                DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
                POIDMapping[tmp_node_id] = idxCounter
                in2gateDict[tmp_node_id] = []
                out2gateDict[tmp_node_id]=[]
                idxCounter+=1
        
        elif m2:
            po = m2.group(1)
            nodeAttributedDict = {
            "node_id": po,
            "flag": pin_setting["PO"],
            "node_type": "PO",
            "num_inputs": 0,
            "num_outputs": 0,
            # "set_load": 0 # PO output_load?
            }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            POIDMapping[po] = idxCounter
            in2gateDict[po] = []
            out2gateDict[po]=[]
            idxCounter+=1
        
        # w1 = re.search(r"\s+wire\s+(\S+)\;",str(line)).group(1)
        # w2 = re.search(r"\s+wire\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line))
        if line.__contains__("wire "):
            # print("Reading in the wire")
            line = line.replace(" ","")
            w1 = re.search(r"wire(\S+)\;",str(line))
            w2 = re.search(r"wire\[([0-9]+)\:+([0-9]+)\](\S+)\;",str(line))
            # w1 = re.search("wire(.*?)\;",str(line))
            if w2:
                wi2 = w2.group(3)
                wi2_max = w2.group(1)
                wi2_min = w2.group(2)
                for x in range(int(wi2_min),int(wi2_max)+1):
                    tmp_node_id = str(wi2)+'['+str(x)+']'
                    if not tmp_node_id in in2gateDict.keys():
                        in2gateDict[tmp_node_id] = []
                    if not tmp_node_id in out2gateDict.keys():
                        out2gateDict[tmp_node_id]=[]
            
            elif w1:
                wi1 = w1.group(1)
            # nodeAttributedDict = {
                
            # }
            # DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            # PIPOIDMapping[po] = idxCounter
            # idxCounter+=1
                if not wi1 in in2gateDict.keys():
                    in2gateDict[wi1]=[]
                if not wi1 in out2gateDict.keys():
                    out2gateDict[wi1]=[]
            
            continue
        
        if line.__contains__(");"):
            if cell_name:
                idxCounter,in2gateDict,out2gateDict = processCellAssignment(cell_name,cmdArgs.corners,input_list,output_list,pin_name_list,
                                                                            cell_setting,timing_setting,pin_setting,cell_name_setting,
                                                                            in2gateDict,out2gateDict,idxCounter,DAG)
                cell_name = None
            elif sram_name:
                idxCounter,in2gateDict,out2gateDict = processSramAssignment(sram_name,cmdArgs.corners,sram_io_dict,
                                                                            sram_setting,timing_setting,pin_setting,cell_name_setting,
                                                                            in2gateDict,out2gateDict,idxCounter,DAG)
                sram_name = None
        
        if line.__contains__("sky130_fd_sc_hd"):
            cell_name = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
            # cell_number = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)      
            # print(cell_setting[cell_setting['name']==cell_name]['num_inputs'].values)
            input_num = cell_setting[cell_setting['name']==cell_name]['num_inputs'].values[0]
            output_num = cell_setting[cell_setting['name']==cell_name]['num_outputs'].values[0]
            current_input_num = 0
            current_output_num = 0
            input_list = []
            output_list = []
            pin_name_list = {}
            
        elif line.__contains__("sky130_sram"):
            sram_name =re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
            sram_io_dict = {}
            sram_pin_name_list = []
        
        else:
            if cell_name:
                line = line.replace(" ","")
                if cell_name in exception_list:
                    pin_name = re.search("\.(.*?)\((.*?)\)",str(line)).group(1)
                    pi = re.search("\.(.*?)\((.*?)\)",str(line)).group(2)
                    pin_name_list[pi]=pin_name
                    input_list.append(pi)
                    current_input_num = input_num
                elif input_num == current_input_num and output_num-1 > current_output_num:
                    pin_name = re.search("\.(.*?)\((.*?)\),",str(line)).group(1)
                    po = re.search("\.(.*?)\((.*?)\),",str(line)).group(2)
                    pin_name_list[po]=pin_name
                    output_list.append(po)
                    current_output_num =+ 1
                elif input_num == current_input_num and output_num -1 == current_output_num :
                    pin_name = re.search("\.(.*?)\((.*?)\)",str(line)).group(1)
                    po = re.search("\.(.*?)\((.*?)\)",str(line)).group(2)
                    pin_name_list[po]=pin_name
                    output_list.append(po)
                elif input_num > current_input_num:
                    pin_name = re.search("\.(.*?)\((.*?)\),",str(line)).group(1)
                    pi = re.search("\.(.*?)\((.*?)\),",str(line)).group(2)
                    pin_name_list[pi]=pin_name
                    input_list.append(pi)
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
                    sram_pin_name_list.append(pin_name)        
                elif bitwidth == 1:
                    p1 = re.search("\.(.*?)\((.*?)\),",str(line))
                    p2 = re.search("\.(.*?)\((.*?)\)",str(line))
                    if p1:
                        p = p1.group(2)
                    elif p2:
                        p = p2.group(2)
                    sram_io_dict[pin_name].append(p)
                    sram_pin_name_list.append(pin_name)
                else:
                    print("Critical Error Occured on loading SRAM setting.",line)
                    exit(1)
            
            else:
                # print("Skipped the line")
                continue
            
    connectGates(cmdArgs.corners,with_clock_port_index,timing_setting,pin_setting,
                in2gateDict,out2gateDict,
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
    nx.write_graphml(nxDAG, os.path.join(cmdArgs.home_dir,'dataset','graphml','pin2node',str(cmdArgs.corners),'sky130hd_'+cmdArgs.corners+'_'+cmdArgs.desname+'_pin2node.graphml'))

def parseCmdLineArgs():
    parser = argparse.ArgumentParser(prog='Pytorch-geometric data conversion', description="Circuit characteristics")
    parser.add_argument('--version',action='version', version='1.0.0')
    parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Preliminary")
    parser.add_argument('--desname',required=True, help="Design name ex) coyote_tc")
    parser.add_argument('--corners', required=True, help="Corners ex)ff_n40C_1v95 or ss_n40C_1v60")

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