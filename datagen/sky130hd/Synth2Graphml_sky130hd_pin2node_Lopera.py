# Coded by Donghyeon Koh
# cshard49@gmail.com

import argparse,os,re,pickle
import networkx as nx
import pandas as pd
import numpy as np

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

def processCellAssignment(cell_name,cell_number,input_list,output_list,pin_name_list,
                          cell_internal_delay_setting,pin_setting,cell_name_setting,
                          in2gateDict,out2gateDict,idxCounter,DAG):
    srcIdxMapping = {}
    for input_name in input_list:
        nodeAttributedDict = {
        "node_id": input_name,
        "flag": pin_setting[pin_name_list[input_name]],
        "node_type": cell_name_setting[cell_name],
        "instance": cell_number,
        "num_inputs": 0,
        "num_outputs": 0
        }
        DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
        srcIdxMapping[input_name] = idxCounter
        in2gateDict[input_name].append(idxCounter)        
        idxCounter+=1
    
    for output_name in output_list:            
        nodeAttributedDict = {
        "node_id": output_name,
        "flag": pin_setting[pin_name_list[output_name]],
        "node_type": cell_name_setting[cell_name],
        "instance": cell_number,
        "num_inputs": 0,
        "num_outputs": 0
        }
        DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
        out2gateDict[output_name].append(idxCounter)
        
        for input_name in input_list:
            srcIdx = srcIdxMapping[input_name] 
            # delay = timing_setting.loc[(timing_setting['name']==cell_name),pin_name_list[output_name]].values[0]
            out_pin_name, _ = list(pin_setting.items())[pin_setting[pin_name_list[output_name]]]
            in_pin_name, _ = list(pin_setting.items())[pin_setting[pin_name_list[input_name]]]
            # print(in_pin_name)
            # print(cell_internal_delay_setting[cell_number+"/"+out_pin_name].keys())
            if cell_number+"/"+out_pin_name in cell_internal_delay_setting.keys():
                if in_pin_name in cell_internal_delay_setting[cell_number+"/"+out_pin_name].keys():
                    delay = cell_internal_delay_setting[cell_number+"/"+out_pin_name][in_pin_name]
                    DAG.add_edge(srcIdx,idxCounter,edge_label=delay)
                    DAG.add_edge(srcIdx,idxCounter,delay=[np.float(0.0),np.float(0.0)])
                    DAG.nodes[idxCounter]["num_inputs"] += 1
                    DAG.nodes[srcIdx]["num_outputs"] += 1
            
        idxCounter += 1
        
    return idxCounter,in2gateDict,out2gateDict

def processSramAssignment(sram_name,sram_number,sram_io_dict,
                          sram_setting,cell_internal_delay_setting,pin_setting,cell_name_setting,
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
            "node_type": cell_name_setting[sram_name],
            "instance": sram_number,
            "num_inputs": 0,
            "num_outputs": 0
            }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            srcIdxMapping[nodeid].append(idxCounter)
            in2gateDict[nodeid].append(idxCounter)        
            idxCounter+=1
    
    for output_name in output_list:
        for node__id in sram_io_dict[output_name]:
            nodeAttributedDict = {
            "node_id": node__id,
            "flag": pin_setting[output_name],
            "node_type": cell_name_setting[sram_name],
            "instance": sram_number,
            "num_inputs": 0,
            "num_outputs": 0
            }
            DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
            out2gateDict[node__id].append(idxCounter)
            
            for input_name in input_list:
                for index in sram_io_dict[input_name]:
                    for indx in srcIdxMapping[index]:
                        srcIdx = indx
                        # delay = timing_setting.loc[(timing_setting['name']==cell_name),pin_name_list[output_name]].values[0]
                        # pin_name, _ = list(pin_setting.items())[pin_setting[output_name]]
                        out_pin_name, _ = list(pin_setting.items())[pin_setting[output_name]]
                        # in_pin_name, _ = list(pin_setting.items())[pin_setting[input_name]]
                        if out_pin_name in cell_internal_delay_setting[sram_number][out_pin_name].keys():
                            delay = [cell_internal_delay_setting[sram_number][out_pin_name][1],cell_internal_delay_setting[sram_number][out_pin_name][2]]
                            DAG.add_edge(srcIdx,idxCounter,edge_label=delay)
                            DAG.add_edge(srcIdx,idxCounter,delay=[np.float(0.0),np.float(0.0)])
                            DAG.nodes[idxCounter]["num_inputs"] += 1
                            DAG.nodes[srcIdx]["num_outputs"] += 1
                
            idxCounter += 1
        
    return idxCounter,in2gateDict,out2gateDict

def connectGates(with_clock_port_index,
                input_cell_slew_setting,output_port_slew_setting,output_cell_slew_setting,total_port_slew_setting,
                pin_setting,in2gateDict,out2gateDict,
                PIIDMapping,POIDMapping,DAG):
    
    for wire_name in in2gateDict.keys():
        if wire_name in PIIDMapping.keys():
            for in2gate_index in in2gateDict[wire_name]:
                if not DAG.nodes[in2gate_index]["flag"] in with_clock_port_index:
                    
                    out_pin_name, _ = list(pin_setting.items())[DAG.nodes[in2gate_index]["flag"]]
                    # in2pin_name, _ = list(pin_setting.items())[DAG.nodes[PIIDMapping[wire_name]]["flag"]]
                    # if DAG.nodes[in2gate_index]["node_type"] in cell_name:
                    #     key, _ = list(pin_setting.items())[DAG.nodes[in2gate_index]["flag"]]
                    #     delay = timing_setting.loc[(timing_setting['name']==cell_name),key].values[0]
                    # else:
                    #     delay = 0.5
                    tmp_rise_delay = np.float(input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out_pin_name][1]) - np.float(input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out_pin_name][0])
                    tmp_fall_delay = np.float(input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out_pin_name][3]) - np.float(input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out_pin_name][2])
                    delay = [tmp_rise_delay,tmp_fall_delay]
                    # delay = input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out2pin_name]
                    # edge_label = input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out2pin_name]
                    DAG.add_edge(PIIDMapping[wire_name],in2gate_index,delay=delay)
                    DAG.add_edge(PIIDMapping[wire_name],in2gate_index,edge_label=delay)
                    DAG.nodes[in2gate_index]["num_inputs"] += 1
                    DAG.nodes[PIIDMapping[wire_name]]["num_outputs"] += 1
                                    
        elif wire_name in out2gateDict.keys():
            for in2gate_index in in2gateDict[wire_name]:
                for out2gate_index in out2gateDict[wire_name]:
                    if not DAG.nodes[in2gate_index]["flag"] in with_clock_port_index:
                        
                        out_pin_name, _ = list(pin_setting.items())[DAG.nodes[in2gate_index]["flag"]]
                        in_pin_name, _ = list(pin_setting.items())[DAG.nodes[out2gate_index]["flag"]]
                        # if DAG.nodes[in2gate_index]["node_type"] in cell_name:
                        #     key, _ = list(pin_setting.items())[DAG.nodes[in2gate_index]["flag"]]
                        #     delay = timing_setting.loc[(timing_setting['name']==cell_name),key].values[0]
                        # else:
                        #     delay = 0.5
                        tmp_rise_delay = np.float(input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out_pin_name][1]) - np.float(input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out_pin_name][0])
                        tmp_fall_delay = np.float(input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out_pin_name][3]) - np.float(input_cell_slew_setting[DAG.nodes[in2gate_index]["instance"]][out_pin_name][2])
                        delay = [tmp_rise_delay,tmp_fall_delay]
                        # print(in_pin_name)
                        # print(out2gate_index)
                        # print(DAG.nodes[out2gate_index]["instance"])
                        if in_pin_name in output_cell_slew_setting[DAG.nodes[out2gate_index]["instance"]].keys():
                            tmp_label_rise_delay = np.float(output_cell_slew_setting[DAG.nodes[out2gate_index]["instance"]][in_pin_name][1]) - np.float(output_cell_slew_setting[DAG.nodes[out2gate_index]["instance"]][in_pin_name][0])
                            tmp_label_fall_delay = np.float(output_cell_slew_setting[DAG.nodes[out2gate_index]["instance"]][in_pin_name][3]) - np.float(output_cell_slew_setting[DAG.nodes[out2gate_index]["instance"]][in_pin_name][2])
                        else:
                            tmp_label_rise_delay = np.float(total_port_slew_setting[DAG.nodes[out2gate_index]["instance"]][in_pin_name][1]) - np.float(total_port_slew_setting[DAG.nodes[out2gate_index]["instance"]][in_pin_name][0])
                            tmp_label_fall_delay = np.float(total_port_slew_setting[DAG.nodes[out2gate_index]["instance"]][in_pin_name][3]) - np.float(total_port_slew_setting[DAG.nodes[out2gate_index]["instance"]][in_pin_name][2])
                        
                        edge_label = [tmp_label_rise_delay,tmp_label_fall_delay]
                        DAG.add_edge(out2gate_index,in2gate_index,delay=delay)
                        DAG.add_edge(out2gate_index,in2gate_index,edge_label=edge_label)
                        DAG.nodes[in2gate_index]["num_inputs"] += 1
                        DAG.nodes[out2gate_index]["num_outputs"] += 1

    for wire_name in out2gateDict.keys():
        if wire_name in POIDMapping.keys():
            for out2gate_index in out2gateDict[wire_name]:
                
                # pin_name, _ = list(pin_setting.items())[DAG.nodes[POIDMapping[wire_name]]["flag"]]
                # if DAG.nodes[POIDMapping[wire_name]]["node_type"] in cell_name:
                #     key, _ = list(pin_setting.items())[DAG.nodes[POIDMapping[wire_name]]["flag"]]
                #     delay = timing_setting.loc[(timing_setting['name']==cell_name),key].values[0]
                # else:
                #     delay = 0.5       
                tmp_label_rise_delay = np.float(output_port_slew_setting[DAG.nodes[POIDMapping[wire_name]]["node_id"]][1]) - np.float(output_port_slew_setting[DAG.nodes[POIDMapping[wire_name]]["node_id"]][0])
                tmp_label_fall_delay = np.float(output_port_slew_setting[DAG.nodes[POIDMapping[wire_name]]["node_id"]][3]) - np.float(output_port_slew_setting[DAG.nodes[POIDMapping[wire_name]]["node_id"]][2])
                edge_label = [tmp_label_rise_delay,tmp_label_fall_delay]         
                DAG.add_edge(out2gate_index,POIDMapping[wire_name],edge_label=edge_label)
                DAG.add_edge(out2gate_index,POIDMapping[wire_name],delay=[np.float(0.0),np.float(0.0)])
                DAG.nodes[POIDMapping[wire_name]]["num_inputs"] += 1
                DAG.nodes[out2gate_index]["num_outputs"] += 1
        
def parseSynthesizedAndCreateGraph(cmdArgs):
    # Synthesized file to graph
    # Read csv file
    # constraint_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','constraint_data',cmdArgs.desname+'_constraint_reports.csv'))
    cell_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_reports','sky130hd','sky130_fd_sc_hd__'+cmdArgs.corners+'_cell_reports.csv'))
    # cell_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_pin_reports.csv')
    sram_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_reports','sky130hd','sky130hd_sram_cell_reports.csv'))
    # timing_setting = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_reports','sky130hd','sky130_fd_sc_hd__'+cmdArgs.corners+'_timing_reports.csv'))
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
    
    with open(os.path.join(str(cmdArgs.home_dir),'dataset','slew_reports','output_slew','cell_pin_dict',cmdArgs.desname+'_cell_pin_dict.pickle'),'rb') as fp:
        output_cell_slew_setting = pickle.load(fp)
    with open(os.path.join(str(cmdArgs.home_dir),'dataset','slew_reports','output_slew','port_dict',cmdArgs.desname+'_port_dict.pickle'),'rb') as fp:
        output_port_slew_setting = pickle.load(fp)
    with open(os.path.join(str(cmdArgs.home_dir),'dataset','slew_reports','input_slew','cell_pin_dict',cmdArgs.desname+'_cell_pin_dict.pickle'),'rb') as fp:
        input_cell_slew_setting = pickle.load(fp)
    # with open(os.path.join(str(cmdArgs.home_dir),'dataset','slew_reports','input_slew','port_dict',cmdArgs.desname+'_port_dict.pickle'),'rb') as fp:
    #     input_port_slew_setting = pickle.load(fp)
    with open(os.path.join(str(cmdArgs.home_dir),'dataset','slew_reports','total','cell_pin_dict',cmdArgs.desname+'_cell_pin_dict.pickle'),'rb') as fp:
        total_port_slew_setting = pickle.load(fp)
        # output_timing_setting = pickle.load(fp)
    
    with open(os.path.join(str(cmdArgs.home_dir),'dataset','cell_delay','cell_pin_dict',cmdArgs.desname+'_cell_pin_dict.pickle'),'rb') as fp:
        cell_internal_delay_setting = pickle.load(fp)
    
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
    cell_number = None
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
                "node_type": cell_name_setting["PI"],
                "instance": "PI",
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
            "node_type": cell_name_setting["PI"],
            "instance": "PI",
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
                "node_type": cell_name_setting["PO"],
                "instance": "PO",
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
            "node_type": cell_name_setting["PO"],
            "instance": "PO",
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
                idxCounter,in2gateDict,out2gateDict = processCellAssignment(cell_name,cell_number,input_list,output_list,pin_name_list,
                                                                            cell_internal_delay_setting,pin_setting,cell_name_setting,
                                                                            in2gateDict,out2gateDict,idxCounter,DAG)
                cell_name = None
            elif sram_name:
                idxCounter,in2gateDict,out2gateDict = processSramAssignment(sram_name,sram_number,sram_io_dict,
                                                                            sram_setting,cell_internal_delay_setting,pin_setting,cell_name_setting,
                                                                            in2gateDict,out2gateDict,idxCounter,DAG)
                sram_name = None
        
        if line.__contains__("sky130_fd_sc_hd"):
            cell_name = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
            cell_number = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)      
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
            sram_number =re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)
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
            
    connectGates(with_clock_port_index,
                input_cell_slew_setting,output_port_slew_setting,output_cell_slew_setting,total_port_slew_setting,
                pin_setting,in2gateDict,out2gateDict,
                PIIDMapping,POIDMapping,DAG)
    
    return DAG

def flattenEdgeAttr(nxDAG):
    for u,v,d in nxDAG.edges(data=True):
        if 'delay' in d:
            delay = d['delay']
            d['rise_delay'] = np.float(delay[0])
            d['fall_delay'] = np.float(delay[1])
            del d['delay']
        if 'edge_label' in d:
            delay_label = d['edge_label']
            d['rise_delay_label'] = np.float(delay_label[0])
            d['fall_delay_label'] = np.float(delay_label[1])
            del d['edge_label']
    
    return nxDAG
            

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
        
    nx.write_graphml(nxDAG, os.path.join(cmdArgs.home_dir,'dataset','graphml','pin2node_Lopera',str(cmdArgs.corners),'sky130hd_'+cmdArgs.corners+'_'+cmdArgs.desname+'_pin2node_Lopera.graphml'))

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
    # Flatten edge attr
    nxDAG = flattenEdgeAttr(nxDAG)
    # Get graph statistics
    dumpGMLGraph(nxDAG,cmdArgs)

if __name__ == '__main__':
    main()