# Coded by Donghyeon Koh
# cshard49@gmail.com

import networkx as nx
import argparse,os,re
import os.path as osp
import pandas as pd
import random
import numpy as np

#############################################################
#Node types: 0-PI, 1-PO, 2-Internal
#Gate type: 0-Unassigned, 1-NOT, 2-AND, 0-BUFF
# 0- Node type, 1- Gate type, 2- Predecessors, 3- Successors
#############################################################

pipoFlag = {
    "PI" : 0,
    "PO" : 1,
    "Internal": 2
}

# def processCellAssignment(cell_name,corners,input_list,output_list,pin_name_list,
#                           cell_setting,constraint_setting,pin_setting,
#                           in2gateDict,out2gateDict,idxCounter,DAG):
#     transition_time = random.uniform(0.1,0.2)
#     srcIdxMapping = {}
#     for input_name in input_list:            
#         nodeAttributedDict = {
#         "node_id": input_name,
#         "pi/po_flag": pipoFlag["Internal"],
#         "node_type": pin_setting[pin_name_list[input_name]],
#         "num_inputs": 0,
#         "num_outputs": 0,
#         "set_load": cell_setting[cell_setting['name']==cell_name][pin_name_list[input_name]].values[0]
#         }
#         DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#         srcIdxMapping[input_name] = idxCounter
#         in2gateDict[input_name].append(idxCounter)        
#         idxCounter+=1
    
#     for output_name in output_list:            
#         nodeAttributedDict = {
#         "node_id": output_name,
#         "pi/po_flag": pipoFlag["Internal"],
#         "node_type": pin_setting[pin_name_list[output_name]],
#         "num_inputs": 0,
#         "num_outputs": 0,
#         "set_load": constraint_setting[constraint_setting['corners']==corners]["set_load"].values[0]
#         }
#         DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#         out2gateDict[output_name].append(idxCounter)
        
#         for input_name in input_list:
#             srcIdx = srcIdxMapping[input_name]
#             edgeAttributedDict = {
#             (idxCounter,srcIdx):{
#             "delay": transition_time + constraint_setting[constraint_setting['corners']==corners]["set_output_delay"].values[0], # output delay
#             "cell_area":cell_setting[cell_setting['name']==cell_name]["area"].values[0],
#             "cell_leakage_power":cell_setting[cell_setting['name']==cell_name]["cell_leakage_power"].values[0],
#             }
#             }
            
#             DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
#             DAG.nodes[idxCounter]["num_inputs"] += 1
#             DAG.nodes[srcIdx]["num_outputs"] += 1
            
#         idxCounter += 1
        
#     return idxCounter,in2gateDict,out2gateDict

# def processSramAssignment(sram_name,corners,sram_io_dict,
#                           sram_setting,constraint_setting,pin_setting,
#                           in2gateDict,out2gateDict,idxCounter,DAG):
#     transition_time = random.uniform(0.1,0.2)
#     input_list = []
#     output_list = []
#     srcIdxMapping = {}
#     for name in sram_io_dict.keys():
#         if sram_setting[sram_setting['name'] == sram_name][name].values[0] == 0:
#             output_list.append(name)
#         else:
#             input_list.append(name)
#             for node_id in sram_io_dict[name]:
#                 srcIdxMapping[node_id] = []

#         # for node_id in sram_io_dict[name]:
#         #     srcIdxMapping[node_id] = []
    
#     for input_name in input_list:
#         for nodeid in sram_io_dict[input_name]:
#             nodeAttributedDict = {
#             "node_id": nodeid,
#             "pi/po_flag": pipoFlag["Internal"],
#             "node_type": pin_setting[input_name],
#             "num_inputs": 0,
#             "num_outputs": 0,
#             "set_load": sram_setting[sram_setting['name'] == sram_name][input_name].values[0]
#             }
#             DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#             # if sram_io_dict[input_name][idx][0]=='\\':
#             #     srcIdxMapping[sram_io_dict[input_name][idx]].append(idxCounter)
#             #     in2gateDict[sram_io_dict[input_name][idx]].append(idxCounter)   
#             # else:
#             srcIdxMapping[nodeid].append(idxCounter)
#             in2gateDict[nodeid].append(idxCounter)        
#             idxCounter+=1
    
#     for output_name in output_list:
#         for node__id in sram_io_dict[output_name]:
#             nodeAttributedDict = {
#             "node_id": node__id,
#             "pi/po_flag": pipoFlag["Internal"],
#             "node_type": pin_setting[output_name],
#             "num_inputs": 0,
#             "num_outputs": 0,
#             "set_load": constraint_setting[constraint_setting['corners']==corners]["set_load"].values[0]
#             }
#             DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#             out2gateDict[node__id].append(idxCounter)
            
#             for input_name in input_list:
#                 for index in sram_io_dict[input_name]:
#                     for indx in srcIdxMapping[index]:
#                         srcIdx = indx
#                         edgeAttributedDict = {
#                         (idxCounter,srcIdx):{
#                         "delay": transition_time + constraint_setting[constraint_setting['corners']==corners]["set_output_delay"].values[0], # output delay
#                         "cell_area":sram_setting[sram_setting['name'] == sram_name]["area"].values[0],
#                         "cell_leakage_power":sram_setting[sram_setting['name'] == sram_name]["cell_leakage_power"].values[0],
#                         }
#                         }
#                         DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
#                         DAG.nodes[idxCounter]["num_inputs"] += 1
#                         DAG.nodes[srcIdx]["num_outputs"] += 1
                
#             idxCounter += 1
        
#     return idxCounter,in2gateDict,out2gateDict



# def connectGates(corners,with_clock_port_index,constraint_setting,
#                  in2gateDict,out2gateDict,
#                  PIIDMapping,POIDMapping,DAG):
    
#     edgeAttributedDict = {
#     "delay": 0, 
#     # input delay: no clock = set_input_delay from dict, clock = 0
#     "cell_area": 0,
#     "cell_leakage_power": 0,
#     }
#     transition_time = random.uniform(0.1,0.2)
#     for wire_name in in2gateDict.keys():
#         if wire_name in PIIDMapping.keys():
#             for in2gate_index in in2gateDict[wire_name]:
#                 if DAG.nodes[in2gate_index]["node_type"] in with_clock_port_index:
#                     edgeAttributedDict = {
#                     (in2gate_index,PIIDMapping[wire_name]):{
#                     "delay": transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
#                     "cell_area": 0,
#                     "cell_leakage_power": 0,
#                     }}
#                 else:
#                     edgeAttributedDict = {
#                     (in2gate_index,PIIDMapping[wire_name]):{
#                     "delay": constraint_setting[constraint_setting['corners']==corners]["set_input_delay"].values[0] + transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
#                     "cell_area": 0,
#                     "cell_leakage_power": 0,
#                     }}
#                 DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
#                 DAG.nodes[in2gate_index]["num_inputs"] += 1
#                 DAG.nodes[PIIDMapping[wire_name]]["num_outputs"] += 1
#         elif wire_name in out2gateDict.keys():
#             for in2gate_index in in2gateDict[wire_name]:
#                 for out2gate_index in out2gateDict[wire_name]:
#                     if DAG.nodes[in2gate_index]["node_type"] in with_clock_port_index:
#                         edgeAttributedDict = {
#                         (in2gate_index,out2gate_index):{
#                         "delay": transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
#                         "cell_area": 0,
#                         "cell_leakage_power": 0,
#                         }}
#                     else:
#                         edgeAttributedDict = {
#                         (in2gate_index,out2gate_index):{
#                         "delay": constraint_setting[constraint_setting['corners']==corners]["set_input_delay"].values[0] + transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
#                         "cell_area": 0,
#                         "cell_leakage_power": 0,
#                         }}
#                     DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
#                     DAG.nodes[in2gate_index]["num_inputs"] += 1
#                     DAG.nodes[out2gate_index]["num_outputs"] += 1

#     for wire_name in out2gateDict.keys():
#         if wire_name in POIDMapping.keys():
#             for out2gate_index in out2gateDict[wire_name]:
#                 edgeAttributedDict = {
#                 (POIDMapping[wire_name],out2gate_index):{
#                 "delay": transition_time, # input delay: no clock = set_input_delay from dict, clock = 0
#                 "cell_area": 0,
#                 "cell_leakage_power": 0,
#                 }}
#                 DAG.add_edges_from((k[0],k[1],d) for k,d in edgeAttributedDict.items())
#                 DAG.nodes[POIDMapping[wire_name]]["num_inputs"] += 1
#                 DAG.nodes[out2gate_index]["num_outputs"] += 1
        


# def parseSynthesizedAndCreateGraph(cmdArgs):
#     # Synthesized file to graph
#     # Read csv file
#     constraint_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/constraint_data/'+cmdArgs.desname+'_constraint_reports.csv')
#     cell_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_cell_reports.csv')
#     cell_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_pin_reports.csv')
#     # sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_'+'sky130_fd_sc_hs_cell_reports.csv')
#     sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_cell_reports.csv')    
#     # sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sram_pin_report.csv')
#     sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_pin_reports.csv')

#     # Set node type for one hot encoding
#     pin_setting = {}
#     pin_setting_list = np.append(cell_pin_setting['pin_name'].values, sram_pin_setting['pin_name'].values)
#     for index, pin_set in enumerate(pin_setting_list):
#         pin_setting[pin_set] = index+2
    
#     # Specify gates with no clock input
#     with_clock_port_list = ["CLK","CLK_N","D","DE","SCD","SCE","SET_B","GATE","RESET_B"]
#     sram_port_list = ['clk', 'we_in', 'ce_in','rd_out','addr_in','wd_in','w_mask_in']
#     with_clock_port_list += sram_port_list
#     with_clock_port_index = []
#     for name in with_clock_port_list:
#         with_clock_port_index.append(pin_setting[name])
    
#     # Read in synthesized verilog file
#     VerilogFile = open(cmdArgs.home_dir+'/dataset/synth_data/'+cmdArgs.synthfile,'r+')
#     VerilogFileLines = VerilogFile.readlines()
#     VerilogFile.close()
    
#     # Define 
#     PIIDMapping = {}
#     POIDMapping = {}
#     in2gateDict = {}
#     out2gateDict = {}
#     cell_name = None
#     input_num = None
    
#     # Define for sram
#     sram_name = None
    
#     DAG = nx.DiGraph()
#     idxCounter = 0
#     for line in VerilogFileLines:
#         line = line.replace("\\","")
#         if len(line) == 0 or line.__contains__("module") or line.__contains__("/*"):
#             # print("Skipped the line")
#             continue
#         elif line.__contains__("input"):
#             if line.__contains__("["):
#                 pi = re.search(r"\s+input\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(3)
#                 pi_max = re.search(r"\s+input\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(1)
#                 pi_min = re.search(r"\s+input\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(2)
#                 for x in range(int(pi_min),int(pi_max)+1):
#                     tmp_node_id = str(pi)+'['+str(x)+']'
#                     nodeAttributedDict = {
#                     "node_id": tmp_node_id,
#                     "pi/po_flag": pipoFlag["PI"],
#                     "node_type": pipoFlag["PI"],
#                     "num_inputs": 0,
#                     "num_outputs": 0,
#                     "set_load": 0
#                     }
#                     DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#                     PIIDMapping[tmp_node_id] = idxCounter
#                     in2gateDict[tmp_node_id]=[]
#                     out2gateDict[tmp_node_id] = []
#                     idxCounter+=1
#             else:
#                 pi = re.search(r"\s+input\s+(\S+)\;",str(line)).group(1)
#                 nodeAttributedDict = {
#                 "node_id": pi,
#                 "pi/po_flag": pipoFlag["PI"],
#                 "node_type": pipoFlag["PI"],
#                 "num_inputs": 0,
#                 "num_outputs": 0,
#                 "set_load": 0
#                 }
#                 DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#                 PIIDMapping[pi] = idxCounter
#                 in2gateDict[pi]=[]
#                 out2gateDict[pi] = []
#                 idxCounter+=1
#         elif line.__contains__("output"):
#             if line.__contains__("["):
#                 po = re.search(r"\s+output\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(3)
#                 po_max = re.search(r"\s+output\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(1)
#                 po_min = re.search(r"\s+output\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(2)
#                 for x in range(int(po_min),int(po_max)+1):
#                     tmp_node_id = str(po)+'['+str(x)+']'
#                     nodeAttributedDict = {
#                     "node_id": tmp_node_id,
#                     "pi/po_flag": pipoFlag["PO"],
#                     "node_type": pipoFlag["PO"],
#                     "num_inputs": 0,
#                     "num_outputs": 0,
#                     "set_load": 0 # PO output_load?
#                     }
#                     DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#                     POIDMapping[tmp_node_id] = idxCounter
#                     in2gateDict[tmp_node_id] = []
#                     out2gateDict[tmp_node_id]=[]
#                     idxCounter+=1
#             else:
#                 po = re.search(r"\s+output\s+(\S+)\;",str(line)).group(1)
#                 nodeAttributedDict = {
#                 "node_id": po,
#                 "pi/po_flag": pipoFlag["PO"],
#                 "node_type": pipoFlag["PO"],
#                 "num_inputs": 0,
#                 "num_outputs": 0,
#                 "set_load": 0 # PO output_load?
#                 }
#                 DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#                 POIDMapping[po] = idxCounter
#                 in2gateDict[po] = []
#                 out2gateDict[po]=[]
#                 idxCounter+=1
                
#         elif line.__contains__("wire"):
#             # print("Reading in the wire")
#             line = line.replace(" ","")
#             wi = re.search("wire(.*?)\;",str(line)).group(1)
#             # nodeAttributedDict = {
                
#             # }
#             # DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
#             # PIPOIDMapping[po] = idxCounter
#             # idxCounter+=1
#             in2gateDict[wi]=[]
#             out2gateDict[wi]=[]
#             continue
#         elif line.__contains__("sky130_fd_sc_hs"):
#             cell_name = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
#             # cell_number = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)      
#             # print(cell_setting[cell_setting['name']==cell_name]['num_inputs'].values)
#             input_num = cell_setting[cell_setting['name']==cell_name]['num_inputs'].values[0]
#             output_num = cell_setting[cell_setting['name']==cell_name]['num_outputs'].values[0]
#             current_input_num = 0
#             current_output_num = 0
#             input_list = []
#             output_list = []
#             pin_name_list = {}
            
#         elif line.__contains__("endmodule") or len(line) == 0 or line.__contains__("module"):
#             continue
#         elif line.__contains__(");"):
#             if cell_name:
#                 idxCounter,in2gateDict,out2gateDict = processCellAssignment(cell_name,cmdArgs.corners,input_list,output_list,pin_name_list,
#                                                                             cell_setting,constraint_setting,pin_setting,
#                                                                             in2gateDict,out2gateDict,idxCounter,DAG)
#                 cell_name = None
#             elif sram_name:
#                 idxCounter,in2gateDict,out2gateDict = processSramAssignment(sram_name,cmdArgs.corners,sram_io_dict,
#                                                                             sram_setting,constraint_setting,pin_setting,
#                                                                             in2gateDict,out2gateDict,idxCounter,DAG)
#                 sram_name = None
#         elif line.__contains__("fakeram"):
#             sram_name =re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
#             sram_io_dict = {}
#             sram_pin_name_list = []
#         else:
#             if cell_name:
#                 line = line.replace(" ","")
#                 if input_num == current_input_num and output_num-1 > current_output_num:
#                     pin_name = re.search("\.(.*?)\((.*?)\),",str(line)).group(1)
#                     po = re.search("\.(.*?)\((.*?)\),",str(line)).group(2)
#                     pin_name_list[po]=pin_name
#                     output_list.append(po)
#                     current_output_num =+ 1
#                 elif input_num == current_input_num and output_num -1 == current_output_num :
#                     pin_name = re.search("\.(.*?)\((.*?)\)",str(line)).group(1)
#                     po = re.search("\.(.*?)\((.*?)\)",str(line)).group(2)
#                     pin_name_list[po]=pin_name
#                     output_list.append(po)
#                 elif input_num > current_input_num:
#                     pin_name = re.search("\.(.*?)\((.*?)\),",str(line)).group(1)
#                     pi = re.search("\.(.*?)\((.*?)\),",str(line)).group(2)
#                     pin_name_list[pi]=pin_name
#                     input_list.append(pi)
#                     current_input_num += 1
#             elif sram_name:
#                 line = line.replace(" ","")
#                 # search_reg = "\.(.*?)\("
#                 pin_name = re.search("\.(.*?)\(", str(line)).group(1)
#                 bitwidth = sram_setting[sram_setting['name'] == sram_name][pin_name+'_bitwidth'].values[0]
#                 sram_io_dict[pin_name] = []
#                 if bitwidth > 1:
#                     search_reg = "\.(.*?)\({"
#                     for idx in range(int(bitwidth)-1):
#                         search_reg += "(.*?),"
#                     search_reg += "(.*?)\}\),"
#                     for idx in range(int(bitwidth)):
#                         p = re.search(search_reg,str(line)).group(idx+2)
#                         sram_io_dict[pin_name].append(p)
#                     sram_pin_name_list.append(pin_name)        
#                 elif bitwidth == 1:
#                     p1 = re.search("\.(.*?)\((.*?)\),",str(line))
#                     p2 = re.search("\.(.*?)\((.*?)\)",str(line))
#                     if p1:
#                         p = p1.group(2)
#                     elif p2:
#                         p = p2.group(2)
#                     sram_io_dict[pin_name].append(p)
#                     sram_pin_name_list.append(pin_name)
#                 else:
#                     print("Critical Error Occured on loading SRAM setting.",line)
#                     exit(1)
#             else:
#                 # print("Skipped the line")
#                 continue

#     print("Connecting Gates with wires")
#     connectGates(cmdArgs.corners,with_clock_port_index,constraint_setting,
#                 in2gateDict,out2gateDict,
#                 PIIDMapping,POIDMapping,DAG)
#     return DAG

def getGraphmlAndCreateSynth(cmdArgs):
    # Read csv file
    constraint_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/constraint_data/'+cmdArgs.desname+'_constraint_reports.csv')
    cell_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_cell_reports.csv')
    cell_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_pin_reports.csv')
    # sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_'+'sky130_fd_sc_hs_cell_reports.csv')
    sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_cell_reports.csv')    
    # sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sram_pin_report.csv')
    sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.desname+'_sky130hd_fakesram_pin_reports.csv')

    # Set node type for one hot encoding
    pin_setting = {
        "PI" : 0,
        "PO" : 1
    }
    pin_setting_list = np.append(cell_pin_setting['pin_name'].values, sram_pin_setting['pin_name'].values)
    for index, pin_set in enumerate(pin_setting_list):
        pin_setting[pin_set] = index+2
        
    cell_name_setting = {
        "PI" : 0,
        "PO" : 1
    }
    cell_name_setting_list = np.append(cell_setting["name"].values, sram_setting["name"].values)
    for index, cell_set in enumerate(cell_name_setting_list):
        cell_name_setting[cell_set] = index+2
    
    
    G = nx.read_graphml(cmdArgs.home_dir+'/dataset/graphml/'+cmdArgs.graphmlfile+'.graphml')
    
    SynthFileIO = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.desname+"_node2pin_reconstruct.v","w+")
    SynthFileNetwork = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.desname+"_node2pin_temp.v","w+")
    delim = "\n"
    
    for _, (j, node_dict) in enumerate(G.nodes(data=True)):
        if node_dict["pi/po_flag"] == 0:
            SynthFileIO.write(" input "+node_dict["node_id"]+";"+delim)
        elif node_dict["pi/po_flag"] == 1:
            SynthFileIO.write(" output "+node_dict["node_id"]+";"+delim)
        else:
            for _, (targetIdx,srcIdx,_) in enumerate(G.edges(j)):
                if srcIdx == j:
                    
                elif targetIdx == j:
                    

        
    SynthFileNetwork.close()
    SynthFileIO.close()
    SynthFileIO = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.desname+"_node2pin_reconstruct.v", "a")
    SynthFileNetwork = open(cmdArgs.home_dir+'/dataset/reconstruct_synth_data/'+cmdArgs.desname+"_node2pin_temp.v", "r")
    networkData = SynthFileNetwork.readlines()
    for line in networkData:
        SynthFileIO.write(line)
    SynthFileIO.close()
    SynthFileNetwork.close()


    for node in benchNodeOrder:
        if(benchDict[node][0] == nodeType["PI"]):
            benchFileIO.write("INPUT("+node+")"+delim)
        elif(benchDict[node][0] == nodeType["PO"]):
            benchFileIO.write("OUTPUT("+node+")"+delim)
            if(benchDict[node][1] == gateType["AND"]):
                benchFileNetwork.write(node+" = AND("+benchDict[node][2][0]+","+benchDict[node][2][1]+")"+delim)
            else:
                benchFileNetwork.write(node + " = NOT(" + benchDict[node][2][0] + ")" + delim)
        else:
            if (benchDict[node][1] == gateType["AND"]):
                benchFileNetwork.write(
                    node + " = AND(" + benchDict[node][2][0] + "," + benchDict[node][2][1] + ")" + delim)
            else:
                benchFileNetwork.write(node + " = NOT(" + benchDict[node][2][0] + ")" + delim)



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
    nxDAG = getGraphmlAndCreateSynth(cmdArgs)
    # Get graph statistics    

if __name__ == '__main__':
    main()