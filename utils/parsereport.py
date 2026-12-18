import re,os,sys,argparse,pickle
import pandas as pd
import numpy as np

idc_list = {
    'Area': 3, 'Cdelay': 4, 'Pleak': 7
}


# def parsereport_constraints(cmdArgs):
#     # Set path
#     path = '/home/dkoh2/Github/Preliminary/dataset/synth_data'
    
#     # Set Variable
#     input_name = []
#     output_name = []
    
#     f = open(path+'/sky130hd_coyote_tc_synth.v')
#     for line in f:
#         if line.__contains__("input"):
#             if line.__contains__("["):
#                 pi = re.search(r"\s+input\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(3)
#                 pi_max = re.search(r"\s+input\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(1)
#                 pi_min = re.search(r"\s+input\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(2)
#                 for x in range(int(pi_min),int(pi_max)+1):
#                     tmp_node_id = str(pi)+'['+str(x)+']'
#                     input_name.append(tmp_node_id)
#             else:
#                 pi = re.search(r"\s+input\s+(\S+)\;",str(line)).group(1)
#                 input_name.append(pi)
#         elif line.__contains__("output"):
#             if line.__contains__("["):
#                 po = re.search(r"\s+output\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(3)
#                 po_max = re.search(r"\s+output\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(1)
#                 po_min = re.search(r"\s+output\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line)).group(2)
#                 for x in range(int(po_min),int(po_max)+1):
#                     tmp_node_id = str(po)+'['+str(x)+']'
#                     output_name.append(tmp_node_id)
#             else:
#                 po = re.search(r"\s+output\s+(\S+)\;",str(line)).group(1)
#                 output_name.append(po)
#         else:
#             continue
#     f.close()
    
#     # Set path
#     path = '/home/dkoh2/Github/OpenROAD-flow-scripts_old/flow/designs/'+cmdArgs.platform+'/'+cmdArgs.desname
    
#     f = open(path+'/constraint.sdc')
#     for line in f:
#         m1 = re.search(r"set_max_fanout\s+([0-9\.]+)\s+\[current_design\]",line)
#         if m1:
#             constraint_max_fanout = m1.group(1)
#         m2 = re.search(r"set_max_transition\s+([0-9\.]+)\s+\[current_design\]",line)
#         if m2:
#             constraint_max_transition = m2.group(1)
#     f.close()
    
    
#     # Set parameters
#     total_port_name = input_name + output_name
#     set_load_list = []
#     max_transition = []
#     delay = []
#     input_min_transition = []
#     input_max_transition = []
    
#     for name in total_port_name:
#         # [set_load, max_transition, delay, input_min_transition, input_max_transition]
#         tmp = np.zeros(5)
#         tmp[4] = constraint_max_transition
#         f = open(path+'/constraint.sdc')
#         for line in f:
#             if line.__contains__(name):
#                 if line.__contains__('set_load'):
#                     tmp[0] = re.search(r"set_load -pin_load\s+([0-9\.]+)\s+\[get_ports\s+(\S+)\]",str(line)).group(1)
#                 elif line.__contains__('set_max_transition'):
#                     tmp[1] = re.search(r"set_max_transition\s+([0-9\.]+)\s+\[get_ports\s+(\S+)\]",str(line)).group(1)
#                 elif line.__contains__('set_input_delay'):
#                     tmp[2] = re.search(r"set_input_delay -clock\s+(\S+)\s+([0-9\.]+)\s+\[get_ports\s+(\S+)\]",str(line)).group(2)
#                 elif line.__contains__('set_output_delay'):
#                     tmp[2] = re.search(r"set_output_delay -clock\s+(\S+)\s+([0-9\.]+)\s+\[get_ports\s+(\S+)\]",str(line)).group(2)
#                 elif line.__contains__('set_input_transition'):
#                     if line.__contains__('min'):
#                         tmp[3] = re.search(r"set_input_transition -min\s+([0-9\.]+)\s+\[get_ports\s+(\S+)\]",str(line)).group(1)
#                     elif line.__contains__('max'):
#                         tmp[4] = re.search(r"set_input_transition -max\s+([0-9\.]+)\s+\[get_ports\s+(\S+)\]",str(line)).group(1)
#                 else:
#                     continue                
#         set_load_list.append(tmp[0])
#         max_transition.append(tmp[1])
#         delay.append(tmp[2])
#         input_min_transition.append(tmp[3])
#         input_max_transition.append(tmp[4])
#         f.close()
    
#     dictionary = {
#         'design_name':cmdArgs.desname,
#         'max_fanout': constraint_max_fanout,
#         'max_transition':constraint_max_transition
#         }
#     design_data = pd.DataFrame(dictionary,index=[cmdArgs.desname]) 
#     design_data.to_csv('/home/dkoh2/Github/Preliminary/dataset/constraint_data/'+str(cmdArgs.desname)+'_clock_report.csv')
#     port_setting = {
#         'port_name':total_port_name,
#         'set_load':np.array(set_load_list),
#         'max_transition':np.array(max_transition),
#         'delay':np.array(delay),
#         'input_min_transition': np.array(input_min_transition),
#         'input_max_transition': np.array(input_max_transition)
#     }
#     set_load_data = pd.DataFrame(port_setting, index= total_port_name)
#     set_load_data.to_csv('/home/dkoh2/Github/Preliminary/dataset/constraint_data/'+str(cmdArgs.desname)+'_port_report.csv')

def parsereport_fakesrams(cmdArgs):
    name_list = ['fakeram45_64x32', 'fakeram45_1024x32']
    sram_data = {
        'number': range(len(['fakeram45_64x32', 'fakeram45_1024x32'])),
        'name': ['fakeram45_64x32', 'fakeram45_1024x32'],
        'area': np.array([1240.624,16406.082]),
        'cell_leakage_power': np.array([81627.200,797666.000])
    }
    
    pin_name_list = ['clk', 'we_in', 'ce_in','rd_out','addr_in','wd_in','w_mask_in']
    for pin_name in pin_name_list:
        sram_data[pin_name] = np.zeros(len(name_list))
        sram_data[pin_name+'_bitwidth'] = np.ones(len(name_list))
    
    pin_load_capacitance = [
        {
            'clk': 25.000,
            'we_in':5.000,
            'ce_in':5.000,
            'addr_in':5.000,
            'wd_in':5.000,
            'w_mask_in':5.000
        },
        {
            'clk': 25.000,
            'we_in':5.000,
            'ce_in':5.000,
            'addr_in':5.000,
            'wd_in':5.000,
            'w_mask_in':5.000
        }
    ]
    
    bit_width_list = [
        {
            'clk': 1,
            'we_in':1,
            'ce_in':1,
            'addr_in':6,
            'wd_in': 32,
            'w_mask_in':32,
            'rd_out':32
        },
        {
            'clk': 1,
            'we_in':1,
            'ce_in':1,
            'addr_in':10,
            'wd_in': 32,
            'w_mask_in':32,
            'rd_out':32
        }
    ]
    
    
    for index in range(len(name_list)):
        for pin_name in pin_name_list:
            pinDict = pin_load_capacitance[index]
            bitDict = bit_width_list[index]
            if pin_name in pinDict.keys():
                sram_data[pin_name][index] = pinDict[pin_name]
            else:
                sram_data[pin_name][index] = 0
            
            sram_data[pin_name+'_bitwidth'][index] = bitDict[pin_name]

    dataframe = pd.DataFrame(sram_data,index=name_list)            
    # dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/'+str(cmdArgs.desname)+'_'+str(cmdArgs.platform)+'_sram_cell_reports.csv')
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/'+str(cmdArgs.desname)+'_'+str(cmdArgs.platform)+'_fakesram_cell_reports.csv')
    
    pin_data = {
        'pin_name': pin_name_list,
        'number': range(2,len(pin_name_list)+2)
    }
    dataframe = pd.DataFrame(pin_data,index=pin_name_list)
    # dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/'+str(cmdArgs.desname)+'_'+str(cmdArgs.platform)+'_sram_pin_reports.csv')
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/'+str(cmdArgs.desname)+'_'+str(cmdArgs.platform)+'_fakesram_pin_reports.csv')
    
def parsereport_constraints(cmdArgs):
    
    capacitance = np.array([0.00188,0.00175])
    load_list = []
    for c in capacitance:
        load = 0.013 + 4*c
        load_list.append(load)
    
    dictionary = {
        'design_name': [cmdArgs.desname, cmdArgs.desname],
        'iteration' : ['id-000001','id-000002'],
        'clock_period': np.array([5,5]),
        'aspect_ratio': np.array([1,1]),
        'max_utilization': np.array([0.3, 0.3]),
        'max_skew': np.array([0.5, 0.5]),
        'max_fanout': np.array([0.5, 0.5]),
        'max_clock_network_capacitance': np.array([0.5, 0.5]),
        'max_latency': np.array([0.01, 0.01]),
        'clock_input_delay': np.array([0.01,0.01]),
        'clock_output_delay': np.array([0.01,0.01])
        }
    design_data = pd.DataFrame(dictionary,index=['id-000001','id-000002']) 
    design_data.to_csv('/home/dkoh2/Github/Preliminary/dataset/constraint_data/'+str(cmdArgs.desname)+'_constraint_reports.csv')

def parsereport_sky130hs_cells(cmdArgs):
    celllist = []
    path = '/home/dkoh2/Github/Preliminary/sky130hs'
    f = open(path+'/allstdcells')
    for line in f:
        line=line.strip()
        tmp = re.search(r"(\S+).magic.lef",str(line)).group(1)
        # cellloc = tmp+'__'+cmdArgs.corners+'_ccsnoise.lib.json'
        celllist.append(tmp)
    f.close()   

    num_input_list = []
    num_output_list = []
    area_list = []
    name_list = []
    leakage_power_list = []
    max_capacitance_list = []
    pin_name_list = []
    pin_load_capacitance = []
    
    path = '/mnt/coe/workspace/ece/ece720-common/tech/google/skywater-pdk/libraries/sky130_fd_sc_hs/v0.0.2/'
    for loc in celllist:
        name = re.search(r"cells/([a-zA-Z0-9_^/]+)/([a-zA-Z0-9_^/]+)",str(loc)).group(2)
        num_inputs = 0
        num_outputs = 0
        area = 0
        leakage_power = 0
        max_capacitance = 0
        load_capacitance = {}
        if os.path.exists(path+loc+'__'+cmdArgs.corners+'_ccsnoise.lib.json'):
            f = open(path+loc+'__'+cmdArgs.corners+'_ccsnoise.lib.json')
            for line in f:
                if line.__contains__("\"input\""):
                    num_inputs += 1
                elif line.__contains__("\"output\""):
                    num_outputs += 1
                elif line.__contains__("area"):
                    area = re.search(r"\s\"area\":\s+([0-9\.]+)\,",str(line)).group(1)
                # elif line.__contains__("cell_footprint"):
                #     name = re.search(r"\s\"cell_footprint\":\s+\"+(\S+)\"\,",str(line)).group(1)
                elif line.__contains__("cell_leakage_power"):
                    leakage_power = re.search(r"\s\"cell_leakage_power\":\s+([0-9\.]+)\,",str(line)).group(1)
                elif line.__contains__("max_capacitance"):
                    max_capacitance = re.search(r"\s\"max_capacitance\":\s+([0-9\.]+)\,",str(line)).group(1)
                elif line.__contains__("\"pin,"):
                    pin_name = re.search(r"\s\"pin,(\S+)\"\:\s+\{",str(line)).group(1)
                    if not (pin_name in pin_name_list):
                        pin_name_list.append(pin_name)
                elif line.__contains__("\"capacitance\""):
                    load_capacitance[pin_name] = re.search(r'\"capacitance\"\:\s+([0-9\.]+)\,',str(line)).group(1)
                else:
                    continue
            f.close()
            name_list.append(name)
            num_input_list.append(num_inputs)
            num_output_list.append(num_outputs)
            area_list.append(area)
            leakage_power_list.append(leakage_power)
            max_capacitance_list.append(max_capacitance)
            pin_load_capacitance.append(load_capacitance)

    cell_data = {
        'number': range(len(name_list)),
        'name': name_list,
        'num_inputs': np.array(num_input_list),
        'num_outputs': np.array(num_output_list),
        'area': np.array(area_list),
        'cell_leakage_power': np.array(leakage_power_list),
        'max_capacitance': np.array(max_capacitance_list)
    }
    
    for pin_name in pin_name_list:
        cell_data[pin_name] = np.zeros(len(name_list))
    
    for index in range(len(name_list)):
        for pin_name in pin_name_list:
            pinDict = pin_load_capacitance[index]
            if pin_name in pinDict.keys():
                cell_data[pin_name][index] = pinDict[pin_name]
            else:
                cell_data[pin_name][index] = 0    
    
    dataframe = pd.DataFrame(cell_data,index=name_list)
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/sky130_fd_sc_hs__'+str(cmdArgs.corners)+'_cell_reports.csv')

    pin_data = {
        'pin_name': pin_name_list,
        'number': range(2,len(pin_name_list)+2)
    }
    dataframe = pd.DataFrame(pin_data,index=pin_name_list)
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/sky130_fd_sc_hs__'+str(cmdArgs.corners)+'_pin_reports.csv')
    
def parsereport_sky130hd_cells(cmdArgs):
    celllist = []
    path = '/home/dkoh2/Github/Preliminary/dataset/platform/sky130hd/cell_list'
    f = open(path+'/allstdcells')
    for line in f:
        line=line.strip()
        tmp = re.search(r"(\S+).magic.lef",str(line)).group(1)
        # cellloc = tmp+'__'+cmdArgs.corners+'_ccsnoise.lib.json'
        celllist.append(tmp)
    f.close()   

    num_input_list = []
    num_output_list = []
    area_list = []
    name_list = []
    leakage_power_list = []
    max_capacitance_list = []
    pin_name_list = []
    pin_load_capacitance = []
    pin_max_transition = []
    
    path = '/mnt/coe/workspace/ece/ece720-common/tech/google/skywater-pdk/libraries/sky130_fd_sc_hd/v0.0.2/'
    for loc in celllist:
        name = re.search(r"cells/([a-zA-Z0-9_^/]+)/([a-zA-Z0-9_^/]+)",str(loc)).group(2)
        num_inputs = 0
        num_outputs = 0
        area = 0
        leakage_power = 0
        max_capacitance = 0
        load_capacitance = {}
        max_transition = {}
        # if os.path.exists(path+loc+'__'+cmdArgs.corners+'_ccsnoise.lib.json'):
        #     print(path+loc+'__'+cmdArgs.corners+'_ccsnoise.lib.json')
        #     f = open(path+loc+'__'+cmdArgs.corners+'_ccsnoise.lib.json')
        if os.path.exists(path+loc+'__'+cmdArgs.corners+'.lib.json'):
            print(path+loc+'__'+cmdArgs.corners+'.lib.json')
            f = open(path+loc+'__'+cmdArgs.corners+'.lib.json')
            for line in f:
                if line.__contains__("\"input\""):
                    num_inputs += 1
                elif line.__contains__("\"output\""):
                    num_outputs += 1
                elif line.__contains__("area"):
                    area = re.search(r"\s\"area\":\s+([0-9\.]+)\,",str(line)).group(1)
                # elif line.__contains__("cell_footprint"):
                #     name = re.search(r"\s\"cell_footprint\":\s+\"+(\S+)\"\,",str(line)).group(1)
                elif line.__contains__("cell_leakage_power"):
                    leakage_power = re.search(r"\s\"cell_leakage_power\":\s+([e0-9\.\-]+)\,",str(line)).group(1)
                elif line.__contains__("max_capacitance"):
                    max_capacitance = re.search(r"\s\"max_capacitance\":\s+([0-9\.]+)\,",str(line)).group(1)
                elif line.__contains__("\"pin,"):
                    pin_name = re.search(r"\s\"pin,(\S+)\"\:\s+\{",str(line)).group(1)
                    if not (pin_name in pin_name_list):
                        pin_name_list.append(pin_name)
                elif line.__contains__("\"capacitance\""):
                    load_capacitance[pin_name] = re.search(r'\"capacitance\"\:\s+([0-9\.]+)\,',str(line)).group(1)
                elif line.__contains__("\"max_transition\""):
                    max_transition[pin_name] = re.search(r'\"max_transition\"\:\s+([0-9\.]+)\,',str(line)).group(1)
                else:
                    continue
            f.close()
            name_list.append(name)
            num_input_list.append(num_inputs)
            num_output_list.append(num_outputs)
            area_list.append(area)
            leakage_power_list.append(leakage_power)
            max_capacitance_list.append(max_capacitance)
            pin_load_capacitance.append(load_capacitance)
            pin_max_transition.append(max_transition)

    cell_data = {
        'number': range(len(name_list)),
        'name': name_list,
        'num_inputs': np.array(num_input_list),
        'num_outputs': np.array(num_output_list),
        'area': np.array(area_list),
        'cell_leakage_power': np.array(leakage_power_list),
        'max_capacitance': np.array(max_capacitance_list)
    }
    
    for pin_name in pin_name_list:
        cell_data[pin_name] = np.zeros(len(name_list))
    
    for index in range(len(name_list)):
        for pin_name in pin_name_list:
            pinDict = pin_load_capacitance[index]
            if pin_name in pinDict.keys():
                cell_data[pin_name][index] = pinDict[pin_name]
            else:
                cell_data[pin_name][index] = 0    
    
    dataframe = pd.DataFrame(cell_data,index=name_list)
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_reports/sky130hd/sky130_fd_sc_hd__'+str(cmdArgs.corners)+'_cell_reports.csv')

    pin_data = {
        'pin_name': pin_name_list,
        'number': range(2,len(pin_name_list)+2)
    }
    dataframe = pd.DataFrame(pin_data,index=pin_name_list)
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_reports/sky130hd/sky130_fd_sc_hd__'+str(cmdArgs.corners)+'_pin_reports.csv')
    
    trans_data = {
        'number': range(len(name_list)),
        'name': name_list,
        'num_inputs': np.array(num_input_list),
        'num_outputs': np.array(num_output_list),
        'area': np.array(area_list),
        'cell_leakage_power': np.array(leakage_power_list),
        'max_capacitance': np.array(max_capacitance_list)
    }
    
    for pin_name in pin_name_list:
        trans_data[pin_name] = np.zeros(len(name_list))
    
    for index in range(len(name_list)):
        for pin_name in pin_name_list:
            pinDict = pin_max_transition[index]
            if pin_name in pinDict.keys():
                trans_data[pin_name][index] = pinDict[pin_name]
            else:
                trans_data[pin_name][index] = 0
    
    dataframe = pd.DataFrame(trans_data,index=name_list)
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/sky130_fd_sc_hd__'+str(cmdArgs.corners)+'_timing_reports.csv')
    
def parsereport_srams(cmdArgs):
    # Sram        
    sramlist = []
    path = '/home/dkoh2/Github/Preliminary/dataset/platform/'+cmdArgs.platform+'/cell_list/'
    f = open(path+'allsram')
    for line in f:
        line=line.strip()
        sramlist.append(line)
    f.close()
    
    
    area_list = []
    name_list = []
    leakage_power_list = []
    pin_name_list = []
    pin_load_capacitance = []
    bit_width_list = []
    
    path = '/home/dkoh2/Github/Preliminary/dataset/platform/'+cmdArgs.platform+'/sram_lib/'
    for loc in sramlist:
        name = None
        area = 0
        leakage_power = 0
        bit_width = {}
        load_capacitance = {}
        
        if os.path.exists(path+loc):
            name = re.search(r"([a-zA-Z0-9_^/]+)\.lib",str(loc)).group(1)
            f = open(path+loc)
            for line in f:
                m1 = re.search(r"\s+cell_leakage_power\s+\:\s+([0-9\.]+)\;",str(line))
                m2 = re.search(r"\s+capacitance\s+\:\s+([0-9\.]+)\;",str(line))
                m3 = re.search(r"\s+pin\((\S+)\[([0-9\.]+)\:0\]\)\{",str(line))
                m4 = re.search(r"\s+pin\(([a-zA-Z0-9^\[\]]+)\)\{",str(line))
                if line.__contains__("bus("):
                    pin_name = re.search(r'\s+bus\((\S+)\)\{',line).group(1)
                    if not (pin_name in pin_name_list):
                        pin_name_list.append(pin_name)
                elif m1:
                    leakage_power = m1.group(1)
                elif m2:
                    load_capacitance[pin_name] = m2.group(1)
                elif m3:
                    bit_width[pin_name] = int(m3.group(2)) + 1
                elif m4:
                    pin_name = m4.group(1)
                    bit_width[pin_name] = 1
                    if not (pin_name in pin_name_list):
                        pin_name_list.append(pin_name)
                elif line.__contains__("area"):
                    area = re.search(r"\s+area\s+\:\s+([0-9\.]+)\;",str(line)).group(1)
                else:
                    continue
            f.close()
            name_list.append(name)
            leakage_power_list.append(leakage_power)
            area_list.append(area)
            pin_load_capacitance.append(load_capacitance)
            bit_width_list.append(bit_width)
            
    sram_data = {
        'number': range(len(name_list)),
        'name': name_list,
        'area': np.array(area_list),
        'cell_leakage_power': np.array(leakage_power_list)
    }
    
    for pin_name in pin_name_list:
        sram_data[pin_name] = np.zeros(len(name_list))
        sram_data[pin_name+'_bitwidth'] = np.ones(len(name_list))
    
    for index in range(len(name_list)):
        for pin_name in pin_name_list:
            pinDict = pin_load_capacitance[index]
            bitDict = bit_width_list[index]
            if pin_name in pinDict.keys():
                sram_data[pin_name][index] = pinDict[pin_name]
            else:
                sram_data[pin_name][index] = 0
            
            sram_data[pin_name+'_bitwidth'][index] = bitDict[pin_name]

    dataframe = pd.DataFrame(sram_data,index=name_list)            
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/'+str(cmdArgs.platform)+'_sram_cell_reports.csv')
    
    pin_data = {
        'pin_name': pin_name_list,
        'number': range(2,len(pin_name_list)+2)
    }
    dataframe = pd.DataFrame(pin_data,index=pin_name_list)
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/'+str(cmdArgs.platform)+'_sram_pin_reports.csv')
    
def parsereport_openroad():
    num_inputs = {}
    num_outputs = {}
    area = {}
    name_list = []
    leakage_power = {}
    max_capacitance = {}
    load_capacitance = {}
    pin_name_list = []
    
    path = '/home/dkoh2/Github/OpenROAD-flow-scripts/flow/platforms/sky130hs/lib/'
    # name = re.search(r"cells/([a-zA-Z0-9_^/]+)/([a-zA-Z0-9_^/]+)",str(loc)).group(2)
    # if os.path.exists(path+'sky130_fd_sc_hs__tt_100C_1v80.lib'):
    #     f = open(path+'sky130_fd_sc_hs__tt_100C_1v80.lib')
    if os.path.exists(path+'sky130_fd_sc_hs__tt_025C_1v80.lib'):
        f = open(path+'sky130_fd_sc_hs__tt_025C_1v80.lib')
        for line in f:
            m1 = re.search(r"^\s*cell\s+\(\"+(\S+)\"\)\s+\{",str(line))
            m2 = re.search(r"^\s*pin\s+\(\"+(\S+)\"\)\s+\{",str(line))
            m3 = re.search(r"^\s*capacitance\s+:\s+([0-9\.]+)\;",str(line))
            m4 = re.search(r"\s+cell_leakage_power\s+:\s+([0-9\.]+)\;",str(line))
            if m1:
                name = m1.group(1)
                name_list.append(name)
                num_inputs[name] = 0
                num_outputs[name] = 0
                area[name] = 0
                leakage_power[name] = 0
                max_capacitance[name] = 0
                load_capacitance[name] = {}
            elif line.__contains__("\"input\""):
                num_inputs[name] += 1
            elif line.__contains__("\"output\""):
                num_outputs[name] += 1
            elif line.__contains__("area"):
                area[name] = re.search(r"\s+area\s+:\s+([0-9\.]+)\;",str(line)).group(1)
            # elif line.__contains__("cell_footprint"):
            #     name = re.search(r"\s\"cell_footprint\":\s+\"+(\S+)\"\,",str(line)).group(1)
            elif m4:
                leakage_power[name] = m4.group(1)
            elif line.__contains__("max_capacitance"):
                max_capacitance[name] = re.search(r"\s+max_capacitance \: +([0-9\.]+)\;",str(line)).group(1)
            elif m2:
                pin_name = m2.group(1)
                load_capacitance[name][pin_name] = 0
                if not (pin_name in pin_name_list):
                    pin_name_list.append(pin_name)
            elif m3:
                # load_capacitance[pin_name] = re.search(r'\"capacitance\"\:\s+([0-9\.]+)\,',str(line)).group(1)
                load_capacitance[name][pin_name] = m3.group(1)
            else:
                continue
        f.close()
    
    num_input_list = []
    num_output_list = []
    area_list = []
    leakage_power_list = []
    max_capacitance_list = []
    pin_load_capacitance = []
    
    for name in name_list:
        num_input_list.append(num_inputs[name])
        num_output_list.append(num_outputs[name])
        area_list.append(area[name])
        leakage_power_list.append(leakage_power[name])
        max_capacitance_list.append(max_capacitance[name])
        pin_load_capacitance.append(load_capacitance[name])

    cell_data = {
        'number': range(len(name_list)),
        'name': name_list,
        'num_inputs': np.array(num_input_list),
        'num_outputs': np.array(num_output_list),
        'area': np.array(area_list),
        'cell_leakage_power': np.array(leakage_power_list),
        'max_capacitance': np.array(max_capacitance_list)
    }
    
    for pin_name in pin_name_list:
        cell_data[pin_name] = np.zeros(len(name_list))
    
    for index in range(len(name_list)):
        for pin_name in pin_name_list:
            pinDict = pin_load_capacitance[index]
            if pin_name in pinDict.keys():
                cell_data[pin_name][index] = pinDict[pin_name]
            else:
                cell_data[pin_name][index] = 0    
    
    dataframe = pd.DataFrame(cell_data,index=name_list)
    # dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/sky130_fd_sc_hs__tt_100C_1v80_cell_reports.csv')
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/sky130_fd_sc_hs__tt_025C_1v80_cell_reports.csv')

    pin_data = {
        'pin_name': pin_name_list,
        'number': range(2,len(pin_name_list)+2)
    }
    dataframe = pd.DataFrame(pin_data,index=pin_name_list)
    # dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/sky130_fd_sc_hs__tt_100C_1v80_pin_reports.csv')
    dataframe.to_csv('/home/dkoh2/Github/Preliminary/dataset/cell_data/sky130_fd_sc_hs__tt_025C_1v80_pin_reports.csv')

def parsereport_targetsDict():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    design_name = design['circuit'].tolist()
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
                  'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
                  'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
                  'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
                  'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']
    # stages = ['floorplan','place','cts','route']
    # target = ['total_area','worst_arrival_time','leakage_power']
    targetDict = {}
    meandDict = {}
    stdDict = {}
    
    for des in design_name:
        statsDict = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/designs/',des+'_Statistics.csv'))
        floor_area, floor_delay, floor_pleak = [],[],[]
        place_area, place_delay, place_pleak = [],[],[]
        cts_area, cts_delay, cts_pleak = [],[],[]
        route_area, route_delay, route_pleak = [],[],[]
        for net_id in netlist_id:
            floor_area.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='floorplan'),'total_area'].values[0])
            floor_delay.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='floorplan'),'worst_arrival_time'].values[0])
            floor_pleak.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='floorplan'),'leakage_power'].values[0])
            place_area.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='place'),'total_area'].values[0])
            place_delay.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='place'),'worst_arrival_time'].values[0])
            place_pleak.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='place'),'leakage_power'].values[0])
            cts_area.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='cts'),'total_area'].values[0])
            cts_delay.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='cts'),'worst_arrival_time'].values[0])
            cts_pleak.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='cts'),'leakage_power'].values[0])
            route_area.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='route'),'total_area'].values[0])
            route_delay.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='route'),'worst_arrival_time'].values[0])
            route_pleak.append(statsDict.loc[(statsDict['netlist_id']==net_id)&(statsDict['phase']=='route'),'leakage_power'].values[0])
        
        targetDict[des] = [floor_area, floor_delay, floor_pleak, place_area, place_delay, place_pleak, cts_area, cts_delay, cts_pleak, route_area, route_delay, route_pleak]
        meandDict[des] = [np.mean(np.array(floor_area,dtype=np.float64)),
                          np.mean(np.array(floor_delay,dtype=np.float64)),
                          np.mean(np.array(floor_pleak,dtype=np.float64)),
                          np.mean(np.array(place_area,dtype=np.float64)),
                          np.mean(np.array(place_delay,dtype=np.float64)),
                          np.mean(np.array(place_pleak,dtype=np.float64)),
                          np.mean(np.array(cts_area,dtype=np.float64)),
                          np.mean(np.array(cts_delay,dtype=np.float64)),
                          np.mean(np.array(cts_pleak,dtype=np.float64)),
                          np.mean(np.array(route_area,dtype=np.float64)),
                          np.mean(np.array(route_delay,dtype=np.float64)),
                          np.mean(np.array(route_pleak,dtype=np.float64))
                          ]
        stdDict[des] = [np.std(np.array(floor_area,dtype=np.float64)),
                          np.std(np.array(floor_delay,dtype=np.float64)),
                          np.std(np.array(floor_pleak,dtype=np.float64)),
                          np.std(np.array(place_area,dtype=np.float64)),
                          np.std(np.array(place_delay,dtype=np.float64)),
                          np.std(np.array(place_pleak,dtype=np.float64)),
                          np.std(np.array(cts_area,dtype=np.float64)),
                          np.std(np.array(cts_delay,dtype=np.float64)),
                          np.std(np.array(cts_pleak,dtype=np.float64)),
                          np.std(np.array(route_area,dtype=np.float64)),
                          np.std(np.array(route_delay,dtype=np.float64)),
                          np.std(np.array(route_pleak,dtype=np.float64))
                          ]
    
    with open('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/mongoDB_Statistics.pickle','wb') as f:
        pickle.dump(targetDict,f)
    f.close()
    
    with open('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/mongoDB_meanDict.pickle','wb') as f:
        pickle.dump(meandDict,f)
    f.close()
        
    with open('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/mongoDB_stdDict.pickle','wb') as f:
        pickle.dump(stdDict,f)
    f.close()

def parsereport_graphfeatureDict():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    design_name = design['circuit'].tolist()
    netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
                  'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
                  'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
                  'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
                  'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']
    # stages = ['floorplan','place','cts','route']
    # target = ['total_area','worst_arrival_time','leakage_power']
    # graphfeatureDict = {}
    meandDict = {}
    stdDict = {}
    
    for des in design_name:
        statsDict = pd.read_csv(os.path.join('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/constraints.csv'))
        CLOCK_PERIOD, CORE_ASPECT_RATIO, CORE_UTILIZATION = [],[],[]
        MAX_SKEW, MAX_FANOUT, CTS_MAX_CAP = [],[],[]
        for net_id in netlist_id:
            CLOCK_PERIOD.append(statsDict.loc[(statsDict['id']==net_id)&(statsDict['circuit']==des),'CLOCK_PERIOD'].values[0])
            CORE_ASPECT_RATIO.append(statsDict.loc[(statsDict['id']==net_id)&(statsDict['circuit']==des),'CORE_ASPECT_RATIO'].values[0])
            CORE_UTILIZATION.append(statsDict.loc[(statsDict['id']==net_id)&(statsDict['circuit']==des),'CORE_UTILIZATION'].values[0])
            MAX_SKEW.append(statsDict.loc[(statsDict['id']==net_id)&(statsDict['circuit']==des),'MAX_SKEW'].values[0])
            MAX_FANOUT.append(statsDict.loc[(statsDict['id']==net_id)&(statsDict['circuit']==des),'MAX_FANOUT'].values[0])
            CTS_MAX_CAP.append(statsDict.loc[(statsDict['id']==net_id)&(statsDict['circuit']==des),'CTS_MAX_CAP'].values[0])
        
        # targetDict[des] = [floor_area, floor_delay, floor_pleak, place_area, place_delay, place_pleak, cts_area, cts_delay, cts_pleak, route_area, route_delay, route_pleak]
        meandDict[des] = [np.mean(np.array(CLOCK_PERIOD,dtype=np.float64)),
                          np.mean(np.array(CORE_ASPECT_RATIO,dtype=np.float64)),
                          np.mean(np.array(CORE_UTILIZATION,dtype=np.float64)),
                          np.mean(np.array(MAX_SKEW,dtype=np.float64)),
                          np.mean(np.array(MAX_FANOUT,dtype=np.float64)),
                          np.mean(np.array(CTS_MAX_CAP,dtype=np.float64))
                          ]
        stdDict[des] = [np.std(np.array(CLOCK_PERIOD,dtype=np.float64)),
                          np.std(np.array(CORE_ASPECT_RATIO,dtype=np.float64)),
                          np.std(np.array(CORE_UTILIZATION,dtype=np.float64)),
                          np.std(np.array(MAX_SKEW,dtype=np.float64)),
                          np.std(np.array(MAX_FANOUT,dtype=np.float64)),
                          np.std(np.array(CTS_MAX_CAP,dtype=np.float64))
                          ]
    
    # with open('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/mongoDB_Statistics.pickle','wb') as f:
    #     pickle.dump(targetDict,f)
    # f.close()
    
    with open('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/mongoDB_graphfeature_meanDict.pickle','wb') as f:
        pickle.dump(meandDict,f)
    f.close()
        
    with open('/home/dkoh2/Github/Preliminary/dataset/mongoDB_statistics/mongoDB_graphfeature_stdDict.pickle','wb') as f:
        pickle.dump(stdDict,f)
    f.close()

def parsereport_sky130hd_slew():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    Designs = design['circuit'].tolist()
    path = '/home/dkoh2/Github/Preliminary/'
    for des in Designs:
        print(des)
        timingFile = open(os.path.join(path+'dataset','slew_reports',des+'_reports.log'),'r+')
        timingFileLines = timingFile.readlines()
        timingFile.close()
        ports = None
        
        input_port_list = {}
        output_port_list = {}
        cell_instance_list = []
        cell_pin_list = {}
        
        for line in timingFileLines:
            line = line.replace(" ","")
            line = line.replace("\\","")
            # print(line)
            pattern1 = re.search(r'(?P<instance>.+?)/(?P<pin>\S+)\^(?P<rise_start>\d+\.\d+):(?P<rise_end>\d+\.\d+)v(?P<fall_start>\d+\.\d+):(?P<fall_end>\d+\.\d+)',line)
            pattern2 = re.search(r'(?P<pin>\S+)\^(?P<rise_start>\d+\.\d+):(?P<rise_end>\d+\.\d+)v(?P<fall_start>\d+\.\d+):(?P<fall_end>\d+\.\d+)',line)
            # m1 = re.search(r'([0-9\_]+)+\/+(\S+)+\^+([0-9\.]+)+\:+([0-9\.]+)+\v+([0-9\.]+)+\:+([0-9\.]+)',line)
            # m2 = re.search(r'(\S+)+\^+([0-9\.]+)+\:+([0-9\.]+)+\v+([0-9\.]+)+\:+([0-9\.]+)',line)
            # input_ports = re.search("inputports",line)
            # cell_pins = re.search("cellpins",line)
            # output_ports = re.search("outputports",line)
            
            pin_name = None
            rise_start = None
            rise_end = None
            fall_start = None
            fall_end = None
            cell_instance = None
            cell_pin = None
            
            if line.__contains__("inputports"):
                ports = "inputports"
            elif line.__contains__("outputports"):
                ports = "outputports"
            elif line.__contains__("cellpins"):
                ports = "cellpins"
            elif line.__contains__("openroad"):
                continue
            else:
                if ports == "inputports":
                    # if pattern2:
                        pin_name = pattern2.group('pin')
                        rise_start = float(pattern2.group('rise_start'))
                        rise_end = float(pattern2.group('rise_end'))
                        fall_start = float(pattern2.group('fall_start'))
                        fall_end = float(pattern2.group('fall_end'))
                        input_port_list[pin_name] = [rise_start, rise_end, fall_start, fall_end]
                elif ports == "outputports":
                    # if pattern2:
                        pin_name = pattern2.group('pin')
                        rise_start = float(pattern2.group('rise_start'))
                        rise_end = float(pattern2.group('rise_end'))
                        fall_start = float(pattern2.group('fall_start'))
                        fall_end = float(pattern2.group('fall_end'))
                        output_port_list[pin_name] = [rise_start, rise_end, fall_start, fall_end]
                elif ports == "cellpins":
                    # if pattern1:
                        cell_instance = pattern1.group('instance')
                        cell_pin = pattern1.group('pin')
                        rise_start = float(pattern1.group('rise_start'))
                        rise_end = float(pattern1.group('rise_end'))
                        fall_start = float(pattern1.group('fall_start'))
                        fall_end = float(pattern1.group('fall_end'))
                        if cell_instance not in cell_instance_list:
                            cell_instance_list.append(cell_instance)
                            cell_pin_list[cell_instance] = {}
                        cell_pin_list[cell_instance][cell_pin] = [rise_start, rise_end, fall_start, fall_end]
            # else:
            #     if input_ports:
            #         ports = "inputports"
            #     elif cell_pins:
            #         ports = "outputports"
            #     elif output_ports:
            #         ports = "cellpins"
            #     else:
            #         continue
                
        with open(os.path.join(path+'dataset','slew_reports','cell_pin_dict',des+'_cell_pin_dict.pickle'),'wb') as f:
            pickle.dump(cell_pin_list,f)
        f.close()
        with open(os.path.join(path+'dataset','slew_reports','port_dict',des+'_input_port_dict.pickle'),'wb') as f:
            pickle.dump(input_port_list,f)
        f.close()
        with open(os.path.join(path+'dataset','slew_reports','port_dict',des+'_output_port_dict.pickle'),'wb') as f:
            pickle.dump(output_port_list,f)
        f.close()
        
        f = open(os.path.join(path+'dataset','slew_reports','cell_pin_dict',des+'_cell_pin_dict.txt'),'w')
        for s in cell_pin_list.keys():
            f.write(str(s)+"\n")
        f.close()
        f = open(os.path.join(path+'dataset','slew_reports','port_dict',des+'_input_port_dict.txt'),'w')
        for s in input_port_list.keys():
            f.write(str(s)+"\n")
        f.close()
        f = open(os.path.join(path+'dataset','slew_reports','port_dict',des+'_output_port_dict.txt'),'w')
        for s in output_port_list.keys():
            f.write(str(s)+"\n")
        f.close()
        
def parsereport_sky130hd_input_slew():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    Designs = design['circuit'].tolist()
    path = '/home/dkoh2/Github/Preliminary/'
    for des in Designs:
        # print(des)
        timingFile = open(os.path.join(path+'dataset','slew_reports','input_slew','log',des+'_input_slew.txt'),'r+')
        timingFileLines = timingFile.readlines()
        timingFile.close()
        
        port_list = {}
        cell_instance_list = []
        cell_pin_list = {}
        
        for line in timingFileLines:
            line = line.replace(" ","")
            line = line.replace("\\","")
            # print(line)
            pattern1 = re.search(r'(?P<instance>.+?)/(?P<pin>\S+)\^(?P<rise_start>\d+\.\d+):(?P<rise_end>\d+\.\d+)v(?P<fall_start>\d+\.\d+):(?P<fall_end>\d+\.\d+)',line)
            pattern2 = re.search(r'(?P<pin>\S+)\^(?P<rise_start>\d+\.\d+):(?P<rise_end>\d+\.\d+)v(?P<fall_start>\d+\.\d+):(?P<fall_end>\d+\.\d+)',line)
            # m1 = re.search(r'([0-9\_]+)+\/+(\S+)+\^+([0-9\.]+)+\:+([0-9\.]+)+\v+([0-9\.]+)+\:+([0-9\.]+)',line)
            # m2 = re.search(r'(\S+)+\^+([0-9\.]+)+\:+([0-9\.]+)+\v+([0-9\.]+)+\:+([0-9\.]+)',line)
            # input_ports = re.search("inputports",line)
            # cell_pins = re.search("cellpins",line)
            # output_ports = re.search("outputports",line)
            
            pin_name = None
            rise_start = None
            rise_end = None
            fall_start = None
            fall_end = None
            cell_instance = None
            cell_pin = None
            
            if pattern1:
                # if pattern1:
                cell_instance = pattern1.group('instance')
                cell_pin = pattern1.group('pin')
                rise_start = float(pattern1.group('rise_start'))
                rise_end = float(pattern1.group('rise_end'))
                fall_start = float(pattern1.group('fall_start'))
                fall_end = float(pattern1.group('fall_end'))
                if cell_instance not in cell_instance_list:
                    cell_instance_list.append(cell_instance)
                    cell_pin_list[cell_instance] = {}
                cell_pin_list[cell_instance][cell_pin] = [rise_start, rise_end, fall_start, fall_end]
            elif pattern2:
                # if pattern2:
                pin_name = pattern2.group('pin')
                rise_start = float(pattern2.group('rise_start'))
                rise_end = float(pattern2.group('rise_end'))
                fall_start = float(pattern2.group('fall_start'))
                fall_end = float(pattern2.group('fall_end'))
                port_list[pin_name] = [rise_start, rise_end, fall_start, fall_end]
            else:
                continue
                
        with open(os.path.join(path+'dataset','slew_reports','input_slew','cell_pin_dict',des+'_cell_pin_dict.pickle'),'wb') as f:
            pickle.dump(cell_pin_list,f)
        f.close()
        with open(os.path.join(path+'dataset','slew_reports','input_slew','port_dict',des+'_port_dict.pickle'),'wb') as f:
            pickle.dump(port_list,f)
        f.close()
        
        f = open(os.path.join(path+'dataset','slew_reports','input_slew','cell_pin_dict',des+'_cell_pin_dict.txt'),'w')
        for s in cell_pin_list.keys():
            f.write(str(s)+"\n")
        f.close()
        f = open(os.path.join(path+'dataset','slew_reports','input_slew','port_dict',des+'_port_dict.txt'),'w')
        for s in port_list.keys():
            f.write(str(s)+"\n")
        f.close()

def parsereport_sky130hd_output_slew():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    Designs = design['circuit'].tolist()
    path = '/home/dkoh2/Github/Preliminary/'
    for des in Designs:
        # print(des)
        timingFile = open(os.path.join(path+'dataset','slew_reports','output_slew','log',des+'_output_slew.txt'),'r+')
        timingFileLines = timingFile.readlines()
        timingFile.close()
        
        port_list = {}
        cell_instance_list = []
        cell_pin_list = {}
        
        for line in timingFileLines:
            line = line.replace(" ","")
            line = line.replace("\\","")
            # print(line)
            pattern1 = re.search(r'(?P<instance>.+?)/(?P<pin>\S+)\^(?P<rise_start>\d+\.\d+):(?P<rise_end>\d+\.\d+)v(?P<fall_start>\d+\.\d+):(?P<fall_end>\d+\.\d+)',line)
            pattern2 = re.search(r'(?P<pin>\S+)\^(?P<rise_start>\d+\.\d+):(?P<rise_end>\d+\.\d+)v(?P<fall_start>\d+\.\d+):(?P<fall_end>\d+\.\d+)',line)
            # m1 = re.search(r'([0-9\_]+)+\/+(\S+)+\^+([0-9\.]+)+\:+([0-9\.]+)+\v+([0-9\.]+)+\:+([0-9\.]+)',line)
            # m2 = re.search(r'(\S+)+\^+([0-9\.]+)+\:+([0-9\.]+)+\v+([0-9\.]+)+\:+([0-9\.]+)',line)
            # input_ports = re.search("inputports",line)
            # cell_pins = re.search("cellpins",line)
            # output_ports = re.search("outputports",line)
            
            pin_name = None
            rise_start = None
            rise_end = None
            fall_start = None
            fall_end = None
            cell_instance = None
            cell_pin = None
            
            if pattern1:
                # if pattern1:
                cell_instance = pattern1.group('instance')
                cell_pin = pattern1.group('pin')
                rise_start = float(pattern1.group('rise_start'))
                rise_end = float(pattern1.group('rise_end'))
                fall_start = float(pattern1.group('fall_start'))
                fall_end = float(pattern1.group('fall_end'))
                if cell_instance not in cell_instance_list:
                    cell_instance_list.append(cell_instance)
                    cell_pin_list[cell_instance] = {}
                cell_pin_list[cell_instance][cell_pin] = [rise_start, rise_end, fall_start, fall_end]
            elif pattern2:
                # if pattern2:
                pin_name = pattern2.group('pin')
                rise_start = float(pattern2.group('rise_start'))
                rise_end = float(pattern2.group('rise_end'))
                fall_start = float(pattern2.group('fall_start'))
                fall_end = float(pattern2.group('fall_end'))
                port_list[pin_name] = [rise_start, rise_end, fall_start, fall_end]
            else:
                continue
                
        with open(os.path.join(path+'dataset','slew_reports','output_slew','cell_pin_dict',des+'_cell_pin_dict.pickle'),'wb') as f:
            pickle.dump(cell_pin_list,f)
        f.close()
        with open(os.path.join(path+'dataset','slew_reports','output_slew','port_dict',des+'_port_dict.pickle'),'wb') as f:
            pickle.dump(port_list,f)
        f.close()
        
        f = open(os.path.join(path+'dataset','slew_reports','output_slew','cell_pin_dict',des+'_cell_pin_dict.txt'),'w')
        for s in cell_pin_list.keys():
            f.write(str(s)+"\n")
        f.close()
        f = open(os.path.join(path+'dataset','slew_reports','output_slew','port_dict',des+'_port_dict.txt'),'w')
        for s in port_list.keys():
            f.write(str(s)+"\n")
        f.close()

def check_timing_reports():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    Designs = design['circuit'].tolist()
    path = '/home/dkoh2/Github/Preliminary/'
    for des in Designs:
        with open(os.path.join(path+'dataset','slew_reports','cell_pin_dict',des+'_cell_pin_dict.pickle'),'rb') as f:
            cell_pin_list = pickle.load(f)
        with open(os.path.join(path+'dataset','slew_reports','port_dict',des+'_input_port_dict.pickle'),'rb') as f:
            input_port_list = pickle.load(f)
        with open(os.path.join(path+'dataset','slew_reports','port_dict',des+'_output_port_dict.pickle'),'rb') as f:
            output_port_list = pickle.load(f)
            
        no_input_port_list, no_output_port_list = [], []
        no_cell_pin_list = {}
        
        VerilogFile = open(os.path.join(path+'dataset','synth_data','Pratik_data','sky130hd_'+des+'_synth.v'),'r+')
        VerilogFileLines = VerilogFile.readlines()
        VerilogFile.close()
        
        cell_setting = pd.read_csv(os.path.join(path+'dataset','cell_reports','sky130hd','sky130_fd_sc_hd__tt_025C_1v80_cell_reports.csv'))
        sram_setting = pd.read_csv(os.path.join(path+'dataset','cell_reports','sky130hd','sky130hd_sram_cell_reports.csv'))
        # pin_setting = pd.read_csv(os.path.join(path+'dataset','cell_index','sky130hd','sky130hd_pin_index.csv'))
        # cell_name_setting = pd.read_csv(os.path.join(path+'dataset','cell_index','sky130hd','sky130hd_cell_index.csv'))
        # pin_setting=pin_setting.iloc[0].to_dict()
        # cell_name_setting=cell_name_setting.iloc[0].to_dict()
        # del pin_setting['Unnamed: 0']
        # del cell_name_setting['Unnamed: 0']
        # with open(os.path.join(path+'dataset','cell_index','sky130hd','sky130hd_clock_port.pickle'),'rb') as fp:
        #     with_clock_port_index = pickle.load(fp)
        exception_list = ['sky130_fd_sc_hd__conb_1']
        
        cell_name = None
        input_num = None
        
        # Define for sram
        sram_name = None
        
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
                    if tmp_node_id not in input_port_list.keys():
                        no_input_port_list.append(tmp_node_id)
            elif m1:
                pi = m1.group(1)
                if pi not in input_port_list.keys():
                    no_input_port_list.append(pi)
            
            p2 = re.search(r"\s+output\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line))
            m2 = re.search(r"\s+output\s+(\S+)\;",str(line))
            
            if p2:
                po = p2.group(3)
                po_max = p2.group(1)
                po_min = p2.group(2)
                for x in range(int(po_min),int(po_max)+1):
                    tmp_node_id = str(po)+'['+str(x)+']'
                    if tmp_node_id not in output_port_list.keys():
                        no_output_port_list.append(tmp_node_id)
            
            elif m2:
                po = m2.group(1)
                if po not in output_port_list.keys():
                    no_output_port_list.append(po)
            
            # w1 = re.search(r"\s+wire\s+(\S+)\;",str(line)).group(1)
            # w2 = re.search(r"\s+wire\s+\[([0-9]+)\:+([0-9]+)\]\s+(\S+)\;",str(line))
            if line.__contains__("wire "):
                # print("Reading in the wire")
                # line = line.replace(" ","")
                # w1 = re.search(r"wire(\S+)\;",str(line))
                # w2 = re.search(r"wire\[([0-9]+)\:+([0-9]+)\](\S+)\;",str(line))
                # # w1 = re.search("wire(.*?)\;",str(line))
                # if w2:
                #     wi2 = w2.group(3)
                #     wi2_max = w2.group(1)
                #     wi2_min = w2.group(2)
                #     for x in range(int(wi2_min),int(wi2_max)+1):
                #         tmp_node_id = str(wi2)+'['+str(x)+']'
                #         if not tmp_node_id in in2gateDict.keys():
                #             in2gateDict[tmp_node_id] = []
                #         if not tmp_node_id in out2gateDict.keys():
                #             out2gateDict[tmp_node_id]=[]
                
                # elif w1:
                # #     wi1 = w1.group(1)
                # # # nodeAttributedDict = {
                    
                # # # }
                # # # DAG.add_nodes_from([(idxCounter, nodeAttributedDict)])
                # # # PIPOIDMapping[po] = idxCounter
                # # # idxCounter+=1
                # #     if not wi1 in in2gateDict.keys():
                # #         in2gateDict[wi1]=[]
                # #     if not wi1 in out2gateDict.keys():
                # #         out2gateDict[wi1]=[]
                
                continue
            
            if line.__contains__(");"):
                if cell_name:
                    cell_name = None
                elif sram_name:
                    sram_name = None
            
            if line.__contains__("sky130_fd_sc_hd"):
                cell_name = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
                cell_number = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)      
                # print(cell_setting[cell_setting['name']==cell_name]['num_inputs'].values)
                input_num = cell_setting[cell_setting['name']==cell_name]['num_inputs'].values[0]
                output_num = cell_setting[cell_setting['name']==cell_name]['num_outputs'].values[0]
                current_input_num = 0
                current_output_num = 0
                # input_list = []
                # output_list = []
                # pin_name_list = {}
                
            elif line.__contains__("sky130_sram"):
                sram_name =re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
                sram_number=re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)
                sram_io_dict = {}
                sram_pin_name_list = []
            
            else:
                if cell_name:
                    line = line.replace(" ","")
                    if cell_name in exception_list:
                        pin_name = re.search("\.(.*?)\((.*?)\)",str(line)).group(1)
                        pi = re.search("\.(.*?)\((.*?)\)",str(line)).group(2)
                        if pin_name not in cell_pin_list[cell_number].keys():
                            no_cell_pin_list[cell_name] = [pin_name]
                        current_input_num = input_num
                    elif input_num == current_input_num and output_num-1 > current_output_num:
                        pin_name = re.search("\.(.*?)\((.*?)\),",str(line)).group(1)
                        po = re.search("\.(.*?)\((.*?)\),",str(line)).group(2)
                        if pin_name not in cell_pin_list[cell_number].keys():
                            no_cell_pin_list[cell_name] = [pin_name]
                            current_output_num =+ 1
                    elif input_num == current_input_num and output_num -1 == current_output_num :
                        pin_name = re.search("\.(.*?)\((.*?)\)",str(line)).group(1)
                        po = re.search("\.(.*?)\((.*?)\)",str(line)).group(2)
                        if pin_name not in cell_pin_list[cell_number].keys():
                            no_cell_pin_list[cell_name] = [pin_name]
                    elif input_num > current_input_num:
                        pin_name = re.search("\.(.*?)\((.*?)\),",str(line)).group(1)
                        pi = re.search("\.(.*?)\((.*?)\),",str(line)).group(2)
                        if pin_name not in cell_pin_list[cell_number].keys():
                            no_cell_pin_list[cell_name] = [pin_name]
                        current_input_num += 1
                
                elif sram_name:
                    line = line.replace(" ","")
                    # search_reg = "\.(.*?)\("
                    pin_name = re.search("\.(.*?)\(", str(line)).group(1)
                    bitwidth = sram_setting[sram_setting['name'] == sram_name][pin_name+'_bitwidth'].values[0]
                    # sram_io_dict[pin_name] = []
                    if bitwidth > 1:
                        search_reg = "\.(.*?)\({"
                        for idx in range(int(bitwidth)-1):
                            search_reg += "(.*?),"
                        search_reg += "(.*?)\}\),"
                        for idx in range(int(bitwidth)):
                            p = re.search(search_reg,str(line)).group(idx+2)
                            # sram_io_dict[pin_name].append(p)
                        sram_pin_name_list.append(pin_name)        
                    elif bitwidth == 1:
                        p1 = re.search("\.(.*?)\((.*?)\),",str(line))
                        p2 = re.search("\.(.*?)\((.*?)\)",str(line))
                        if p1:
                            p = p1.group(2)
                        elif p2:
                            p = p2.group(2)
                        # sram_io_dict[pin_name].append(p)
                        sram_pin_name_list.append(pin_name)
                    else:
                        print("Critical Error Occured on loading SRAM setting.",line)
                        exit(1)
                
                else:
                    # print("Skipped the line")
                    continue
                
        no_input_port_list, no_output_port_list = [], []
        no_cell_pin_list = {}
        
        with open(os.path.join(path+'dataset','slew_reports','error_reports',des+'_no_cell_pin_dict.pickle'),'wb') as f:
            pickle.dump(no_cell_pin_list,f)
        f.close()
        
        f = open(os.path.join(path+'dataset','slew_reports','error_reports',des+'_no_cell_pin_dict.txt'),'w')
        for s in no_cell_pin_list.keys():
            f.write(str(s)+"\n")
        f.close()
        f = open(os.path.join(path+'dataset','slew_reports','error_reports',des+'_no_input_port_dict.txt'),'w')
        for s in no_input_port_list:
            f.write(str(s)+"\n")
        f.close()
        f = open(os.path.join(path+'dataset','slew_reports','error_reports',des+'_no_output_port_dict.txt'),'w')
        for s in no_output_port_list:
            f.write(str(s)+"\n")
        f.close()

def double_check():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    Designs = design['circuit'].tolist()
    path = '/home/dkoh2/Github/Preliminary/'
    for des in Designs:
        with open(os.path.join(path+'dataset','slew_reports','error_reports','no_cell_pin_dict',des+'_no_cell_pin_dict.pickle'),'rb') as f:
            no_cell_pin_list = pickle.load(f)
        with open(os.path.join(path+'dataset','slew_reports','error_reports',des+'_no_input_port_dict.txt'),'r') as f:
            no_input_port_list = [line for line in f]
        with open(os.path.join(path+'dataset','slew_reports','error_reports',des+'_no_output_port_dict.txt'),'r') as f:
            no_output_port_list = [line for line in f]
        
        for key in no_cell_pin_list.keys():
            if len(no_cell_pin_list[key]) != 0:
                print(des+" has no cell pin at "+key)
        if len(no_input_port_list) != 0:
            print(des+" has no input port")
        elif len(no_output_port_list) != 0:
            print(des+" has no output port")
        else:
            print(des+" has all the PI/PO ports")

def parsereport_sky130hd_cell_delay():
    design = pd.read_csv('/home/dkoh2/Github/mongoDB/mongo_data_minimal_final_route_Statistics.csv')
    Designs = design['circuit'].tolist()
    path = '/home/dkoh2/Github/Preliminary/'
    for des in Designs:
        print(des)
        timingFile = open(os.path.join(path+'dataset','cell_delay','log',des+'_cell_delay.txt'),'r+')
        timingFileLines = timingFile.readlines()
        timingFile.close()
        in_ports = False
        out_ports = False
        
        cell_instance_list = []
        cell_pin_list = {}
        
        for line in timingFileLines:
            line = line.replace(" ","")
            line = line.replace("\\","")
            if line:
                # print(line)
                pattern1 = re.search(r'(?P<instance>.+?)/(?P<pin>\S+)\^(?P<rise_start>\d+\.\d+):(?P<rise_end>\d+\.\d+)v(?P<fall_start>\d+\.\d+):(?P<fall_end>\d+\.\d+)',line)
                # pattern2 = re.search(r'(?P<pin>\S+)\^(?P<rise_start>\d+\.\d+):(?P<rise_end>\d+\.\d+)v(?P<fall_start>\d+\.\d+):(?P<fall_end>\d+\.\d+)',line)
                
                p1 = re.search(r'\^->\^(?P<rise_time>\d+\.\d+):(?P<fall_time>\d+\.\d+)',line)
                p2 = re.search(r'\^->v(?P<rise_time>\d+\.\d+):(?P<fall_time>\d+\.\d+)',line)
                p3 = re.search(r'v->\^(?P<rise_time>\d+\.\d+):(?P<fall_time>\d+\.\d+)',line)
                p4 = re.search(r'v->v(?P<rise_time>\d+\.\d+):(?P<fall_time>\d+\.\d+)',line)
                # m1 = re.search(r'([0-9\_]+)+\/+(\S+)+\^+([0-9\.]+)+\:+([0-9\.]+)+\v+([0-9\.]+)+\:+([0-9\.]+)',line)
                # m2 = re.search(r'(\S+)+\^+([0-9\.]+)+\:+([0-9\.]+)+\v+([0-9\.]+)+\:+([0-9\.]+)',line)
                # input_ports = re.search("inputports",line)
                # cell_pins = re.search("cellpins",line)
                # output_ports = re.search("outputports",line)
                
                
                if line.__contains__("input_pin"):
                    if out_ports and rise_time and fall_time:
                        cell_pin_list[cell_instance+"/"+cell_out_pin][cell_in_pin] = [rise_time, fall_time]
                        # print(cell_pin_list[cell_instance][cell_pin])

                    cell_instance = None
                    cell_in_pin = None
                    cell_out_pin = None
                    rise_time = None
                    fall_time = None
                    in_ports = True
                    out_ports = False
                elif line.__contains__("output_pin"):
                    in_ports = False
                    out_ports = True
                else:
                    if in_ports:
                        if pattern1:
                            cell_instance = pattern1.group('instance')
                            cell_in_pin = pattern1.group('pin')
                            # if cell_instance not in cell_instance_list:
                            #     cell_instance_list.append(cell_instance)
                            #     cell_pin_list[cell_instance] = {}
                    elif out_ports:
                        if p1:
                            rise_time = p1.group('rise_time')
                        elif p2:
                            fall_time = p2.group('fall_time')
                        elif p3:
                            rise_time = p3.group('rise_time')
                        elif p4:
                            fall_time = p4.group('fall_time')
                        elif pattern1:
                            # if pattern1:
                            cell_instance = pattern1.group('instance')
                            cell_out_pin = pattern1.group('pin')
                            if cell_instance not in cell_instance_list:
                                cell_instance_list.append(cell_instance)
                                cell_pin_list[cell_instance+"/"+cell_out_pin] = {}
                            # print(cell_pin_list)
                            # cell_pin_list[cell_instance][cell_pin] = [rise_time, fall_time]
                            # print(cell_pin_list[cell_instance][cell_pin])
                        else:
                            continue
                    else:
                        continue
                
                
        with open(os.path.join(path+'dataset','cell_delay','cell_pin_dict',des+'_cell_pin_dict.pickle'),'wb') as f:
            pickle.dump(cell_pin_list,f)
        f.close()
        
        f = open(os.path.join(path+'dataset','cell_delay','cell_pin_dict',des+'_cell_pin_dict.txt'),'w')
        for s in cell_pin_list.keys():
            f.write(str(s)+"\n")
        f.close()

def parseArgs():
    # Parser setup
    parser = argparse.ArgumentParser(prog='main', description="main execution for generating parse report")
    
    # Basic Parameters
    parser.add_argument('--desname', required=True, help="Design name ex)RocketTile, coyote_tc")
    parser.add_argument('--platform', required=True, help="Platform ex)sky130hs, nangate45")
    parser.add_argument('--corners', required=True, help="Corners ex)ff_n40C_1v95, ss_n40C_1v60, tt_025C_1v80")
    
    return parser.parse_args()


def main():
    cmdArgs = parseArgs()
    # parsereport_constraints(cmdArgs)
    # parsereport_cells(cmdArgs)
    # parsereport_srams(cmdArgs)
    # parsereport_fakesrams(cmdArgs)
    # parsereport_openroad()
    # parsereport_sky130hd_cells(cmdArgs)
    # parsereport_targetsDict()
    # parsereport_sky130hd_slew()
    # parsereport_sky130hd_input_slew()
    # parsereport_sky130hd_output_slew()
    # check_timing_reports()
    # double_check()
    # parsereport_graphfeatureDict()
    parsereport_sky130hd_cell_delay()

if __name__ == '__main__':
    main()