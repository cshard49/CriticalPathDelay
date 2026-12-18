import re,os,sys,argparse
import pandas as pd
import numpy as np
import pickle

def parseindex(cmdArgs):
    cell_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_cell_reports.csv')
    cell_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hs__'+cmdArgs.corners+'_pin_reports.csv')
    sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.platform+'_sram_cell_reports.csv')
    sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.platform+'_sram_pin_reports.csv')
    
    # Set node type for one hot encoding
    pin_setting = {
        "PI" : 0,
        "PO" : 1
    }
    pin_setting_list = np.append(cell_pin_setting['pin_name'].values, sram_pin_setting['pin_name'].values)
    # pin_setting_list = np.array(cell_pin_setting['pin_name'].values)

    for index, pin_set in enumerate(pin_setting_list):
        pin_setting[pin_set] = index+2
        
    cell_name_setting = {
        "PI" : 0,
        "PO" : 1
    }
    cell_name_setting_list = np.append(cell_setting["name"].values, sram_setting["name"].values)
    # cell_name_setting_list = np.array(cell_setting["name"].values)    
    for index, cell_set in enumerate(cell_name_setting_list):
        cell_name_setting[cell_set] = index+2
    
    pin_index = pd.DataFrame(pin_setting,index=[0]) 
    pin_index.to_csv(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_pin_index.csv')
    
    cell_index = pd.DataFrame(cell_name_setting,index=[0]) 
    cell_index.to_csv(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_cell_index.csv')
    
    # Specify gates with no clock input
    cell_clock_port_list = ["CLK","CLK_N","D","DE","SCD","SCE","SET_B","GATE","RESET_B"]
    sram_port_list = ['clk', 'we_in', 'ce_in','rd_out','addr_in','wd_in','w_mask_in']
    # cell_clock_port_list += sram_port_list
    
    with_clock_port_index = []
    for name in cell_clock_port_list:
        with_clock_port_index.append(pin_setting[name])
        
    for name in sram_pin_setting['pin_name'].values:
        with_clock_port_index.append(pin_setting[name])
    
    with_clock_cell_list = []
    for cell in cell_setting['name'].values:
        with_clock = False
        for port in cell_clock_port_list:
            if not cell_setting[cell_setting['name']==cell][port].values[0] == 0:
                with_clock = True
        if with_clock:
            with_clock_cell_list.append(cell)
    
    for cell in sram_setting['name'].values:
        with_clock_cell_list.append(cell)
    
    with open(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_clock_port.pickle','wb') as f:
        # for s in with_clock_port_index:
        #     f.write(str(s)+"\n")
        pickle.dump(with_clock_port_index,f)
    
    with open(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_clock_cell.pickle','wb') as f:
        # for s in with_clock_cell_list:
        #     f.write(str(s)+"\n")  
        pickle.dump(with_clock_cell_list,f)  

def parseindex_sky130hd(cmdArgs):
    cell_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hd__'+cmdArgs.corners+'_cell_reports.csv')
    cell_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/sky130_fd_sc_hd__'+cmdArgs.corners+'_pin_reports.csv')
    sram_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.platform+'_sram_cell_reports.csv')
    sram_pin_setting = pd.read_csv(cmdArgs.home_dir+'/dataset/cell_data/'+cmdArgs.platform+'_sram_pin_reports.csv')
    
    # Set node type for one hot encoding
    pin_setting = {
        "PI" : 0,
        "PO" : 1,
        # "INTERCONNECT": 2
    }
    pin_setting_list = np.append(cell_pin_setting['pin_name'].values,sram_pin_setting['pin_name'].values)

    for index, pin_set in enumerate(pin_setting_list):
        pin_setting[pin_set] = index+2
        
    cell_name_setting = {
        "PI" : 0,
        "PO" : 1,
        # "INTERCONNECT": 2
    }
    cell_name_setting_list = np.append(cell_setting["name"].values,sram_setting['name'].values)    
    for index, cell_set in enumerate(cell_name_setting_list):
        cell_name_setting[cell_set] = index+2
    
    pin_index = pd.DataFrame(pin_setting,index=[0]) 
    pin_index.to_csv(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_pin_index.csv')
    
    cell_index = pd.DataFrame(cell_name_setting,index=[0]) 
    cell_index.to_csv(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_cell_index.csv')
    
    # Specify gates with no clock input
    cell_clock_port_list = ["CLK","CLK_N","D","DE","SCD","SCE","SET_B","GATE","RESET_B"]
    # sram_port_list = ['clk', 'we_in', 'ce_in','rd_out','addr_in','wd_in','w_mask_in']
    # cell_clock_port_list += sram_port_list
    
    with_clock_port_index = []
    for name in cell_clock_port_list:
        with_clock_port_index.append(pin_setting[name])
        
    # for name in sram_pin_setting['pin_name'].values:
    #     with_clock_port_index.append(pin_setting[name])
    
    with_clock_cell_list = []
    for cell in cell_setting['name'].values:
        with_clock = False
        for port in cell_clock_port_list:
            if not cell_setting[cell_setting['name']==cell][port].values[0] == 0:
                with_clock = True
        if with_clock:
            with_clock_cell_list.append(cell)
            
    for cell in sram_setting['name'].values:
        with_clock_cell_list.append(cell)
    
    # for cell in sram_setting['name'].values:
    #     with_clock_cell_list.append(cell)
    
    with open(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_clock_port.pickle','wb') as f:
        # for s in with_clock_port_index:
        #     f.write(str(s)+"\n")
        pickle.dump(with_clock_port_index,f)
    
    f = open(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_clock_port.txt','w')
    for s in with_clock_port_index:
        f.write(str(s)+"\n")
    f.close()
    
    with open(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_clock_cell.pickle','wb') as f:
        # for s in with_clock_cell_list:
        #     f.write(str(s)+"\n")  
        pickle.dump(with_clock_cell_list,f)
    
    f = open(str(cmdArgs.home_dir)+'/dataset/cell_data/'+str(cmdArgs.platform)+'_clock_cell.txt','w')
    for s in with_clock_cell_list:
        f.write(str(s)+"\n")
    f.close()
        
def parseArgs():
    # Parser setup
    parser = argparse.ArgumentParser(prog='main', description="main execution for generating parse report")
    
    # Basic Parameters
    parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Github/Preliminary")
    parser.add_argument('--platform', required=True, help="Platform ex)sky130hs, nangate45")
    parser.add_argument('--corners', required=True, help="Corners ex)ff_n40C_1v95, ss_n40C_1v60, tt_025C_1v80")
    
    return parser.parse_args()


def main():
    cmdArgs = parseArgs()
    # parsereport_constraints(cmdArgs)
    # parsereport_cells(cmdArgs)
    # parseindex(cmdArgs)
    # parsereport_fakesrams(cmdArgs)
    parseindex_sky130hd(cmdArgs)

if __name__ == '__main__':
    main()