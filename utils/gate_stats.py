# Coded by Donghyeon Koh
# cshard49@gmail.com

import argparse,os,re,pickle
# import networkx as nx
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt


netlist_id = ['id-000001','id-000002','id-000003','id-000004','id-000005','id-000006','id-000007','id-000008','id-000009','id-000010',
            'id-000011','id-000012','id-000013','id-000014','id-000015','id-000016','id-000017','id-000018','id-000019','id-000020',
            'id-000021','id-000022','id-000023','id-000024','id-000025','id-000026','id-000027','id-000028','id-000029','id-000030',
            'id-000031','id-000032','id-000033','id-000034','id-000035','id-000036','id-000037','id-000038','id-000039','id-000040',
            'id-000041','id-000042','id-000043','id-000044','id-000045','id-000046','id-000047','id-000048']

phase = ["floorplan","place","cts","route"]

gates = ['or4b', 'edfxbp', 'dlygate4sd1', 'dfxtp', 'sdfsbp', 'a32oi', 'lpflow_inputiso0p', 'nand2b', 'o41a', 'or2', 'and2b', 'conb',
         'lpflow_isobufsrckapwr', 'o22ai', 'clkinvlp', 'sdfstp', 'o21a', 'o2111a', 'o221a', 'einvp', 'mux4', 'o21ba', 'maj3',
         'clkdlybuf4s18', 'a2111oi', 'o41ai', 'nor2', 'lpflow_lsbuf_lh_isowell_tap', 'or3b', 'nor4b', 'decap', 'dlymetal6s6s',
         'a22oi', 'lpflow_lsbuf_lh_isowell', 'o221ai', 'probec_p', 'dlxbp', 'ebufn', 'o311a', 'lpflow_lsbuf_lh_hl_isowell_tap',
         'and4', 'o2bb2ai', 'fahcon', 'nand4b', 'sdfbbp', 'a2bb2oi', 'dlxbn', 'dlclkp', 'a311o', 'sdfbbn', 'buf', 'dfbbn', 'dlrtn',
         'dlxtn', 'o21ai', 'clkdlybuf4s15', 'dlxtp', 'sdfrtn', 'macro_sparecell', 'a22o', 'o22a', 'a41o', 'dlygate4sd2', 'a32o',
         'dfbbp', 'a21o', 'dlrtp', 'a31o', 'sdfxtp', 'clkinv', 'o32a', 'fahcin', 'bufbuf', 'dfxbp', 'probe_p', 'nand4', 'dlymetal6s2s',
         'o31a', 'nor4', 'clkdlybuf4s25', 'nand2', 'dlygate4sd3', 'lpflow_inputiso1p', 'dfrtp', 'a211o', 'nor3', 'diode', 'or4', 'fa',
         'lpflow_inputiso0n', 'nand3b', 'or4bb', 'nand3', 'lpflow_decapkapwr', 'edfxtp', 'o211a', 'o211ai', 'dlrbn', 'and2', 'o31ai',
         'nand4bb', 'dfsbp', 'xor2', 'lpflow_isobufsrc', 'clkdlybuf4s50', 'sedfxtp', 'sedfxbp', 'xnor3', 'xor3', 'a41oi', 'lpflow_bleeder',
         'einvn', 'mux2i', 'a221oi', 'lpflow_inputisolatch', 'a21oi', 'dlymetal6s4s', 'a21bo', 'bufinv', 'and4bb', 'clkbuf', 'lpflow_clkinvkapwr',
         'a21boi', 'dfrtn', 'a2111o', 'or3', 'fah', 'dfrbp', 'dlrbp', 'and3', 'sdfrtp', 'sdlclkp', 'o311ai', 'sdfrbp', 'nor3b', 'sdfxbp', 'o2111ai',
         'o2bb2a', 'dfstp', 'o32ai', 'and3b', 'nor2b', 'a222oi', 'o21bai', 'inv', 'xnor2', 'a31oi', 'lpflow_inputiso1n', 'or2b', 'a2bb2o', 'a221o',
         'mux2', 'and4b', 'a311oi', 'nor4bb', 'lpflow_clkbufkapwr', 'ha', 'a211oi','tap']


def GetGateCsv(cmdArgs):
    
    designs = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','total','mongo_data_minimal_final_route_Statistics.csv'))
    design_name = designs['circuit'].tolist()
    
    # Read in synthesized verilog file
    for design in design_name:
        VerilogFile = open(os.path.join(cmdArgs.home_dir,'dataset','synth_data','Pratik_data','sky130hd_'+design+'_synth.v'),'r+')
        VerilogFileLines = VerilogFile.readlines()
        VerilogFile.close()
        
        datadict = {}
        cell_name_list = []
        cell_number_list = []
        
        for line in VerilogFileLines:
            line = line.replace("\\","")
            line = line.replace(" ;",";")
            if len(line) == 0 or line.__contains__("module") or line.__contains__("/*") or line.__contains__("endmodule"):
                continue
            
            if line.__contains__("sky130_fd_sc_hd"):
                cell_name = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
                cell_number = re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)
                cell_name_list.append(cell_name)
                cell_number_list.append(cell_number)
                
            elif line.__contains__("sky130_sram"):
                sram_name =re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(1)
                sram_number =re.search(r'\s+(\S+)\s+(\S+)\s+\(',str(line)).group(2)
                cell_name_list.append(sram_name)
                cell_number_list.append(sram_number)
        
        datadict["name"] = cell_number_list
        datadict["standard_cell"] = cell_name_list
        
        dataframe = pd.DataFrame(datadict) 
        dataframe.to_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','synth',design+'_synth_Statistics.csv'))

def GateVar(cmdArgs):
    
    cell_name = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','cell_reports','sky130hd','sky130_fd_sc_hd__tt_025C_1v80_cell_reports.csv'))
    cell = cell_name['name'].tolist()
    
    keylist = []
    
    for name in cell:
        print(name)
        m1 = re.search(r'sky130_fd_sc_hd__(\S+)_([0-9]+)',name)
        m2 = re.search(r'sky130_fd_sc_hd__(\S+)',name)
        if m1:
            if not m1.group(1) in keylist:
                keylist.append(m1.group(1))
        elif m2:
            if not m2.group(1) in keylist:
                keylist.append(m2.group(1))
        
        # if not m1 in keylist:
        #     keylist.append(m1)
        
    print(keylist)

def GetGateStats(cmdArgs):

    designs = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','total','mongo_data_minimal_final_route_Statistics.csv'))
    design_name = designs['circuit'].tolist()
    
    for p in phase:
        for design in design_name:
            cell_number_count = dict((el,[]) for el in gates)
            for i in netlist_id:
                datadict = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates',p,design+'_'+i+'_'+p+'_Statistics.csv'))
                cell_name_list = datadict['standard_cell'].tolist()
                
                netlist_id_cell_count = dict((el,0) for el in gates)
                            
                for name in cell_name_list:
                    print(name)
                    m1 = re.search(r'sky130_fd_sc_hd__(\S+)_([0-9]+)',name)
                    m2 = re.search(r'sky130_fd_sc_hd__(\S+)',name)
                    if m1:
                        netlist_id_cell_count[m1.group(1)] +=1
                    elif m2:
                        netlist_id_cell_count[m2.group(1)] +=1
                
                for key,value in netlist_id_cell_count.items():
                    cell_number_count[key].append(value)
                        
            df = pd.DataFrame(cell_number_count,index=netlist_id)
            df.to_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','statistics',design+'_'+p+'_count_Statistics.csv'))

def GetSynthGateStats(cmdArgs):

    designs = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','total','mongo_data_minimal_final_route_Statistics.csv'))
    design_name = designs['circuit'].tolist()
    
    for design in design_name:
        cell_number_count = dict((el,0) for el in gates)
        datadict = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','synth',design+'_synth_Statistics.csv'))
        cell_name_list = datadict['standard_cell'].tolist()
                            
        for name in cell_name_list:
            m1 = re.search(r'sky130_fd_sc_hd__(\S+)_([0-9]+)',name)
            m2 = re.search(r'sky130_fd_sc_hd__(\S+)',name)
            if m1:
                cell_number_count[m1.group(1)] +=1
            elif m2:
                cell_number_count[m2.group(1)] +=1
                    
        df = pd.DataFrame(cell_number_count,index=[0])
        df.to_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','statistics',design+'_synth_count_Statistics.csv'))

def CompareGate(cmdArgs):
    designs = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','total','mongo_data_minimal_final_route_Statistics.csv'))
    design_name = designs['circuit'].tolist()
        
    for d in design_name:
        # total_cell = []
        
        # synth_gate = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','synth',d+'_synth_Statistics.csv'))
        # synth_gate_instance = synth_gate['name'].tolist()
        for i in netlist_id:
            cell_instance_list = []
            cell_list = []
            synth_gate = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates',cmdArgs.phase1,d+'_'+i+'_'+cmdArgs.phase1+'_Statistics.csv'))
            synth_gate_instance = synth_gate['name'].tolist()
            
            # route_gate = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','route',d+'_'+i+'_route_Statistics.csv'))
            route_gate = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates',cmdArgs.phase2,d+'_'+i+'_'+cmdArgs.phase2+'_Statistics.csv'))
            route_gate_instance = route_gate['name'].tolist()
            for inst in synth_gate_instance:
                synth_gate_cell = synth_gate[synth_gate['name']==inst].iloc[0]['standard_cell']
                if inst in route_gate_instance:
                    route_gate_cell = route_gate[route_gate['name']==inst].iloc[0]['standard_cell']
                    if synth_gate_cell==route_gate_cell:
                        continue
                    else:
                        cell_instance_list.append(inst)
                        cell_list.append(synth_gate_cell)
                else:
                    cell_instance_list.append(inst)
                    cell_list.append(synth_gate_cell)

            gate_dict = {}
            gate_dict['name'] = cell_instance_list
            gate_dict['standard_cell'] = cell_list
            dataframe = pd.DataFrame(gate_dict) 
            dataframe.to_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates',cmdArgs.phase1+'2'+cmdArgs.phase2,d+'_'+i+'_'+cmdArgs.phase1+'2'+cmdArgs.phase2+'_Statistics.csv'))
            
        #     total_cell.append(len(cell_instance_list))
    
        # total_dict = {}
        # total_dict['cell_num'] = total_cell
        # dataframe = pd.DataFrame(total_dict)
        # dataframe.to_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','statistics','synth2route',d+'_synth2route_count_Statistics.csv'))

def CompareGatesCount(cmdArgs):
    designs = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','total','mongo_data_minimal_final_route_Statistics.csv'))
    design_name = designs['circuit'].tolist()
    
    for design in design_name:
        cell_number_count = dict((el,[]) for el in gates)
        for i in netlist_id:
            datadict = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates',cmdArgs.phase1+'2'+cmdArgs.phase2,design+'_'+i+'_'+cmdArgs.phase1+'2'+cmdArgs.phase2+'_Statistics.csv'))
            cell_name_list = datadict['standard_cell'].tolist()
            
            netlist_id_cell_count = dict((el,0) for el in gates)
                        
            for name in cell_name_list:
                # print(name)
                m1 = re.search(r'sky130_fd_sc_hd__(\S+)_([0-9]+)',name)
                m2 = re.search(r'sky130_fd_sc_hd__(\S+)',name)
                if m1:
                    netlist_id_cell_count[m1.group(1)] +=1
                elif m2:
                    netlist_id_cell_count[m2.group(1)] +=1
            
            for key,value in netlist_id_cell_count.items():
                cell_number_count[key].append(value)
                    
        df = pd.DataFrame(cell_number_count,index=netlist_id)
        df.to_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','statistics',cmdArgs.phase1+'2'+cmdArgs.phase2,design+'_'+cmdArgs.phase1+'2'+cmdArgs.phase2+'_count_Statistics.csv'))

def CalculateMeanGates(cmdArgs):
    designs = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','total','mongo_data_minimal_final_route_Statistics.csv'))
    design_name = designs['circuit'].tolist()
    cell_number_count = dict((el,[]) for el in gates)
    
    for design in design_name:
        datadict = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','statistics',cmdArgs.phase1+'2'+cmdArgs.phase2,design+'_'+cmdArgs.phase1+'2'+cmdArgs.phase2+'_count_Statistics.csv'))
        netlist_id_cell_count = dict((el,0) for el in gates)
        del datadict['Unnamed: 0']
        # print(datadict.keys())
        for key,value in datadict.items():
            # del datadict['Unnamed: 0']
            # print(datadict['Unnamed:0'])
            netlist_id_cell_count[key] += np.mean(value)
                    
        for key,value in netlist_id_cell_count.items():
            cell_number_count[key].append(value)
                
    df = pd.DataFrame(cell_number_count,index=design_name)
    df.to_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','statistics',cmdArgs.phase1+'2'+cmdArgs.phase2,cmdArgs.phase1+'2'+cmdArgs.phase2+'_mean_Statistics.csv'))

    
def plotBoxplot(cmdArgs):
    designs = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','total','mongo_data_minimal_final_route_Statistics.csv'))
    design_name = designs['circuit'].tolist()
        
    for d in design_name:
        datalist = []
        means= []
        for p in phase:
            datadict = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','statistics',p,d+'_'+p+'_count_Statistics.csv'))
            datadict_numeric = datadict.apply(pd.to_numeric, errors='coerce')
            # print(datadict_numeric)
            var = datadict_numeric.sum(axis=1)
            datalist.append(var)
            means.append(np.mean(var))
        
        plt.figure()
        # fig.add_axes(phase)
        plt.boxplot(datalist,labels=phase)
        plt.plot([1, 2, 3, 4],means, marker='o', color='green')
        plt.xticks([1, 2, 3, 4], phase)
        plt.title(d+'_Boxplot')
        plt.xlabel('Phase')
        plt.ylabel('Gates')
        plt.savefig(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates','statistics','plot',d+'_Boxplot.png'),bbox_inches='tight')
        plt.close()
    
def renamecsv(cmdArgs):
    designs = pd.read_csv(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','total','mongo_data_minimal_final_route_Statistics.csv'))
    design_name = designs['circuit'].tolist()
        
    for d in design_name:
        for i in netlist_id:
            os.rename(os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates',cmdArgs.phase1+'2'+cmdArgs.phase2,d+'_'+i+'_'+cmdArgs.phase1+'2route_Statistics.csv'),
                      os.path.join(cmdArgs.home_dir,'dataset','mongoDB_statistics','gates',cmdArgs.phase1+'2'+cmdArgs.phase2,d+'_'+i+'_'+cmdArgs.phase1+'2'+cmdArgs.phase2+'_Statistics.csv'))

def parseCmdLineArgs():
    parser = argparse.ArgumentParser(prog='Pytorch-geometric data conversion', description="Circuit characteristics")
    parser.add_argument('--version',action='version', version='1.0.0')
    parser.add_argument('--home_dir',required=True, help="Home directory ex) /home/dkoh2/Github/Preliminary")
    parser.add_argument('--phase1',required=True, help="Design phase start")
    parser.add_argument('--phase2',required=True, help="Design phase end")
    # parser.add_argument('--corners', required=True, help="Corners ex)ff_n40C_1v95 or ss_n40C_1v60")

    return parser.parse_args()

def main():
    # Get the parser
    cmdArgs = parseCmdLineArgs()
    # Get graph from the verilog file
    # GetGateCsv(cmdArgs)
    # GateVar(cmdArgs)
    # GetGateStats(cmdArgs)
    # GetSynthGateStats(cmdArgs)
    CompareGate(cmdArgs)
    # renamecsv(cmdArgs)
    CompareGatesCount(cmdArgs)
    CalculateMeanGates(cmdArgs)
    # makeHist(cmdArgs)
    # plotBoxplot(cmdArgs)

if __name__ == '__main__':
    main()