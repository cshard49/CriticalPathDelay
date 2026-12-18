#!/usr/bin/bash
# Set common parameters for main.py
home_dir = /home/dkoh2/Github/Preliminary/
desname = des3_perf
platform = sky130hd
corners = tt_025C_1v80
# corners = ff_n40C_1v95
# DES_NAME = ac97_ctrl aes_core des3_area des3_perf ethernet fpu i2c mem_ctrl pci sasc simple_spi spi ss_pcm systemcaes systemcdes tv80 usb_funct usb_phy vga_lcd wb_dma
DES_NAME = ethernet fpu i2c mem_ctrl pci sasc simple_spi spi ss_pcm systemcaes systemcdes tv80 usb_funct usb_phy vga_lcd wb_dma
ID_SEQUENCE = id-000001 id-000002 id-000003 id-000004 id-000005 id-000006 id-000007 id-000008 id-000009 id-000010 id-000011 id-000012 id-000013 id-000014 id-000015 id-000016 id-000017 id-000018 id-000019 id-000020 id-000021 id-000022 id-000023 id-000024 id-000025 id-000026 id-000027 id-000028 id-000029 id-000030 id-000031 id-000032 id-000033 id-000034 id-000035 id-000036 id-000037 id-000038 id-000039 id-000040 id-000041 id-000042 id-000043 id-000044 id-000045 id-000046 id-000047 id-000048
# TMP_DES_NAME = usb_funct usb_phy vga_lcd wb_dma
# DES_NAME_NEED = tv80
# Set synth2graphml parameter
dataset_dir_pin2node = /home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node
dataset_dir_gate2node = /home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node
dataset_dir = /home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node
tech = networkx
node_type = pin2node
# gmlpath = /home/dkoh2/Github/Preliminary/dataset/graphml/$(node_type)/$(corners)
graphmlfile = gcd_cyclic_pin2node
graphmlfile_cyclic = RocketTile_acyclic_gate2node
graphmlfile_acyclic = RocketTile_cyclic_gate2node
# Parameters for training
model_phase = train                  						# Train,Evaluate,Retrain
dataset = cv_1
model_type = GCN											# GCN, GAT, EGAT
epochs = 10000
batch = 1
lr = 1e-3
random_seed = 100
cuda_idx = 0
# Parameters for cross-validation
crossvalidation = False    									# SK (Stratified K fold), False, CV (ShuffleSplit cross-vadliation)
num_splits = 40
# Parameters for evaluation
load_former_model = pin2node_1-epoch-96-val_loss-19030.457.pt		# gcn-epoch-60-val_loss-78.916.pt, gcn-epoch-80-val_loss-0.000.pt
# load_gnn_model = gcn-epoch-80-val_loss-0.000.pt				# gcn-epoch-60-val_loss-78.916.pt, gcn-epoch-80-val_loss-0.000.pt
# Parameters for transfer learning
retrain_dataset = area_2
# load_model_type = GCN										# GCN, GAT, EGAT
# Full_layer = False											# True or False
# Freeze_on = True											# True or False
# Set parameters for generate results
load_dir = /home/dkoh2/Github/Graph_Embed/results
num_dir = Single
# GMl_pin2node_Lopera = ethernet i2c mem_ctrl pci sasc simple_spi spi ss_pcm systemcaes systemcdes tv80 usb_funct usb_phy vga_lcd wb_dma fpu
# GMl_gate2node =  fpu i2c mem_ctrl pci sasc simple_spi spi ss_pcm systemcaes systemcdes tv80 usb_funct usb_phy vga_lcd wb_dma ethernet

.PHONY = datagen train train_gate2node_dataset train_pin2node_dataset train_pin2node_LUT_slew Synth2Graphml_pin2node_Lopera Synth2Graphml_pin2node Synth2Graphml_gate2node Gen_Graphml2PyG PrintGraphml CompareGraphml Parsereport Parseindex
.PHONY = Gen_Graphml2PyG_gate2node Gen_Graphml2PyG_pin2node Gen_Graphml2PyG_pin2node_LUT_slew Gen_Graphml2PyG_pin2node_Lopera
datagen: $(DES_NAME)

$(DES_NAME):
	python3 /home/dkoh2/Github/Preliminary/datagen/$(platform)/Synth2Graphml_$(platform)_pin2node_Lopera.py --home_dir $(home_dir) --desname $(@) --corners $(corners)
#	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera --home_dir $(home_dir) --desname $(@) --corners $(corners) --tech $(tech) --node_type pin2node
#	python3 /home/dkoh2/Github/Preliminary/datagen/$(platform)/Synth2Graphml_$(platform)_gate2node.py --home_dir $(home_dir) --desname $(@) --corners $(corners)
#	python3 /home/dkoh2/Github/Preliminary/datagen/$(platform)/Synth2Graphml_$(platform)_pin2node.py --home_dir $(home_dir) --desname $(@) --corners $(corners)
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera --home_dir $(home_dir) --desname $(@) --corners $(corners) --tech $(tech) --node_type pin2node_Lopera
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node --home_dir $(home_dir) --desname $(@) --corners $(corners) --tech $(tech) --node_type gate2node
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node --home_dir $(home_dir) --desname $(@) --corners $(corners) --tech $(tech) --node_type pin2node
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_LUT_slew --home_dir $(home_dir) --desname $(@) --corners $(corners) --tech $(tech) --node_type pin2node_LUT_slew

Synth2Graphml_pin2node_Lopera:
	python3 /home/dkoh2/Github/Preliminary/datagen/$(platform)/Synth2Graphml_$(platform)_pin2node_Lopera.py --home_dir $(home_dir) --desname $(desname) --corners $(corners)

train:
	python3 /home/dkoh2/Github/Preliminary/main.py --model_phase train --dataset $(dataset) --node_type $(node_type) --model_type $(model_type) --epochs $(epochs) --batch $(batch) --lr $(lr) --random_seed $(random_seed) --cuda_idx $(cuda_idx) --crossvalidation $(crossvalidation) --num_splits $(num_splits) --load_former_model $(load_former_model) --retrain_dataset $(retrain_dataset) > /home/dkoh2/Github/Preliminary/logs/$(node_type)/train_$(node_type)_$(model_type)_$(dataset).log

train_CV:
	python3 /home/dkoh2/Github/Preliminary/main.py --model_phase $(model_phase) --dataset $(dataset) --node_type $(node_type) --model_type $(model_type) --epochs $(epochs) --batch $(batch) --lr $(lr) --random_seed $(random_seed) --cuda_idx $(cuda_idx) --crossvalidation $(crossvalidation) --num_splits $(num_splits) --load_former_model $(load_former_model) --retrain_dataset $(retrain_dataset) > /home/dkoh2/Github/Preliminary/logs/$(node_type)/train_$(node_type)_$(model_type)_$(dataset)_$(retrain_dataset).log

evaluate:
	python3 /home/dkoh2/Github/Preliminary/main.py --model_phase evaluate --dataset $(dataset) --node_type $(node_type) --model_type $(model_type) --epochs $(epochs) --batch $(batch) --lr $(lr) --random_seed $(random_seed) --cuda_idx $(cuda_idx) --crossvalidation $(crossvalidation) --num_splits $(num_splits) --load_former_model $(load_former_model) --retrain_dataset $(retrain_dataset) > /home/dkoh2/Github/Preliminary/logs/$(node_type)/evaluate_$(node_type)_$(model_type)_$(dataset)_$(node_type).log

retrain:
	python3.11 /home/dkoh2/Github/Preliminary/main.py --model_phase retrain --dataset $(dataset) --node_type $(node_type) --model_type $(model_type) --epochs $(epochs) --batch $(batch) --lr $(lr) --random_seed $(random_seed) --cuda_idx $(cuda_idx) --crossvalidation $(crossvalidation) --num_splits $(num_splits) --load_former_model $(load_former_model) --retrain_dataset $(retrain_dataset) > /home/dkoh2/Github/Preliminary/logs/$(node_type)/retrain_$(node_type)_$(model_type)_$(dataset)_$(retrain_dataset).log

generate_results:
	python3 /home/dkoh2/Github/Preliminary/run/plotResults.py --name_design $(dataset) --load_dir $(load_dir) --model $(model)

Synth2Graphml_pin2node:
	python3 /home/dkoh2/Github/Preliminary/datagen/$(platform)/Synth2Graphml_$(platform)_pin2node.py --home_dir $(home_dir) --desname $(desname) --corners $(corners)

Synth2Graphml_gate2node:
	python3 /home/dkoh2/Github/Preliminary/datagen/$(platform)/Synth2Graphml_$(platform)_gate2node.py --home_dir $(home_dir) --desname $(desname) --corners $(corners)

Gen_Graphml2PyG:
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir $(dataset_dir) --home_dir $(home_dir) --desname $(desname) --corners $(corners) --tech $(tech) --node_type $(node_type)

Gen_Graphml2PyG_gate2node:
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/gate2node --home_dir $(home_dir) --desname $(desname) --corners $(corners) --tech $(tech) --node_type gate2node

Gen_Graphml2PyG_pin2node:
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node --home_dir $(home_dir) --desname $(desname) --corners $(corners) --tech $(tech) --node_type pin2node

Gen_Graphml2PyG_pin2node_LUT_slew:
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_LUT_slew --home_dir $(home_dir) --desname $(desname) --corners $(corners) --tech $(tech) --node_type pin2node_LUT_slew

Gen_Graphml2PyG_pin2node_Lopera:
	python3 /home/dkoh2/Github/Preliminary/datagen/common/Graphml2PyG.py --dataset_dir /home/dkoh2/Github/Preliminary/dataset/pyG_data/pin2node_Lopera --home_dir $(home_dir) --desname $(desname) --corners $(corners) --tech $(tech) --node_type pin2node_Lopera

PrintGraphml:
	python3 /home/dkoh2/Github/Preliminary/datagen/common/PrintGraphml.py --home_dir $(home_dir) --graphmlfile $(graphmlfile) --desname $(desname) --corners $(corners)

CompareGraphml:
	python3 /home/dkoh2/Github/Preliminary/datagen/common/CompareGraphml.py --home_dir $(home_dir) --graphmlfile_cyclic $(graphmlfile_cyclic) --graphmlfile_acyclic $(graphmlfile_acyclic)

Parsereport:
	python3 /home/dkoh2/Github/Preliminary/utils/parsereport.py --desname $(desname) --platform $(platform) --corners $(corners)

Parseindex:
	python3 /home/dkoh2/Github/Preliminary/utils/parseindex.py --home_dir $(home_dir) --platform $(platform) --corners $(corners)