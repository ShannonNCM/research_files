#import libraries
import numpy as np
from ase.io import read, write
from ase import Atoms
import torch
import yaml
import json
import matplotlib.pyplot as plt
import pandas as pd
import os
import sys
import re
import shutil  # Critical for copying milestones out of the workspace
import glob
import functions as f

#epoch_values = [1,3]
epoch_values = list(range(80, 101, 20))
#para correlo solo para un numbero de epochs en especifico:
'''Model 1 revisar numbero de epochs
   Model 2 
   Model 3 '''
epoch_values = 96


# nombres de los modelos a usar
models = ['../model_Fe_Si_B_260311/freeze_training/matpes_nofe8b4_freeze_6_0.0001_1000_10_rnd_e/model_rnd_e_matpes_nofe8b4_freeze_6_lr0.0001_1000_10.model',
          '../model_Fe_Si_B_260311/freeze_training/matpes_nofe8b4_freeze_6_0.0001_1000_10_rnd_e_345/model_rnd_e_matpes_nofe8b4_freeze_6_lr0.0001_1000_10_345.model',
          '../model_Fe_Si_B_260311/freeze_training/matpes_nofe8b4_freeze_6_0.0001_1000_10_rnd_e_567/model_rnd_e_matpes_nofe8b4_freeze_6_lr0.0001_1000_10_567.model']

for epochs in epoch_values:
    ## ------------------------------------------------------------------
    # variable setup ! siempe hay que revisarlo
    ## ------------------------------------------------------------------
    model = models[0] # esto se edita
    model_idx = 1 # esto se edita 
    seed = 123 # esto se edita
    stage = 'first'
    #frozen_layers = 4
    soft_frozen_layers = 4
    soft_factor = 0.1
    device = 'cuda'
    #model_id = f'model_{model_idx}_{frozen_layers}'
    model_id = f'model_{model_idx}_soft_{soft_frozen_layers}_{soft_factor}'
    learning_rate = 1e-5
    num_epoch = epochs
    batch_size = 10

    # 1. Original evaluation paths (where files must end up)
    folder = f'{model_id}_{learning_rate}_{num_epoch}_{batch_size}'
    path = f'AL_model/{stage}_stage/{model_id}/{folder}'
    os.makedirs(path, exist_ok=True)
    os.makedirs(f'{path}/img_res', exist_ok=True)
    os.makedirs(f'{path}/test_res', exist_ok=True)

    # 2. Shared workspace path (this is where mace trains continuously) 
    #    keeping the folder names and model the same
    shared_folder = f'{model_id}_{learning_rate}_continuous_{batch_size}'
    shared_path = f'AL_model/first_stage/{shared_folder}'
    os.makedirs(f"{shared_path}/checkpoints", exist_ok=True)
    #.   mace internal names
    mace_internal_name = f'{model_id}_lr{learning_rate}_continuous_{batch_size}'
    final_eval_name = f'{model_id}_lr{learning_rate}_{num_epoch}_{batch_size}'

    #.   training and test files
    train_file = f'al_train_data_1.xyz'
    test_file = f'al_test_data_1.xyz'

    ## -------------------------------------------------------------------
    # Writing the yml file
    ## -------------------------------------------------------------------
    config = {
        'foundation_model': f'{model}',
        'multiheads_finetuning': False,
        #'freeze': frozen_layers,
        'soft_freeze': soft_frozen_layers,
        'soft_freeze_factor': soft_factor,
        "name": mace_internal_name,   # Stays constant
        "model_dir": shared_path,     # Stays constant
        "log_dir": f"{shared_path}/log",      
        "checkpoints_dir": f"{shared_path}/checkpoints", 
        "results_dir": f"{shared_path}/results", 
        "train_file": train_file,
        "valid_fraction": 0.1,
        "test_file": test_file,
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
        "batch_size": batch_size,
        "max_num_epochs": num_epoch,  # Extends the ceiling limit every pass
        "lr": learning_rate,
        "device": device,
        "seed": seed,
        "restart_latest": True,       # Forces optimizer recovery
    }
    with open(f'config_freeze.yml', 'w') as f_yml:
        yaml.dump(config, f_yml, sort_keys=False)

    ## -------------------------------------------------------------------
    # Perform training
    ## -------------------------------------------------------------------
    import warnings
    warnings.filterwarnings('ignore')
    from mace.cli.run_train import main as mace_run_train_main
    import sys
    import logging

    def train_mace(config_file_path):
        logging.getLogger().handlers.clear()
        sys.argv = ['program', '--config', config_file_path]
        mace_run_train_main()

    train_mace(f'config_freeze.yml')

    ## -------------------------------------------------------------------
    # Extraction step
    #   copy the model out and rename it to match the naming format
    ## -------------------------------------------------------------------
    os.makedirs(f'{path}/results', exist_ok=True)

    # 1. Sync the active log file
    shared_results_file = f'{shared_path}/results/{mace_internal_name}_run-{seed}_train.txt'
    target_results_file = f'{path}/results/{final_eval_name}_run-{seed}_train.txt'
    if os.path.exists(shared_results_file):
        shutil.copy(shared_results_file, target_results_file)

    # 2. Sync the newly compiled weights file
    shared_compiled_model = f'{shared_path}/{mace_internal_name}.model'
    target_compiled_model = f'{path}/{final_eval_name}.model'
    if os.path.exists(shared_compiled_model):
        shutil.copy(shared_compiled_model, target_compiled_model)

    # 3. Backup the full uncompiled checkpoint for the specific milestone
    os.makedirs(f'{path}/checkpoints', exist_ok=True)
    shared_epoch_checkpoints = glob.glob(f'{shared_path}/checkpoints/{mace_internal_name}_*.pt')
    target_epoch_checkpoint = f'{path}/checkpoints/'
    for checkpoint in shared_epoch_checkpoints:
        shutil.copy(checkpoint, target_epoch_checkpoint)

    ## -------------------------------------------------------------------
    # Reading the information on the results file 
    ## -------------------------------------------------------------------
    results = f'{path}/results/{final_eval_name}_run-{seed}_train.txt'
    data = []
    with open(results, 'r') as f_res:
        for line in f_res:
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue
                
    ## -------------------------------------------------------------------
    # Plotting the results
    ## -------------------------------------------------------------------
    df = pd.DataFrame(data)
    train_df = df[df['mode']=='opt'].copy()
    val_df = df[df['mode']=='eval'].copy().dropna()
    train_df = train_df.groupby('epoch', as_index=False)['loss'].mean()
    train_df['epoch'] += 1
    val_df['epoch'] += 1

    f.plot_mae(val_df, 'epoch', ['mae_e_per_atom','mae_f'])
    f.plot_loss([(train_df, 'train'),(val_df,'val')],'epoch','loss', final_eval_name, path)


    ## -------------------------------------------------------------------
    # Evaluation
    ## -------------------------------------------------------------------
    from mace.cli.eval_configs import main as mace_eval_configs_main
    import sys

    def eval_mace(model_path, configs, output, device=device):
        if device == 'cuda':
            torch.cuda.empty_cache()
            batch_size_param = '1'
        else:
            batch_size_param = str(batch_size)

        sys.argv=['program', '--configs', configs, '--model', model_path, '--output', output, '--device', device, '--batch_size', batch_size_param]
        mace_eval_configs_main()

    # Evaluate the milestone extracted
    eval_mace(model_path=f'{path}/{final_eval_name}.model',
            configs=train_file,
            output=f'{path}/test_res/{final_eval_name}_train.xyz')

    eval_mace(model_path=f'{path}/{final_eval_name}.model',
            configs=test_file,
            output=f'{path}/test_res/{final_eval_name}_test.xyz')

    ## -------------------------------------------------------------------
    # Analyze the results from the evaluation
    ## -------------------------------------------------------------------

    test_df = f.eval_read(final_eval_name, 'test', path)
    train_df = f.eval_read(final_eval_name, 'train', path)
    train_df = train_df[3:] 
    test_df1 = test_df[['config', 'n_atoms', 'REF_energy', 'MACE_energy', 'REF_e/atom_meV', 'MACE_e/atom_meV']].copy()
    train_df1 = train_df[['config', 'n_atoms', 'REF_energy', 'MACE_energy', 'REF_e/atom_meV', 'MACE_e/atom_meV']].copy()
    train_df2 = f.forces(train_df)
    test_df2 = f.forces(test_df)

    f.plot_comparison([test_df1, train_df1], 
                    ['REF_energy', 'REF_e/atom_meV'], ['MACE_energy','MACE_e/atom_meV'], ['Test data', 'Train data'], 'energy', final_eval_name, path)

    f.plot_comparison([test_df2, train_df2], 
                    ['REF_force'], ['MACE_force'], ['Test data', 'Train data'], 'forces', final_eval_name, path)

    ref = 'REF_e/atom_meV'
    pred = 'MACE_e/atom_meV'
    test_error = f.errors(test_df, 'test_energy', ref, pred)
    train_error = f.errors(train_df, 'train_energy', ref, pred)
    e_errors = pd.concat([test_error, train_error])
    test_config_error = f.config_errors(test_df, 'test_energy', ref, pred)
    train_config_error = f.config_errors(train_df, 'train_energy', ref, pred)
    config_errors = pd.concat([test_config_error, train_config_error])
    ref = 'REF_force'
    pred = 'MACE_force'
    test_error = f.errors(test_df2, 'test_force', ref, pred)
    train_error = f.errors(train_df2, 'train_force', ref, pred)
    f_errors = pd.concat([test_error, train_error])
    errors = pd.concat([e_errors,f_errors])

    with pd.ExcelWriter(f'{path}/test_res/{final_eval_name}_test.xlsx') as writer:
        test_df1.to_excel(writer, sheet_name='test_predictions')
        train_df1.to_excel(writer, sheet_name='train_predictions')
        errors.to_excel(writer, sheet_name='errors')
        config_errors.to_excel(writer, sheet_name='config_errors')