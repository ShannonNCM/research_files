#libraries
#import libraries
import numpy as np
import torch
import yaml
import json
import matplotlib.pyplot as plt
import pandas as pd
import os
import sys
import re
import glob
#ase libraries
from ase.io import read, write
from ase import Atoms
from mace.calculators import MACECalculator
from tqdm import tqdm
from ase import units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, ZeroRotation, MaxwellBoltzmannDistribution

#setting the variables

#para seleccionar las estructuras para el calculo en dft
#usando el promedio de los errores de los tres modelos en meV/atom y meV/angstrom
e_rmse_1 = 21.1 
f_rmse_1 = 170.7
e_rmse_2 = 22.7
f_rmse_2 = 164.0
e_rmse_3 = 19.7
f_rmse_3 = 172.3

e_rmse = np.mean([e_rmse_1,e_rmse_2,e_rmse_3]) #meV/atom
f_rmse = np.mean([f_rmse_1,f_rmse_2,f_rmse_3]) #meV/Angstrom
e_threshold = 2*e_rmse/1000 #eV/atom
f_threshold = 2*f_rmse/1000 #eV/angstrom/atom

#setting up the models for the MACE calculator
path = 'model_Fe_Si_B_260311/freeze_training/'
models = ['model_Fe_Si_B_260311/freeze_training/matpes_nofe8b4_freeze_6_0.0001_1000_10_rnd_e/model_rnd_e_matpes_nofe8b4_freeze_6_lr0.0001_1000_10.model',
               'model_Fe_Si_B_260311/freeze_training/matpes_nofe8b4_freeze_6_0.0001_1000_10_rnd_e_345/model_rnd_e_matpes_nofe8b4_freeze_6_lr0.0001_1000_10_345.model',
               'model_Fe_Si_B_260311/freeze_training/matpes_nofe8b4_freeze_6_0.0001_1000_10_rnd_e_567/model_rnd_e_matpes_nofe8b4_freeze_6_lr0.0001_1000_10_567.model']
mace_calc = MACECalculator(model_paths=models, device='cuda')


##########################################
#   MD CALCULATION
##########################################
for file_str in glob.glob('config_gen/third_batch/*.xyz'):
    file_str = file_str.replace('\\', '/')
    structure_name = os.path.basename(file_str).replace('.xyz','')
    folder_path = f'MD_res/third_batch/{structure_name}'
    vasp_folder = f'{folder_path}/vasp_inputs'

    os.makedirs(folder_path, exist_ok=True)
    os.makedirs(vasp_folder, exist_ok=True)

    structures = read(file_str, ':')

    # Define your range boundaries
    t_start = 300
    t_final = 3000
    total_md_steps = 3500

    md_data = []

    for structure_idx, atoms in enumerate(structures):
        init_config = atoms.copy()
        init_config.calc = mace_calc 
        n_atoms = len(init_config)

        #initialize molecular dynamics engine
        #np.random.seed(701+structure_idx) 
        MaxwellBoltzmannDistribution(init_config, temperature_K=t_start) # Instantly starts at 300K
        Stationary(init_config) 
        ZeroRotation(init_config)

        #initialize the langevin engine
        traj_filename = f'{folder_path}/{structure_name}_{structure_idx+1}_traj.xyz'

        # Clear the file if it already exists from a previous run
        if os.path.exists(traj_filename):
            os.remove(traj_filename)

        # Initialize the thermostat at 300 K initially
        timestep_fs = 0.5*units.fs
        dyn = Langevin(init_config, timestep=timestep_fs, temperature_K=t_start, friction=0.05/units.fs)

        def update_temp():
            current_step = dyn.get_number_of_steps()
            t_current = t_start + (t_final - t_start)*(current_step/total_md_steps)
            dyn.set_temperature(temperature_K=t_current)
            #actual temperature
            actual_temp = dyn.atoms.get_temperature()
            print(f'step {current_step} | Target temp {t_current:1f} | Real temp {actual_temp:1f}')
        
        def step_generation():
            #to include the temperature:
            current_step = dyn.get_number_of_steps()
            t_current = t_start + (t_final - t_start)*(current_step/total_md_steps)

            #calculos para la energia
            mean_toten = dyn.atoms.calc.results['energy']
            tot_energies = dyn.atoms.calc.results['energies']
            #tot_energies = dyn.atoms.calc.results('energies') esto no funciona
            energy_atom = tot_energies/n_atoms 
            energy_atom_std = np.std(energy_atom) 
            #tot_energy_var = dyn.atoms.calc.results['energy_var'] 

            #calculos para las fuerzas
            forces = dyn.atoms.calc.results['forces_comm']
            #forces = dyn.atoms.calc.results('forces_comm') esto no funciona
            forces_std = np.std(forces, axis=0) 
            atom_force_mag_std = np.linalg.norm(forces_std, axis=1) 
            max_force_std = np.max(atom_force_mag_std)
            
            #evaluar los valores que estan por encima de los limites de error:
            if (energy_atom_std > e_threshold) or (max_force_std > f_threshold):
                current_step_num = dyn.get_number_of_steps()
                frame_label = f'{structure_name}_{structure_idx+1}_step_{current_step_num}'
                dyn.atoms.write(f'{vasp_folder}/POSCAR_{frame_label}', format='vasp')
            
            #saving the complete data set 
            md_data.append({'structure_idx':structure_idx+1, 
            'step':dyn.get_number_of_steps(), 
            'time_fs':dyn.get_number_of_steps()*timestep_fs, 
            'target_temp': t_current,
            'temperature':dyn.atoms.get_temperature(),
            'mean_totenergy':mean_toten,
            'mace_e_1_atom':energy_atom[0], 
            'mace_e_2_atom':energy_atom[1], 
            'mace_e_3_atom':energy_atom[2], 
            'energy_std':energy_atom_std,
            #'forces_eV_angs': forces,
            'mace1_f_eV': forces[0],
            'mace2_f_eV': forces[1],
            'mace3_f_eV': forces[2],
            'forces_std':forces_std,
            'atom_force_mag_std':atom_force_mag_std,
            'max_force_std': max_force_std})

            #to save every interval
            dyn.atoms.info['md_step'] = dyn.get_number_of_steps()
            dyn.atoms.info['temperature'] = dyn.atoms.get_temperature()
            dyn.atoms.info['mean_mace_energy_eV'] = mean_toten
            dyn.atoms.info['mace_e1_eV'] = tot_energies[0]
            dyn.atoms.info['mace_e2_eV'] = tot_energies[1]
            dyn.atoms.info['mace_e3_eV'] = tot_energies[2]

            dyn.atoms.write(traj_filename, append=True, write_results=False)

        dyn.attach(update_temp, interval=1)
        dyn.attach(step_generation, interval=70)
        dyn.run(total_md_steps)

    df_md = pd.DataFrame(md_data)
    df_md.to_csv(f'{folder_path}/{structure_name}_md.csv', index=False)