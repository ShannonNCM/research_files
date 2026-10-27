##   Import libraries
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

##  Funciones que uso para poder extraer los percentiles para los calculos en VASP

def select_frames(cvs_file):
    res_df = pd.read_csv(cvs_file)
    e_threshold = res_df['energy_std'].quantile(0.95)
    f_threshold = res_df['max_force_std'].quantile(0.95)
    candidates = res_df[(res_df['energy_std']> e_threshold) | (res_df['max_force_std']> f_threshold)]#.sort_values(['energy_std','max_force_std'], ascending=False)
    #candidates.sort_values(['energy_std','max_force_std'], ascending=False)
    #first_five = candidates.head(5)
    return candidates

#para seleccionar los frames y convertir a vasp
def extract_vasp(df, trajectory_file, batch, struct_name):
    for idx, step in df[['structure_idx', 'step']].itertuples(index=False):
        traj_file_str = f'MD_res/{batch}_batch/{struct_name}/{struct_name}_{idx}_traj.xyz'
        vasp_struct_folder = f'MD_res/{batch}_batch/{struct_name}/vasp_check'
        os.makedirs(vasp_struct_folder, exist_ok=True)
        
        #este seria el ciclo para buscar el archivo traj
        for file_str in glob.glob(trajectory_file):
            if file_str == traj_file_str:
                frames = read(file_str, ':')

                for atoms in frames:
                    if atoms.info.get('md_step') == step:
                        symbols = atoms.get_chemical_symbols()
                        order = sorted(range(len(symbols)), key = lambda i: ['Fe', 'B', 'Si'].index(symbols[i]))
                        atoms = atoms[order]
                        atoms.write(f'{vasp_struct_folder}/POSCAR_{struct_name}_{idx}_{step}', format='vasp')


##  ______________________________________________________________________________________________________________
##  Funciones que use para poder revisar el comportamiento de la temperatura a la hora de hacer los calculos de MD

def temp_plot(df, idx, title):
    plt.scatter(df['step'], df['target_temp'])
    plt.scatter(df.loc[df['structure_idx']==idx, 'step'], df.loc[df['structure_idx']==idx, 'temperature'])
    plt.xlabel('step')
    plt.ylabel('temperature')
    plt.title(title)

def difference1(df,i):
    df['temp_diff'] = df['temperature']-df['target_temp']
    traj_summary = df.groupby('structure_idx')['temp_diff'].agg(
        Fluctiuation_SD='std',
        Max_spike = lambda x: x.abs().max()).reset_index()
    traj_summary['md_idx'] = i
    return traj_summary