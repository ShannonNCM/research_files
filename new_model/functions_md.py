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
import random
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
#ase libraries
from ase.io import read, write, iread
from ase import Atoms
from mace.calculators import MACECalculator
from tqdm import tqdm
import ast
import ase
from ase.geometry.rdf import get_rdf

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

#para extraer la informacion de vasp y mace y poder compararla
def vasp_mace_comparison(outcar_files, traj_files, cvs_file):
    vasp_res = []
    #lee los outcar
    for file in glob.glob(outcar_files):
        match = re.search(r'OUTCAR\.(.*?)_(\d+)_(\d+)$', file)
        if not match:
            continue
        #if match:
        struct_name, traj_idx, step = match.groups()
        step = int(step)

        atoms = read(file)
        #energy values
        vasp_energy = atoms.get_potential_energy()
        #force
        vasp_forces = atoms.get_forces()
        vasp_forces_meV = atoms.get_forces()*1000
        
        mean_mace_e = None
        mace_e1_eV = None
        mace_e2_eV = None
        mace_e3_eV = None
        num_atoms = None

        #lee las archivos de las trajectories
        for trajectory in glob.glob(traj_files):
            match1 = re.search(r'/([^/]+)/(\1)_(\d+)_traj\.xyz$', trajectory)
            if match1:
                struct_traj = match1.group(1)
                traj_index = match1.group(3)

                if struct_traj == struct_name and traj_index == traj_idx:
                    for atoms in iread(trajectory, ':'):
                        md_step = atoms.info['md_step']
                        
                        if md_step == step:
                            num_atoms = len(atoms)
                            mean_mace_e = atoms.info['mean_mace_energy_eV']
                            mace_e1_eV = atoms.info['mace_e1_eV']
                            mace_e2_eV = atoms.info['mace_e2_eV']
                            mace_e3_eV = atoms.info['mace_e3_eV']
                            traj_step = atoms.info['md_step']
                            #energies per atom
                            vasp_energy_meV_atom = (vasp_energy/num_atoms)*1000
                            mean_mace_e_meV_atom = (mean_mace_e/num_atoms)*1000
                            mace_e1_meV_atom = (mace_e1_eV/num_atoms)*1000
                            mace_e2_meV_atom = (mace_e2_eV/num_atoms)*1000
                            mace_e3_meV_atom = (mace_e3_eV/num_atoms)*1000

        #leer las fuerzas en el cvs
        for cvs in glob.glob(cvs_file):
            match2 = re.search(r'/([^/]+)/[^/]+$', cvs)
            if match2:
                struct_cvs = match2.group(1)
                if struct_cvs == struct_name:
                    cvs_df = pd.read_csv(cvs)
                    #extraigo las fuerzas
                    selected_row = cvs_df[(cvs_df['structure_idx'] == int(traj_idx)) & (cvs_df['step'] == int(step))]
                    #forces_std = selected_row['forces_std'].iloc[0] #esto lo debo cambiar
                    mace1_f_eV = selected_row['mace1_f_eV'].iloc[0]
                    mace2_f_eV = selected_row['mace2_f_eV'].iloc[0]
                    mace3_f_eV = selected_row['mace3_f_eV'].iloc[0]
                    #mace1_f_meV = selected_row['mace1_f_eV'].iloc[0]*1000
                    #mace2_f_meV = selected_row['mace2_f_eV'].iloc[0]*1000
                    #mace3_f_meV = selected_row['mace3_f_eV'].iloc[0]*1000
                    
                    mace1_f_meV = np.fromstring(mace1_f_eV.replace('[', ' ').replace(']', ' '), sep=' ').reshape(-1, 3) * 1000
                    mace2_f_meV = np.fromstring(mace2_f_eV.replace('[', ' ').replace(']', ' '), sep=' ').reshape(-1, 3) * 1000
                    mace3_f_meV = np.fromstring(mace3_f_eV.replace('[', ' ').replace(']', ' '), sep=' ').reshape(-1, 3) * 1000
                    cvs_mdstep = selected_row['step'].iloc[0]

        vasp_res.append({'structure':struct_name, 'idx':traj_idx, 'step':step, 'vasp_energy': vasp_energy, 'mean_mace_e_eV': mean_mace_e, 'mace_e1_eV': mace_e1_eV, 'mace_e2_eV': mace_e2_eV, 'mace_e3_eV': mace_e3_eV, 'vasp_e_meV_atom':vasp_energy_meV_atom, 'mean_mace_e_meV_atom':mean_mace_e_meV_atom, 'mace_e1_meV_atom':mace_e1_meV_atom, 'mace_e2_meV_atom':mace_e2_meV_atom, 'mace_e3_meV_atom':mace_e3_meV_atom, 'vasp_f_atom_eV_ang':vasp_forces, 'vasp_f_atom_meV_ang':vasp_forces_meV, 'mace1_f_eV_ang':mace1_f_eV, 'mace2_f_eV_ang':mace2_f_eV, 'mace3_f_eV_ang':mace3_f_eV, 'mace1_f_meV_ang':mace1_f_meV, 'mace2_f_meV_ang':mace2_f_meV, 'mace3_f_meV_ang':mace3_f_meV, 'cvs_step':cvs_mdstep,'traj_step':traj_step, 'num_atoms': num_atoms})
        
    res_df = pd.DataFrame(vasp_res)
    #res_df['error'] = res_df['vasp_energy']-res_df['mean_mace_e_eV']
        
    return res_df

#funcion auxiliar para poder hacer los calculo de las fuerzas
def forces_rmse(df, vasp_col, mace_col):
    vasp = np.concatenate(df[vasp_col].values).flatten()
    mace = np.concatenate(df[mace_col].values).flatten()
    return np.sqrt(mean_squared_error(vasp, mace))

def vasp_mace_rmse(df):
    #results = []
    mean_mace_rsme = np.sqrt(mean_squared_error(df['vasp_energy'],df['mean_mace_e_eV']))
    mace1_rmse = np.sqrt(mean_squared_error(df['vasp_energy'],df['mace_e1_eV']))
    mace2_rmse = np.sqrt(mean_squared_error(df['vasp_energy'],df['mace_e2_eV']))
    mace3_rmse = np.sqrt(mean_squared_error(df['vasp_energy'],df['mace_e3_eV']))
    mace_mean_atom_rmse = np.sqrt(mean_squared_error(df['vasp_e_meV_atom'],df['mean_mace_e_meV_atom']))
    mace1_rsme_atom = np.sqrt(mean_squared_error(df['vasp_e_meV_atom'],df['mace_e1_meV_atom']))
    mace2_rsme_atom = np.sqrt(mean_squared_error(df['vasp_e_meV_atom'],df['mace_e2_meV_atom']))
    mace3_rsme_atom = np.sqrt(mean_squared_error(df['vasp_e_meV_atom'],df['mace_e3_meV_atom']))

    #rsme de las fuerzas
    mace1_f_rmse_atom = forces_rmse(df, 'vasp_f_atom_meV_ang', 'mace1_f_meV_ang')
    mace2_f_rmse_atom = forces_rmse(df, 'vasp_f_atom_meV_ang', 'mace2_f_meV_ang')
    mace3_f_rmse_atom = forces_rmse(df, 'vasp_f_atom_meV_ang', 'mace3_f_meV_ang')

    res_e = pd.DataFrame({'Model': ['mean_mace', 'mace1', 'mace2', 'mace3'],'rmse_eV': [mean_mace_rsme, mace1_rmse, mace2_rmse, mace3_rmse], 'rmse_meV_atom': [mace_mean_atom_rmse, mace1_rsme_atom, mace2_rsme_atom, mace3_rsme_atom]})
    res_f = pd.DataFrame({'Model': ['mace1', 'mace2', 'mace3'], 'rmse_f_meV/angs': [mace1_f_rmse_atom, mace2_f_rmse_atom, mace3_f_rmse_atom]})

    return res_e, res_f


##  ______________________________________________________________________________________________________________
## FUNCION PARA EXPORTAR LOS DATOS A UN XYZ PARA PONERLOS EN EL TRAINING DATA PARA EL SIGUIENTE STEP DE ACTIVE LEARNING
def write_outcar_xyz(outcar_files, batch):
    for file in glob.glob(outcar_files):
        atoms = read(file, index=-1)
        #guardo las propiedades de referencia que me interesan
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        structure = atoms.get_chemical_formula()
        #se cambia el ase calculator para que pueda usar los valores que guarde
        atoms.calc = None
        #removing all the extra data
        for key in list(atoms.arrays):
            if key not in ['numbers', 'positions']:
                del atoms.arrays[key]

        atoms.info.clear()

        #colocando la info que si necesito
        atoms.arrays['REF_forces'] = forces
        atoms.info['REF_energy'] = energy
        atoms.info['config_type'] = structure
        #escribo el archivo
        write(f'MD_res/{batch}_batch/vasp_res/AL_{batch}_batch.xyz', atoms, append=True, format='extxyz')


def split_data(al_dataset, batch):
    db = read(al_dataset, ':')
    structures = [atoms for atoms in db]
    random.seed(42)
    random.shuffle(structures)
    split1 = int(0.8*len(structures))
    train_db = structures[:split1]
    test_db = structures[split1:]
    write(f'MD_res/{batch}_batch/vasp_res/AL_{batch}_batch_train.xyz', train_db)
    write(f'MD_res/{batch}_batch/vasp_res/AL_{batch}_batch_test.xyz', test_db)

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


## ______________________________________________________________________________________________________________
##  FUNCIONES PARA PODER VER LO DEL RDF Y ESAS COSAS
## ______________________________________________________________________________________________________________

def calc_rdf(traj_files, init_struct, structure):
    intervals = {'300-575 K':(300,575), '1400-1600 K':(1400,1600), '2750-3000 K':(2750,3000)}
    selected_frames = {name:[] for name in intervals}
    #rdf parameters
    r_max = 4.0
    n_bins = 50

    for file in glob.glob(traj_files):
        frames = read(file, index=':')
        for name, (T_min,T_max) in intervals.items():
            selected = [atoms for atoms in frames if T_min <= atoms.info['temperature'] <= T_max]
            selected_frames[name].extend(selected)

    for name, selected in selected_frames.items():
        print(name, len(selected))

    for name, frames_in_interval in selected_frames.items():
        rdf_list = []
        distances = None
        for atoms in frames_in_interval:
            rdf, distances = get_rdf(atoms, rmax=r_max, nbins=n_bins)
            rdf_list.append(rdf)
        rdf_mean = np.mean(rdf_list, axis=0)

        plt.plot(distances, rdf_mean, label=name)

    intial_atoms = read(init_struct)
    rdf_init, init_dist = get_rdf(intial_atoms, rmax=r_max, nbins=n_bins)

    plt.plot(init_dist, rdf_init, label='Original structure', color='violet')
    plt.xlabel(r'$r$ ($\mathrm{\AA}$)')
    plt.ylabel(r'$g(r)$')
    plt.legend()
    plt.title(f'RDF for {structure}')
