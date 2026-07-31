#script usado para poder generar las estructuras iniciales para entrenar modelo MACE

# libraries
import subprocess
import sys
import os
import time
#import functions as f

#   -------- First step - making initial structures -------- 

#   Function to run script command
def run_command(cmd):
    print(f"\nRunning: {' '.join(cmd)}")
    start = time.time() #para ver lo del tiempo
    result = subprocess.run(cmd)
    end = time.time()
    elapsed = end - start
    print(f"finished in {elapsed:.2f} seconds")
    if result.returncode != 0:
        print('Error ocurred. Stopping')
        sys.exit(1)

#   Input file name
if len(sys.argv) >= 2:
    fortran_file = sys.argv[1]
else:
    fortran_file = input('Enter fortran file name: ').strip()

if not os.path.exists(fortran_file):
    print("File not found")
    sys.exit(1)

#total_start = time.time()
#   Input i value
#   # esto se puede editar por si se quiere ingresar otros valores como aaa y el ratio
i_value = input("Enter i value ").strip()
exec_name = os.path.splitext(fortran_file)[0] #para obtener el nombre del archivo
structure_name = input('Enter structure name: ').strip()

#   compiling file
#f.
run_command(['gfortran', fortran_file, '-o', exec_name])

#   run file to generate initial structure
#f.
run_command(['./'+exec_name, i_value])
print("fortran step complete")

#   convert to extxyz
#f.
#run_command([sys.executable, "-m","ase","convert","-i","lammps-data","fort.200",f"{structure_name}.extxyz"])
run_command([sys.executable, "-m","ase","convert","-i","lammps-data","fort.200",f"{structure_name}.xyz"])
print("Convert to xyz complete")
