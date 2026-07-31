# script usado para poder generar las estructuras iniciales para entrenar modelo MACE
# Modificado para generar un pool de estructuras combinadas en un solo archivo sin cambiar el fortran

# libraries
import subprocess
import sys
import os
import time
import ase.io  # Importamos ase para unir las estructuras en memoria

#   Function to run script command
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

#   Input file name
if len(sys.argv) >= 2:
    fortran_file = sys.argv[1]
else:
    fortran_file = input('Enter fortran file name: ').strip()

if not os.path.exists(fortran_file):
    print("File not found")
    sys.exit(1)

exec_name = os.path.splitext(fortran_file)[0]
structure_name = input('Enter base structure name: ').strip()
#input i value (supercell size)
i_value = input("Enter i value ").strip()
# Preguntar cuántas estructuras quieres generar en total
num_structures = int(input('Number of structures: ').strip())
B_fraction = input('B_fraction ').strip()
Si_fraction = input('Si_fraction ').strip()

#  compiling file (Solo se compila UNA vez al inicio)
run_command(['gfortran', fortran_file, '-o', exec_name])

# Lista vacía donde guardaremos todas las estructuras en memoria
all_structures = []

# --- Bucle para generar múltiples estructuras ---
for idx in range(1, num_structures + 1):
    print(f"\n--- Generating structure {idx} of {num_structures} ---")

    run_command(['./'+exec_name, i_value, B_fraction, Si_fraction])

    # Nombre temporal para el archivo convertido
    temp_filename = f"temp_frame_{idx}.xyz"

    # Convertimos el fort.200 generado en esta iteración a extxyz
    run_command([sys.executable, "-m", "ase", "convert", "-i", "lammps-data", "fort.200", temp_filename])

    # Leemos la estructura usando ASE y la guardamos en nuestra lista
    single_frame = ase.io.read(temp_filename)
    all_structures.append(single_frame)

    # Limpiamos los archivos temporales de esta iteración para no llenar tu carpeta
    if os.path.exists("fort.200"):
        os.remove("fort.200")
    if os.path.exists(temp_filename):
        os.remove(temp_filename)

# --- Paso Final: Guardar todo en UN solo archivo ---
output_master_file = f"{structure_name}_pool.xyz"
ase.io.write(output_master_file, all_structures)

print(f"\n:white_check_mark: Complete! All {len(all_structures)} structures are saved inside: {output_master_file}")