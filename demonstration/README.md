# Demonstration
## I
`great_functions.py` ⏤ a Python file with useful functions, such as running multiple MOLPAL ablations (== replicas) using only Python functions.

`Best10_datasets.ipynb` ⏤ a notebook with a retrospective study where ROC AUC is calculated.
Relevant files for this notebook:
- `input_oracle_TYK2.ini`
- `TYK2_final.csv`

## II
`moldynam.ipynb` ⏤ a notebook with an example of how to run a prospective study using the **`moldynam`** objective and GROMACS MD calculations.

`moldynam_obj.ini` ⏤ an objective configuration file for **`moldynam`**.

**Note**: the intended work of **`moldynam`** objective is as in the following. master_script.sh is placed in the folder, which has subfolders whose names contain the names of all the SMILES of our ligand dataset. In every such folder, there are scripts that will run MD simulations and calculate RMSD of the ligand. In each active learning cycle, the master_script.sh will gather the names of the ligands to be evaluated with an oracle (MD simulations) from the folders_cycle.txt file, and will start corresponding MD simulations. After MD simulations are done, the rmsd scores will be found in each folder in the avg_rmsd.txt files, and used to train the machine learning model. This will be repeated over the next active learning cycles, in the standard MolPAL manner. 

**Note**: In `molpal/objectives/moldynam.py`, in the `forward` method, there could be a bug. Possibly, there are excessive reruns of calculations for SMILES that were already evaluated in previous iterations. Right now, this is not checked or tested.
