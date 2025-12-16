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

**Note**: the intended work of **`moldynam`** objective is as in the following. master_script.sh is placed in the folder, which has subfolders which in the name contain the names of all the SMILES of our ligand dataset. In every of such folder, there are 

**Note**: In `molpal/objectives/moldynam.py`, in the `forward` method, there could be a bug. Possibly, there are excessive reruns of calculations for SMILES that were already evaluated in previous iterations. Right now, this is not checked or tested.
