import pickle
import subprocess
from pathlib import Path
import sys

import numpy as np
import scipy.interpolate
from matplotlib import patheffects as pe
from matplotlib import pyplot as plt
from matplotlib import ticker
sys.path.append("/home/gsinenko/Soft/MolPal")
from scripts.experiment import Experiment  

colors = ["darkgreen", "darkblue", "darkred", "darkorange", "red", "magenta", "purple", "pink", "gray", "brown", "black"]


def save_pickle(pickle_path, data_base):
    with open(pickle_path, "wb") as file:
        pickle.dump(data_base, file)


def load_pickle(pickle_path):
    with open(pickle_path, "rb") as file:
        data = pickle.load(file)
        return data


def get_random_rows(df, n):
    """
    Get n random rows from a DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame to sample from
    n : int
        Number of random rows to select

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing n randomly selected rows
    """
    return df.sample(n=n, random_state=42)


def run_molpal_single(
    model,
    acquisition,
    output_dir,
    smiles_path,
    init_size=0.025,
    batch_size=0.0075,
    budget=0.1,
    top_k=0.1,
    window_size=10,
    delta=0.00000000001,
    max_iters=15,
    objective_config="input_oracle_D2R.ini",
    test_batch_size=None,
    minimize=False
):
    """
    Run a single MolPAL experiment with specified parameters.

    Parameters:
    -----------
    model : str
        Model type ('rf' or 'nn')
    acquisition : str
        Acquisition function ('greedy' or 'ucb')
    output_dir : str
        Output directory for results
    smiles_path : str
        Path to SMILES file
    init_size : float
        Initial size as fraction of library
    batch_size : float
        Batch size as fraction of library
    budget : float
        Total budget as fraction of library
    top_k : float
        Top-k fraction for evaluation
    window_size : int
        Window size for evaluation
    delta : float
        Delta parameter for convergence
    max_iters : int
        Maximum iterations
    objective_config : str
        Path to objective configuration file

    Returns:
    --------
    subprocess.CompletedProcess
        Result of the subprocess run
    """
    cmd = [
        "molpal",
        "run",
        "--output-dir",
        output_dir,
        "--write-intermediate",
        "--write-final",
        "--retrain-from-scratch",
        "--library",
        smiles_path,
        "--metric",
        acquisition,
        "--init-size",
        str(init_size),
        "--batch-size",
        str(batch_size),
        "--model",
        model,
        "--objective",
        "lookup",
        "--objective-config",
        objective_config,
        "--top-k",
        str(top_k),
        "--window-size",
        str(window_size),
        "--delta",
        str(delta),
        "--max-iters",
        str(max_iters),
        "--budget",
        str(budget),
    ]
    if test_batch_size is not None:
        cmd.extend(["--test-batch-size", str(test_batch_size)])

    # Add confidence method for neural network with UCB
    if (model == "nn" or model == "mpn") and acquisition == "ucb":
        cmd.extend(["--conf-method", "dropout"])
    
    if minimize:
        cmd.extend(["--minimize"])

    print(" ".join(cmd))
    print(f"Running {output_dir}")

    # Run with output capture
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Check if command was successful
    if result.returncode == 0:
        print("Command succeeded!")
    else:
        print(f"Command failed with return code {result.returncode}")
        print(f"Error: {result.stderr}")

    return result


def run_multiple_molpal_experiments(
    model_list,
    acquisition_list,
    number_of_ablations,
    smiles_path,
    output_folder="output/TYK2_replicas",
    init_size=0.025,
    batch_size=0.0075,
    budget=0.1,
    top_k=0.1,
    window_size=10,
    delta=0.000000001,
    max_iters=15,
    objective_config="input_oracle_D2R.ini",
    test_batch_size=None,
    minimize=False
):
    """
    Run multiple MolPAL experiments with different models, acquisition functions, and ablation studies.

    Parameters:
    -----------
    model_list : list
        List of model types ('rf' or 'nn')
    acquisition_list : list
        List of acquisition functions ('greedy' or 'ucb')
    number_of_ablations : int
        Number of ablation runs per model/acquisition combination
    smiles_path : str
        Path to SMILES file
    output_folder : str
        Base output directory for all experiments
    init_size : float
        Initial size as fraction of library
    batch_size : float
        Batch size as fraction of library
    budget : float
        Total budget as fraction of library
    top_k : float
        Top-k fraction for evaluation
    window_size : int
        Window size for evaluation
    delta : float
        Delta parameter for convergence
    max_iters : int
        Maximum iterations
    objective_config : str
        Path to objective configuration file

    Returns:
    --------
    tuple
        (output_folders, out_texts) - lists of output directories and stdout texts
    """
    output_folders = []
    out_texts = []

    for model in model_list:
        for acquisition in acquisition_list:
            for i in range(number_of_ablations):
                current_out = f"{output_folder}/{model}_{acquisition}_abl{i}"
                output_folders.append(current_out)

                # Use the existing function from great_functions.py
                result = run_molpal_single(
                    model=model,
                    acquisition=acquisition,
                    output_dir=current_out,
                    smiles_path=smiles_path,
                    init_size=init_size,
                    batch_size=batch_size,
                    budget=budget,
                    top_k=top_k,
                    window_size=window_size,
                    delta=delta,
                    max_iters=max_iters,
                    objective_config=objective_config,
                    test_batch_size=test_batch_size,
                    minimize=minimize
                )

                # Check if command was successful
                if result.returncode == 0:
                    print(f"Command succeeded for {current_out}!")
                    out_texts.append(result.stdout)
                else:
                    print(f"Command failed for {current_out}!")
                    print(f"Error: {result.stderr}")
                    out_texts.append("")  # Add empty string to maintain list alignment

    return output_folders, out_texts


def get_true_dict_df(df, minimize=False):
    """
    Get a dictionary of true scores from a DataFrame.
    Now works for maximization problem.

    Parameters:
    -----------
    df : pandas.DataFrame
        The DataFrame to extract true scores from
    """
    if minimize:
        return dict(zip(df["SMILES"], -df["affinity"]))
    else:
        return dict(zip(df["SMILES"], df["affinity"]))


from matplotlib.axes import Axes


def plot_reward(ax, x, y, yerr, color="darkgreen", ls="-", alpha=1, label=None):
    """
    Plot reward values with error bars on the given axes.

    Parameters:
        ax: matplotlib axes object to plot on
        x: x-coordinates (typically number of molecules explored)
        y: y-coordinates (typically reward values)
        yerr: error values for y
        color: line and marker color
        ls: line style
        alpha: transparency value
        label: text label for the plot legend
    """
    ax.errorbar(x, y, yerr, fmt="o", ls=ls, color=color, mec="k", mew=2, capsize=5, capthick=2, alpha=alpha, label=label)


def annotate_ax(ax: Axes, x, y):
    ax.annotate(
        f"{y:0.3f}", xy=(x, y), xytext=(-60, -15), textcoords="offset points", fontsize=12, arrowprops=dict(arrowstyle="->")
    )


def plot_mean_with_std(ax, x, mean, std, color="darkgreen", alpha=0.1, label=None):
    """
    Plot mean values with a shaded area representing standard deviation.

    Parameters:
        ax: matplotlib axes object to plot on
        x: x-coordinates (typically number of molecules explored)
        mean: mean values to plot
        std: standard deviation values for shading
        color: color for the line and shaded area
        alpha: transparency value for the shaded area
        label: text label for the plot legend

    Returns:
        tuple: (line, fill) matplotlib objects for the plot
    """
    line = ax.plot(x, mean, color=color, label=label, linewidth=2)[0]
    fill = ax.fill_between(x, mean - std, mean + std, color=color, alpha=alpha, label=f"{label} ± std" if label else None)
    return line, fill


def plot_results(model_list, aquisition_list, number_of_ablations, output_folder, dataset_top_k):
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    types = [f"{model}_{aquisition}" for model in model_list for aquisition in aquisition_list]
    color_dict = dict(zip(types, colors))

    for aquisition in aquisition_list:
        for model in model_list:
            rs = []
            for i in range(number_of_ablations):
                out_path = Path(f"{output_folder}/{model}_{aquisition}_abl{i}")
                label = f"{model}_{aquisition}"
                e = Experiment(out_path)
                r = [e.calculate_reward(i, dataset_top_k, True)[2] for i in range(e.num_iters)]
                rs.append(r)
            R = np.array(rs)
            line, fill = plot_mean_with_std(
                ax, e.num_acquired, R.mean(0), R.std(0), label=f"{model}_{aquisition}", color=color_dict[label]
            )

    ax.legend()
    return fig, ax
