#!/usr/bin/env python
# (c) Paolo De Angelis inspired by Francesco Mambretti
# 21/02/2024 version


import os, sys, shutil, warnings, glob
import time
import datetime
import pandas as pd
import numpy as np
import argparse
import logging
import random
import shutil
from tqdm.auto import tqdm
from itertools import product


# from ase import Atoms, Atom
# from ase.io import write, read
# from ase.calculators.espresso import Espresso
# from ase.calculators.calculator import CalculationFailed
# from typing import Tuple
# from subprocess import check_call, call
from pathlib import Path

# =============== LOGGER ===============

# ANSI escape sequences for colored output
class Colors:
    GREEN = "\033[32m"
    BLUE = "\033[34m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    RESET = "\033[0m"
    NONE = "\033[0m"

# Create a custom formatter for different log levels
class CustomFormatter(logging.Formatter):
    INFO_FORMAT = f"{Colors.NONE}[%(asctime)s][INFO]   \t %(message)s{Colors.RESET}"
    DEBUG_FORMAT = f"{Colors.BLUE}[%(asctime)s][DEBUG]\t %(message)s{Colors.RESET} {Colors.GREEN}(in %(filename)s:%(lineno)d){Colors.RESET}"
    WARNING_FORMAT = f"{Colors.YELLOW}[%(asctime)s][WARNING]\t %(message)s{Colors.RESET} {Colors.GREEN}(in %(filename)s:%(lineno)d){Colors.RESET}"
    ERROR_FORMAT = f"{Colors.RED}[%(asctime)s][ERROR]\t %(levelname)s - %(message)s{Colors.RESET} {Colors.GREEN}(in %(filename)s:%(lineno)d){Colors.RESET}"

    def format(self, record):
        if record.levelno == logging.INFO:
            self._style._fmt = self.INFO_FORMAT
        elif record.levelno == logging.DEBUG:
            self._style._fmt = self.DEBUG_FORMAT
        elif record.levelno == logging.WARNING:
            self._style._fmt = self.WARNING_FORMAT
        elif record.levelno == logging.ERROR:
            self._style._fmt = self.ERROR_FORMAT
        return super().format(record)

# Create and configure the logger
logger = logging.getLogger("custom_logger")
logger.setLevel(logging.DEBUG)

# Create console handler and set level to INFO
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)


# Create custom formatter and set it for the console handler
custom_formatter = CustomFormatter()
console_handler.setFormatter(custom_formatter)

# Add the console handler to the logger
logger.addHandler(console_handler)

# Argument parser
parser = argparse.ArgumentParser(
    prog='LAMMPS folder setup',
    description='Setup multiple folder of a simulation',
)
parser.add_argument("-f", "--files", action="store", type=list[Path], help='LAMMP position print files', nargs='+', required=True)
parser.add_argument("-b", "--bound", action="store", type=list[float], help='2D mesh bounds (xmin, xmax, ymin, ymax)', nargs=4, required=True)
parser.add_argument("-r", "--mesh-res", action="store", type=list[float], help='2D mesh resolution (Nx, Ny)', nargs=2, required=True)
parser.add_argument("-c", "--coordinates", action="store", type=list[str], help='Name of the coordinates to sample', nargs='+', required=True)
parser.add_argument("-s", "--sigmas", action="store", type=list[float], help="Gaussian KDE sigmas ('bandwidth', (sx, sy))", nargs=2, required=False, default=[0.025, 0.025])
parser.add_argument("-o", "--output", action="store", type=Path, help='Output numpy binary files', required=True)
parser.add_argument("-sf", "--save-freq", action="store", type=int, help="Saving freq", required=False, default=10000)
parser.add_argument("-fs", "--force-symmetry", action='store_true', help='Force PDF symmetry', required=False)



# parser.add_argument("-r", "--root-dir", action="store", type=Path, help='Root simulation path', default='.')
# parser.add_argument("-g", "--goemetry-data", action="store", type=Path, help='LAMMPS geometry data file', required=True)
# parser.add_argument("-Ts", "--Tstart", action="store", type=float, help='Starting temperature', required=True)
# parser.add_argument("-Te", "--Tend", action="store", type=float, help='Ending temperature (included)', required=True)
# parser.add_argument("-Ti", "--Tinterval", action="store", type=float, help='Temperature interval', required=False)
# parser.add_argument("-Tn", "--N-temp", action="store", type=int, help='Number of temperatures', required=False)
# parser.add_argument("-Nr", "--N-restart", action="store", type=int, help='Number of max restarts', required=False, default=50)
# parser.add_argument("-b", "--biassed", action='store_true', help='Configure PLUMED input file also', required=False)


def convert_argpars(arg_pars, vartype):
    if isinstance(arg_pars[0], list):
        arg_pars = [vartype(''.join(chars)) for chars in arg_pars]
    else:
        arg_pars = [vartype(arg) for arg in arg_pars]
    return arg_pars

def get_arguments():
    args = parser.parse_args()
    in_files = args.files
    in_files = convert_argpars(in_files, str)
    bound = args.bound
    bound = convert_argpars(bound, float)
    mesh_res = args.mesh_res
    mesh_res = convert_argpars(mesh_res, int)
    coord = args.coordinates
    coord = convert_argpars(coord, str)
    sigmas = args.sigmas
    sigmas = convert_argpars(sigmas, float)
    out_path = args.output
    n_save = args.save_freq
    symmetry = args.force_symmetry
    return in_files, bound, mesh_res, coord, sigmas, out_path, n_save, symmetry


def create_mesh(xmin, xmax, ymin, ymax, nx, ny):
    """
    Create a meshgrid spanning [xmin, xmax] x [ymin, ymax]
    with nx points along x, and ny points along y.
    Returns X, Y which can be used for evaluating 2D functions.
    """
    x = np.linspace(xmin, xmax, nx)
    y = np.linspace(ymin, ymax, ny)
    X, Y = np.meshgrid(x, y, indexing='xy')
    return X, Y

def gaussian_2d(X, Y, mean, sigma):
    """
    Compute a 2D Gaussian distribution over the grid (X, Y).
    
    Parameters
    ----------
    X, Y : 2D numpy arrays (same shape)
        The meshgrid coordinates.
    mean : tuple (mx, my)
        Mean (center) of the 2D Gaussian.
    sigma : tuple (sigma_x, sigma_y)
        Standard deviation for the (isotropic) Gaussian.
        
    Returns
    -------
    gauss : 2D numpy array (same shape as X and Y)
        The computed 2D Gaussian evaluated at each (x, y).
    """
    mx, my = mean
    sx, sy = sigma
    dx = X - mx
    dy = Y - my
    
    # 2D Gaussian formula (isotropic)
    # (1 / (2πσ^2)) * exp( - (dx^2 + dy^2) / (2σ^2) )
    exponent = dx**2/(2*sx**2) + dy**2/(2*sy**2) 
    normalization = 1.0 / (2.0 * np.pi * sx*sy)
    gauss = normalization * np.exp(-exponent)
    
    return gauss


def split_dataframe(df, test_size=0.2, random_state=None):
    """
    Randomly split a DataFrame into train and test sets.
    
    Parameters:
    - df: Input DataFrame
    - test_size: Proportion of data to use for testing (default 0.2)
    - random_state: Seed for reproducibility (optional)
    
    Returns:
    - train_df: Training DataFrame
    - test_df: Testing DataFrame
    """
    # Set random seed if provided
    if random_state is not None:
        np.random.seed(random_state)
    
    # Create a random mask for splitting
    n = len(df)
    n_train = int(n*(1 - test_size))
    index = np.arange(n)
    np.random.shuffle(index)
    
    # Split DataFrame
    train_df = df.iloc[index[:n_train], :].reset_index(drop=True)
    test_df = df.iloc[index[n_train:], :].reset_index(drop=True)
    
    return train_df, test_df


def save_pdf(X,Y,P, path):
    np.save(path, np.stack((X,Y,P), axis=-1))



# MAIN
def main():
    logger.info(" INFO ".center(80, "="))
    in_files, bound, mesh_res, coord, sigmas, out_path, n_save, symmetry = get_arguments()
    logger.info("Post-procesing the files:")
    for file in in_files:
        logger.info(f"\t{file}")
    out_path_c =  Path(".".join(str(out_path).split(".")[:-1]) + "_com.npy")
    logger.info(f"Mesh bounds (xmin, xmax, ymin, ymax): {bound}")
    logger.info(f"Mesh resolution (Nx, Ny): {mesh_res}")  
    logger.info(f"Coordinate to sample: {coord}")  
    logger.info(f"Gaussian KDE sigmas (sx, sy): {sigmas}")  
    logger.info(f"Result will be saved in: '{out_path}'")  
    logger.info(f"Result (com) will be saved in: '{out_path}'")
    logger.info(f"Saving frequency: {n_save}")  
    # PP
    logger.info(" INFO ".center(80, "="))
    X, Y = create_mesh(*bound, *mesh_res)
    P = np.zeros(X.shape,dtype='float64') 
    P_C = np.zeros(X.shape,dtype='float64') 
    logger.debug(f"Mesh shape: {X.shape}")
    n_points = 0
    n_points_c = 0
    for path_data in tqdm(in_files, desc="Post-processing files"):
        logger.debug(f"Post-processing file: {path_data}")
        coord_data_ = pd.read_csv(path_data, sep='\s+') 
        for i in tqdm(range(len(coord_data_)), desc=f"Adding {len(coord_data_)}"):
            if n_points % n_save == 0:
                print(" "*200, end='\r')
                logger.debug(f"Saving [{n_points // n_save:>5d}] in {out_path}")
                save_pdf(X, Y, P, out_path)
                logger.debug(f"Saving [{n_points // n_save:>5d}] COM in {out_path_c}")
                save_pdf(X, Y, P_C, out_path_c)
            mean = (coord_data_.at[i, coord[0]], coord_data_.at[i, coord[1]])
            com = coord_data_.iloc[i, 1:].values.reshape((5,3)).mean(axis=0)
            sigma = (sigmas[0], sigmas[1])
            Pi = gaussian_2d(X, Y, mean, sigma)
            P = (P*n_points + Pi)/(n_points+1)
            mean_c = (com[0], com[1])
            Pi_c = gaussian_2d(X, Y, mean_c, sigma)
            P_C = (P_C*n_points_c + Pi_c)/(n_points_c+1)
            n_points += 1
            n_points_c += 1
            if symmetry:
                if len(coord) > 3:
                    logger.error(f"Too many coordinates {coord}")
                    continue
                for ci, cj in product(np.arange(len(coord)), np.arange(len(coord))):
                    if ci == cj:
                        continue
                    if ci == 0 and cj == 1:
                        continue
                    mean = (coord_data_.at[i, coord[ci]], coord_data_.at[i, coord[cj]])
                    Pi = gaussian_2d(X, Y, mean, sigma)
                    P = (P*n_points + Pi)/(n_points+1)
                    n_points += 1
                mean_c = (com[1], com[0])
                Pi_c = gaussian_2d(X, Y, mean_c, sigma)
                P_C = (P_C*n_points + Pi_c)/(n_points+1)
                n_points_c += 1
                mean_c = (com[1], com[2])
                Pi_c = gaussian_2d(X, Y, mean_c, sigma)
                P_C = (P_C*n_points + Pi_c)/(n_points+1)
                n_points_c += 1
                mean_c = (com[2], com[1])
                Pi_c = gaussian_2d(X, Y, mean_c, sigma)
                P_C = (P_C*n_points + Pi_c)/(n_points+1)
                n_points_c += 1
                mean_c = (com[0], com[2])
                Pi_c = gaussian_2d(X, Y, mean_c, sigma)
                P_C = (P_C*n_points + Pi_c)/(n_points+1)
                n_points_c += 1
                mean_c = (com[2], com[0])
                Pi_c = gaussian_2d(X, Y, mean_c, sigma)
                P_C = (P_C*n_points + Pi_c)/(n_points+1)
                n_points_c += 1
                    
                
    # END
    logger.debug(f"Saving final in {out_path}")
    save_pdf(X, Y, P, out_path)
    logger.debug(f"Saving final in {out_path_c}")
    save_pdf(X, Y, P_C, out_path_c)
    logger.info(" END ".center(80, "=")) 
        
        
    
if __name__ == "__main__":
    main()
