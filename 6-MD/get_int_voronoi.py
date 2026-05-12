#!/usr/bin/env python
# (c) Paolo De Angelis inspired by Francesco Mambretti & Axel Tosello Gardini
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
import copy
import ase
from ase import Atoms
from tqdm.auto import tqdm
from itertools import product
from ase.io import read,write
from ase import geometry
from ase.visualize import view
from ase.io.lammpsrun import read_lammps_dump_text, lammps_data_to_ase_atoms
from io import StringIO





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
    
class VoronoiCalculator:
    def __init__(self, atoms_centers: Atoms, cutoff: float, n_ngl_update:int=5, threshold=1e-3):
        """
        Initialize the cached neighbor list calculator.

        Parameters:
          atoms_centers  : ASE Atoms objects (center Voronoi)
          cutoff         : float, the cutoff radius
          n_ngl_update   : int, update the neighbor list every n_ngl_update calls.
          threshold      : float, threshold for voronoi calculation
        """
        # Save the two systems and cutoff.
        self.atoms_centers = atoms_centers.copy()
        self.map_center_li, self.atoms_centers_li = self.get_atoms_Li(self.atoms_centers)
        self.atoms = None
        self.atoms_li = None
        self.map_li = None
        self.cutoff = cutoff
        self.cell = self.atoms_centers.cell
        self.n_ngl_update = n_ngl_update
        self.threshold = threshold

        # Combine the two systems.
        self.combined_li = None
        self.nc = len(atoms_centers)
        self.nc_li = len(self.atoms_centers_li)

        # Initialize the cached neighbor list to None and a call counter.
        self._cached_nl = None  # This will store the tuple (i_list, j_list, d_list)
        self._call_count = 0
        
    def get_atoms_Li(self, atoms:Atoms):
        map_li = np.where(np.array(atoms.get_chemical_symbols()) == 'Li')[0]
        chem_sym = np.array(atoms.get_chemical_symbols()) 
        pos = atoms.get_positions()
        cell = atoms.cell
        return map_li, Atoms(symbols=chem_sym[map_li], positions=pos[map_li, :], cell=cell, pbc=True)  
    
    def _update_atoms(self, atoms:Atoms):
        self.atoms = atoms.copy()
        self.map_li, self.atoms_li = self.get_atoms_Li(self.atoms)
        
    def compute_distances(self, atoms):
        """
        Compute distances between atoms in system1 and system2 below the cutoff.
        The neighbor list is updated only every n_ngl_update calls.
        Parameters:
          atoms  : ASE Atoms objects from trjctr
          
        Returns:
          A list of tuples: [((i, j), distance), ...], where i indexes atoms1
          and j indexes atoms2.
        """
        self._update_atoms(atoms)

        distances = geometry.get_distances(self.atoms_centers_li.positions,self.atoms_li.positions,cell=self.cell,pbc=True)[1]
        distances[distances>self.cutoff] = np.nan
        # self._call_count += 1
        return distances
    
    def _denominator(self, distances,lambda_):
        """ Computes the denominator for the Voronoi tessellation.
        Inputs:
            - distances = numpy array NxM; Li_center-Li distances
            - lambda_ = scalar; sharpness regulator of tessellation
        Returns:
            - sums = numpy array Mx1; donimator of switching function
        """
        # sums = np.zeros([np.shape(distances)[1]])
        # for i in range(np.shape(sums)[0]):
        #     sums[i] = np.sum(np.exp(-lambda_ * distances.T[i]))
        
        return np.nansum(np.exp(-lambda_ * distances), axis=0)
    
    def _create_matrix_d1(self, distances,lambda_):
        den = self._denominator(distances,lambda_)
        # matrix = np.zeros([np.shape(distances)[0],np.shape(distances)[1]])
        # for j in range(np.shape(distances)[1]):
        #     for i in range(np.shape(distances)[0]):
        #         matrix[i][j] = np.exp(-lambda_ * distances[i][j])/den[j]
        den_m = den.repeat(len(self.atoms_centers_li)).reshape((len(self.atoms_li), len(self.atoms_centers_li))).T
        matrix = np.exp(-lambda_ * distances) / den_m
        matrix = np.where(np.abs(matrix) < self.threshold, 0, matrix)
        return matrix
    
    def find_int(self, atoms:Atoms, lambda_=50.):
        """
        Found the interstitial atoms with Voronoi CV
        Parameters:
          atoms  : ASE Atoms objects from trj
          lambda_: float, CV parameters
          
        Returns:
          List of interstitial atoms
        """
        dist = self.compute_distances(atoms)
        voronoi_cv = self._create_matrix_d1(dist, lambda_)
        i_int = np.where(np.sum(voronoi_cv > 0.0, axis=0)> 1.1)[0]
        return self.map_li[i_int]

def iread_dumb_to_ase(filename, **kwargs):
    """Read XYZ file and return atom names and coordinates

    Args:
        filename:  Name of xyz data file

    Returns:
        atom_names: Element symbols of all the atoms
        coords: Cartesian coordinates for every frame.
    """
    line_stored = []
    with open(filename, 'r') as f:
        for line in f:
            if "ITEM: TIMESTEP" in line and len(line_stored) > 0:
                # print("".join(line_stored))
                fake_file = StringIO("".join(line_stored))
                frame = read_lammps_dump_text(fake_file, **kwargs)
                line_stored = []
                yield frame
            line_stored.append(line)  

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
parser.add_argument("-f", "--files", action="store", type=list[Path], help='LAMMPS dump files', nargs='+', required=True)
# parser.add_argument("-b", "--bound", action="store", type=list[float], help='2D mesh bounds (xmin, xmax, ymin, ymax)', nargs=4, required=True)
# parser.add_argument("-r", "--mesh-res", action="store", type=list[float], help='2D mesh resolution (Nx, Ny)', nargs=2, required=True)
# parser.add_argument("-c", "--coordinates", action="store", type=list[str], help='Name of the coordinates to sample', nargs='+', required=True)
# parser.add_argument("-s", "--sigmas", action="store", type=list[float], help="Gaussian KDE sigmas ('bandwidth', (sx, sy))", nargs=2, required=False, default=[0.025, 0.025])
parser.add_argument("-o", "--output-dir", action="store", type=Path, help='Output directory', required=True)
parser.add_argument("-r", "--reference", action="store", type=Path, help='Reference bulk system directory', required=False, default=Path('/media/paolo/DATA6/PAOLO/work/NN_ForceField/6-MD/_init_conf/LiF_conventional_relaxed_5x5x5.cif'))
parser.add_argument("-b", "--buffer-flush", action="store", type=int, help='Buffer flush frequency', required=False, default=100)
# parser.add_argument("-sf", "--save-freq", action="store", type=int, help="Saving freq", required=False, default=10000)
# parser.add_argument("-fs", "--force-symmetry", action='store_true', help='Force PDF symmetry', required=False)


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
    out_dir = args.output_dir
    reference = args.reference
    buffer_flush = args.buffer_flush
    return in_files, out_dir, reference, buffer_flush


LAMBDA = 10.
R_CUT = 6.
THRESHOLD = 1e-3

# MAIN
def main():
    in_files, out_dir, reference, buffer_flush = get_arguments()
    logger.info(" INFO ".center(80, "="))
    logger.info("Post-procesing the files:")
    for file in in_files:
        logger.info(f"\t{file}")
    logger.info(f"Reference (bulk) system: {reference}")
    logger.info(f"Result will be saved in: '{out_dir}'")  
     
    # PP
    logger.info(" START ".center(80, "="))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_points = 0
    atoms_reference = read(reference)
    voronoi_calc = VoronoiCalculator(atoms_reference, R_CUT, threshold=THRESHOLD)
    for path_data in tqdm(in_files, desc="Post-processing files"):
        logger.debug(f"Post-processing file: {path_data}")
        dump_file_name = os.path.basename(path_data)
        out_file_name = str(dump_file_name) + '_int_vor.txt'
        out_file_path = out_dir / out_file_name
        prev = None
        if out_file_path.exists():
            logger.warning(f"{out_file_path} already exist, it will be overwrite!")
        file = open(out_file_path, 'w')
        file.write(f"# {os.path.relpath(os.path.abspath(path_data), os.path.dirname(os.path.abspath(out_file_path)))}\n")
        prev = None
        for i, frame_i in tqdm(enumerate(iread_dumb_to_ase(path_data, specorder=["Li", "F"])), desc=f"Reading frames"):
            int_found = voronoi_calc.find_int(frame_i, lambda_=LAMBDA)
            if len(int_found) == 1:
                a_int = int_found[0]
                prev = copy.deepcopy(int_found[0])
            else:
                if len(int_found) == 0:
                    a_int = copy.deepcopy(prev)
                else:
                    if prev in list(int_found):
                        a_int = copy.deepcopy(prev)
                    else:
                        a_int = int_found[0] # choose first (arbitrary)  
                        prev = copy.deepcopy(int_found[0])
            # write
            file.write(f"{a_int:d}\n")
            if i % buffer_flush == 0:
                file.flush()
            # if i > 10:
            #     break
        file.close()
        # break
    # END
    logger.info(" END ".center(80, "=")) 
        
        
    
if __name__ == "__main__":
    main()
