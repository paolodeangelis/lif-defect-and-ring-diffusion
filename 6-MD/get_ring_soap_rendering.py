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
from io import FileIO
from ase import Atoms, Atom
from tqdm.auto import tqdm
from itertools import product
from ase.io import read,write
from ase import geometry
from ase.visualize import view
from ase.io.lammpsrun import read_lammps_dump_text, lammps_data_to_ase_atoms
from io import StringIO
import joblib
import sklearn as sk
from pathlib import Path
import csv
from dscribe.descriptors import SOAP
from typing import Iterable, Optional, Sequence
from collections import deque, Counter
from scipy.spatial.distance import cdist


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


# Setting up the SOAP descriptor
soap = SOAP(
    r_cut=6.0,
    sigma=0.3,
    n_max=3,
    l_max=2,
    weighting={"function": "poly", "r0": 4, "m": 2, "c": 1, "d": 1},
    #weighting={"w0":0},
    species=["Li","F"],
    periodic=True,
    #average='inner',
)

def load_model(model_path):
    return joblib.load(model_path)

# compute soap for all atoms in the trajectory
def compute_soap(frame,imax=None):
    return soap.create(frame,centers=[atom.index for atom in frame if atom.symbol == 'Li'])

def get_int_atoms(frame, model):
    symbols = np.array(frame.symbols)
    li_index = np.where(symbols=='Li')[0]
    desc = compute_soap(frame)
    labels = model.predict(desc)
    Li_int = np.where(labels == 1)[0]
    indexs = li_index[Li_int]
    return indexs

def write_coms(file:FileIO, t,n_int, com, ucom, ucom_avg, header=False):
    if header:
        file.write("timestep,n_int,cx,cy,cz,cx_u,cy_u,cz_u,cx_ua,cy_ua,cz_ua\n")
    file.write(f"{t:14d},{n_int:2d},{com[0]:14.8e},{com[1]:14.8e},{com[2]:14.8e},{ucom[0]:14.8e},{ucom[1]:14.8e},{ucom[2]:14.8e},{ucom_avg[0]:14.8e},{ucom_avg[1]:14.8e},{ucom_avg[2]:14.8e}\n")
    
def write_inertia(file:FileIO, t, I,header=False):
    if header:
        file.write("timestep,I_xx,I_xy,I_xz,I_yx,I_yy,I_yz,I_zx,I_zy,I_zz\n")
    file.write(f"{t:14d},"+",".join([f"{Ii:+14.8e}" for Ii in I.reshape(9)]) + "\n")
    
def write_dist(file, t, d,header=False):
    if header:
        file.write("timestep,d_m,d_s,d_min,d_max\n")
    file.write(f"{t:14d},{np.mean(d):14.8e},{np.std(d):14.8e},{np.min(d):14.8e},{np.max(d):14.8e}\n")
    
class InterstitialCOMTracker:
    def __init__(self, k: int, cell):
        self.k = int(k)
        self.cell = np.asarray(cell, float)
        if self.cell.shape == (3, 3):
            self.cell_invT = np.linalg.inv(self.cell).T        # Cartesian → fractional
        if cell.shape == (3,): # Orthorhombic
            self.cell_center = cell / 2.0
        elif cell.shape == (3, 3):  # Triclinic
            self.cell_center = 0.5 * (cell[0] + cell[1] + cell[2])

        # trajectory state ------------------------------------------------
        self._prev_frame: Optional[Atoms] = None        # fractional coords of prev frame
        self._frame: Optional[Atoms] = None   # cartesian coords, current frame
        self._ur: Optional[np.ndarray] = None
        self._com: Optional[np.ndarray] = None
        self._ucom: Optional[np.ndarray] = None
        self._ucom_avg: Optional[np.ndarray] = None
        self._inertia_tensor: Optional[np.ndarray] = None
        self._dist: Optional[np.ndarray] = None

        # sliding-window buffers -----------------------------------------
        # self._ucom_fifo: deque[np.ndarray] = deque(maxlen=k)
        self._com_fifo: deque[np.ndarray] = deque(maxlen=k)
        self._ucom_fifo: deque[np.ndarray] = deque(maxlen=k)
        self._idx_fifo: deque[set[int]] = deque(maxlen=k)
        
    def update_frame(self, frame: Atoms, idx: Iterable[int]):
        if self._frame:
            self._prev_frame = self._frame.copy() 
        self._frame = frame.copy()
        self._frame.set_positions(frame.positions - self.cell_center) # centering [-1/2, 1/2]
        self._idx_fifo.append(idx)
        

    def _wrap_vector_pbc(self, r:np.ndarray)-> np.ndarray:
        # print("u: ", r)
        if self.cell.shape == (3,):  # Orthorhombic
            wr = r - self.cell * np.round(r / self.cell)
        elif self.cell.shape == (3, 3):  # Triclinic
            frac = np.linalg.solve(self.cell.T, r.T)   # Cartesian → fractional
            frac -= np.round(frac)               # Wrap into (–½, ½]
            wr =  np.dot(frac, self.cell)                  # Back to Cartesian
        else:
            raise ValueError("`box` must be a length-3 array or 3×3 matrix.")
        # print("round: ", np.round(r / self.cell))
        # print("w: ", wr)
        return wr
        
    # def _compute_com(self, idxs:np.ndarray):
    #     mass = self._frame.get_masses()[idxs]
    #     r = self._ur[idxs,:]
    #     com = (mass[:, None] * r).sum(axis=0) / mass.sum()
    #     return com
    
    def _compute_com(self, r:np.ndarray, masses:np.ndarray):
        com = (masses[:, None] * r).sum(axis=0) / masses.sum()
        return com    
    
    def _update_ucom_fifo(self):
        com_new = self._com
        if len(self._com_fifo) > 0:
            com_old = self._com_fifo[-1]
            dcom_simple = com_new - com_old
            dcom = self._wrap_vector_pbc(dcom_simple)
            if np.max(np.abs(dcom-dcom_simple)) > 1e-7:
                logger.debug(f"COM displacement vector {dcom} is bigger that half box, maybe it crossed the box")
            ucom = self._ucom_fifo[-1] + dcom
        else:
            ucom = com_new
        self._ucom_fifo.append(ucom)
        self._com_fifo.append(self._wrap_vector_pbc(com_new))
        
    def get_coms(self):
        idxs = self._idx_fifo[-1]
        # print("COMP PBC POS")
        if len(self._com_fifo) > 0:
            r = self._frame.positions[idxs,:]
            dr = r - self._com_fifo[-1][None,:]
            dr = self._wrap_vector_pbc(dr)
            ur = self._com_fifo[-1][None,:] + dr
        else:
            r = self._frame.positions[idxs,:]   
            dr = r - r[0,:][None,:]
            dr = self._wrap_vector_pbc(dr)
            ur = r[0,:][None,:] + dr
        # print("INT")
        # print("r: ", r)
        # print("ur: ", ur)
        self._ur = self._frame.positions.copy()
        self._ur[idxs,:] = ur
        # print("COMP COM")
        masses = self._frame.get_masses()[idxs]
        r = self._ur[idxs,:]
        self._com = self._compute_com(r, masses)
        # print("com: ", self._com)
        # print("COMP COM UNWRAP")
        self._update_ucom_fifo()
        self._com = self._com_fifo[-1]
        self._ucom = self._ucom_fifo[-1]
        self._ucom_avg = np.mean(self._ucom_fifo, axis=0)
        return self._com, self._ucom, self._ucom_avg
        # 
        # r_com = self._com 
        # d = cdist(r_com[None, :], self._ur[idxs,:])
        # print(d)

    def get_inertia_tensor(self):
        idxs = self._idx_fifo[-1]
        masses = self._frame.get_masses()[idxs]
        r = self._ur[idxs,:]
        r_com = self._com
        r0 = r - r_com            # shift to COM
        r0 = self._wrap_vector_pbc(r0)
        self._dist = np.sqrt(np.square(r0).sum(axis=1))

        # build inertia tensor
        self._inertia_tensor = np.zeros((3,3))
        for ri, mi in zip(r0, masses):
            self._inertia_tensor += mi * (np.dot(ri,ri)*np.eye(3) - np.outer(ri,ri))
        return self._inertia_tensor, self._dist 
        
        
# Argument parser
parser = argparse.ArgumentParser(
    prog='PAIRS cv',
    description='Compute Li pairs atoms collective variables',
)
parser.add_argument("-f", "--files", action="store", type=list[Path], help='LAMMPS dump files', nargs='+', required=True)
parser.add_argument("-m", "--model", action="store", type=Path, help='Scikit Model', nargs=1, required=True)
parser.add_argument("-k", "--window", action="store", type=int, help='Moving avg. window', nargs=1, required=False, default=1)
parser.add_argument("-b", "--buffer-flush", action="store", type=int, help='Buffer flush frequency', required=False, default=1000)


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
    model = args.model
    model =  convert_argpars(model, str)[0]
    k = args.window
    k =  convert_argpars(k, int)[0]
    bflush = args.buffer_flush
    return in_files, model, k, bflush        

n_max = 100000

# MAIN
def main():
    i_tot = 0
    in_files, model, k, bflush = get_arguments()
    logger.info(" INFO ".center(80, "="))
    logger.info("Post-procesing the files:")
    for file in in_files:
        logger.info(f"\t{file}")
    logger.info(f"Classifier model: {model}")
    # Load model
    model = load_model(model)
    logger.info(f"\t Loaded: {model}")
    logger.info(f"Avg. window: {k}")
    logger.info(f"Buffer flush frequency: {bflush}")
    # PP
    logger.info(" START ".center(80, "="))
    for nfile, trj_path in enumerate(in_files):
        logger.info(f"-- [{nfile+1}/{len(in_files)}] ".ljust(80, "-"))
        logger.info(f"Post-processing {trj_path}")
        trj_name = os.path.basename(trj_path)
        out_folder = Path(os.path.dirname(trj_path)) / "pp_ring_rend"
        logger.info(f"Output folder {out_folder}")
        # TODO: MAKE DIR
        out_folder.mkdir(parents=True,exist_ok=True)
        file_coms = open(out_folder/f"ring_coms_{trj_name}.csv", "w")
        file_inertia = open(out_folder/f"ring_inertia_raw_{trj_name}.csv", "w")
        file_dist = open(out_folder/f"ring_diameter_{trj_name}.csv", "w")
        file_ids = open(out_folder/f"id_ring_diameter_{trj_name}.csv", "w")
        id_old = [1000, 1001]
        for i, frame in tqdm(enumerate(iread_dumb_to_ase(trj_path, specorder=["Li", "F"])), desc='Reading DUMP'):
            timestep = frame.info['timestep']
            id_int = get_int_atoms(frame, model)
            if len(id_int) < 1:
                logger.warning(f"NO INT FOUND: using previous indexs {id_old}")
                id_int = copy.copy(id_old)
            else:
                id_old = copy.copy(id_int)
            if i == 0:
                traker = InterstitialCOMTracker(k, frame.cell.lengths())

            text = ", ".join([f"{id_}" for id_ in id_int])
            text = text + ", " +", ".join(["-1"]*max([0, 20-len(id_int)]))
            file_ids.write(text+"\n")
            traker.update_frame(frame, id_int)
            com, ucom, ucom_avg = traker.get_coms()
            inertia_tensor, dist = traker.get_inertia_tensor()
            # saving
            write_coms(file_coms, timestep, len(id_int), com, ucom, ucom_avg, header=i == 0)
            write_inertia(file_inertia,timestep,inertia_tensor, header=i == 0)
            write_dist(file_dist,timestep,dist, header=i == 0)
            if i % bflush == 0:
                file_coms.flush()
                file_inertia.flush()
                file_dist.flush()
                file_ids.flush()
            if i_tot > n_max:
                break
            i_tot += 1
        file_coms.close()
        file_inertia.close()
        file_dist.close()
        if i_tot > n_max:
            break        
    # END
    logger.info(" END ".center(80, "=")) 
    

if __name__ == "__main__":
    main()
        
