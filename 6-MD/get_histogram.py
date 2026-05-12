#!/usr/bin/env python

import os, sys
from ase.io import read
from ase import Atom
import numpy as np
import glob
from pathlib import Path
from typing import Generator, Tuple, List
from tqdm import tqdm
import logging
import multiprocessing as mp
from ase.io.lammpsrun import read_lammps_dump_text
from io import StringIO
import argparse
import pandas as pd


OUTDIR = 'postp'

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
logger.setLevel(logging.INFO)

# Create console handler and set level to INFO
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)


# Create custom formatter and set it for the console handler
custom_formatter = CustomFormatter()
console_handler.setFormatter(custom_formatter)

# Add the console handler to the logger
logger.addHandler(console_handler)



# ============ FUNCTIONS ============
def makedir(path: str, verbose: int = 1):
    """Make a folder function.

    Args:
        path (str): directory path.
        verbose (int, optional): loudness controller:
            -  0: print errors
            -  1: print errors and warnings
            -  2: print errors, warnings and info
            -  3: print errors, warnings, info and debugger messages.
            Defaults to 1.
    """
    path_split = path.split(os.sep)
    for i in range(len(path_split)):
        path_ = os.sep.join(path_split[: i + 1])
        if path_ == "":
            continue
        if not os.path.isdir(path_):
            os.mkdir(path_)
            if verbose >= 2:
                print(f"Folder {path_} maked")
        else:
            if verbose >= 1 and i + 1 == len(path):
                print(f"Folder {path_} already exist")

def get_fractional_coord(r, cell):
    return np.linalg.solve(cell.T, np.asarray(r).T).T 

def get_real_coord(r_fc, cell):
    return np.dot(cell, r_fc.T).T

def get_constant_step_bins(cell, h):
    if isinstance(h, float):
        h = np.ones(3)*h
    cell_length = np.linalg.norm(cell, axis=1)
    n_bins = np.round(cell_length/h).astype(int)
    edge_real = [np.linspace(0, cell_length[i], n_bins[i]+1) for i in range(3)]
    edge_fractional = [edge_real[i]/cell_length[i] for i in range(3)]
    center_real = [ (edge_real[i][1:] + edge_real[i][:-1])/2 for i in range(3)]
    center_fractional = [center_real[i]/cell_length[i] for i in range(3)]
    h_new_real = [edge_real[i][1] - edge_real[i][0] for i in range(3)]
    return h_new_real, edge_real, edge_fractional, center_real, center_fractional

def get_orthogonal_mesh(x,y,z):
    X, Y, Z = np.meshgrid(x,y,z, indexing='ij')
    mesh = np.stack((X, Y, Z), axis=-1)
    return X, Y, Z, mesh

def update_mean(mean_1: float, x_n_2: float, n_2: int) -> float:
    """Update mean value

    Args:
        mean_1 (float): n_1 mean value
        x_n_2 (float): n_2 new sample
        n_2 (int): number of sample

    Returns:
        float: mean_2
    """
    return mean_1*(n_2-1)/n_2 + x_n_2/n_2


def update_mean_rms(mean_1: float, rms_1: float, x_n_2: float, n_2: float) -> Tuple[float, float]:
    """Updating the mean and RMS with the 
    Welford's method for computing variance

    Args:
        mean_1 (float): n_1 mean value
        rms_1 (float): n_1 root mean square value
        x_n_2 (float): n_2 new sample
        n_2 (float): number of sample

    Returns:
        Tuple(float, float): mean_2, rms_2
    """
    mean_2 = update_mean(mean_1, x_n_2, n_2)
    sts_1 = rms_1**2
    if n_2 > 1:
        sts_2 = ((n_2-2)*sts_1 + (x_n_2 - mean_2)*(x_n_2 - mean_1)) / (n_2 - 1)
    else:
        sts_2 = np.zeros(mean_2.shape)
    return mean_2, np.sqrt(sts_2)

def get_normal_base(base):
    norm = np.linalg.norm(base, axis=1)
    return base/norm


def get_linear_map(V, W):
    nx,ny,nz,d = V.shape
    V_flat = V.copy().reshape(nx*ny*nz, d)
    nx,ny,nz,d = W.shape
    W_flat = W.copy().reshape(nx*ny*nz, d)
    return np.linalg.lstsq(W_flat, V_flat, rcond=None)[0].T

def get_lammps_info(path):
    dt, dump_step, T, geom_file = [None]*4
    with open(path, "r") as file_:
        for line in file_:
            if "variable" in line and "DUMP_FREQ" in line:
                dump_step = float(line.split()[3])
            elif "variable" in line and "TEMP" in line:
                T = float(line.split()[3])
            elif "variable" in line and "TIMESTEP" in line:
                dt = float(line.split()[3])
            elif "read_data" in line :
                line = line.strip()
                line = line.strip('"')
                geom_file = line.split()[1]
                geom_file = os.path.join(
                    os.path.dirname(path), geom_file
                )
    return dt, dump_step, T, geom_file


def chunkify(file_path: str, comments: str = "#") -> Generator[Tuple[float, int, int], None, None]:
    """
    Generator function to read and yield chunks of data from a file.

    Args:
        file_path (str): Path to the file to be chunkified.
        comments (str, optional): Character indicating comment lines. Defaults to "#".
        time_index (int, optional): Index of the time value in line split. Defaults to 0.
        chunk_length_index (int, optional): Index of the chunk length value in line split. Defaults to 1.

    Yields:
        tuple: A tuple containing time, chunk start, and chunk length.
    """
    file_size = os.path.getsize(file_path)
    
    with open(file_path, 'r') as file_obj:
        chunk_start = file_obj.tell()
        i_chunk = 0
        while True:
            # n_read = 0
            # # read first line
            # line = file_obj.readline()
            # if line.startswith(comments):
            #     logger.debug(f"Skipped comment line ({line.strip()})")
            #     chunk_start = file_obj.tell()
            #     continue
            # if "ITEM: TIMESTEP" in line:
            while True:
                chunk_end = file_obj.tell()
                line = file_obj.readline()
                if "ITEM: TIMESTEP" in line:
                    if i_chunk != 0:
                        yield chunk_start, chunk_end - chunk_start
                        chunk_start  = chunk_end
                    i_chunk += 1
                if chunk_end >= file_size:
                    yield chunk_start, chunk_end - chunk_start
                    logger.debug(f"End of File (exit L2)")
                    break
            if chunk_end >= file_size:
                logger.debug(f"End of File (exit L1)")
                break
            chunk_start = chunk_end
            
def read_chunk(file_path: str, chunk_start: int, chunk_size: int) -> List[str]:
    """
    Read a chunk of lines from a file.

    Args:
        file_path (str): Path to the file to read from.
        chunk_start (int): Starting position of the chunk in the file.
        chunk_size (int): Size of the chunk to read.

    Returns:
        List[str]: List of lines read from the chunk.
    """
    with open(file_path, 'r') as file_obj:
        file_obj.seek(chunk_start)
        return file_obj.read(chunk_size)
    

def get_frame_chunk(file_path: str, chunk_start: int, chunk_size: int, specorder:list):
    frame_str = read_chunk(file_path, chunk_start, chunk_size) 
    return read_lammps_dump_text(StringIO(frame_str), specorder=specorder)


def iread_frame_chunks(file_path: str, chunks_start: list, chunks_size: list, specorder:list):
    for chunk_start, chunk_size in zip(chunks_start, chunks_size):
        yield get_frame_chunk(file_path, chunk_start, chunk_size, specorder)
    

def warmup(file_path: str, description: str ='Warm-up'):
    """
    Perform warm-up process to preallocate arrays for chunk data.

    Args:
        file_path (str): Path to the file to be warmed up.
        comments (str, optional): Character indicating comment lines. 
            Defaults to "#".
        time_index (int, optional): Index of the time value in line split. 
            Defaults to 0.
        chunk_length_index (int, optional): Index of the chunk length value in 
            line split. Defaults to 1.
        description (str, optional): Description for tqdm progress bar. 
            Defaults to 'Warm-up'.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Tuple containing arrays of 
            time steps, chunk starts, and chunk sizes.
    """
    file_end = os.path.getsize(file_path)
    logger.debug(f"{file_path} size: {file_end} B")
    chunk_end = 0
    if description:
        bar_format = '\t{desc:<21.20}{percentage:3.1f}%|{bar:40}{r_bar}'
    else:
        bar_format = '\t{percentage:3.1f}%|{bar:30}{r_bar}'
    chunks_start = []
    chunks_size = []
    with tqdm(total=file_end, unit = 'B', unit_scale = True, bar_format=bar_format, desc=description,
              disable=bool(logger.handlers[0].level < logging.INFO), leave=False) as pbar_w:
        for i, (chunk_start, chunk_size) in enumerate(chunkify(file_path)):
            chunks_start.append(chunk_start)
            chunks_size.append(chunk_size)
            file_read = (chunk_start + chunk_size) - chunk_end
            chunk_end = chunk_start + chunk_size
            pbar_w.update(file_read)
            if logger.handlers[0].level == logging.DEBUG and i % 10 == 0:
                print(" "*100, end="")                
                print(f"\r{Colors.BLUE} reading... {chunk_end/file_end*100:>10.3f} % {Colors.RESET}", end="")    
    return chunks_start, chunks_size


# def get_histogram(file_path, chunks_start, chunks_size, cell, bins_edge, specorder):
#     h_mean = np.zeros([len(b)-1 for b in bins_edge]).astype('float')
#     h_rms = np.zeros([len(b)-1 for b in bins_edge]).astype('float')

#     for i, frame in enumerate(iread_frame_chunks(file_path, chunks_start, chunks_size, specorder)):
#         r = frame.get_positions()
#         an = frame.get_atomic_numbers()
#         r_Li = r[an == 3]
#         fc =  get_fractional_coord(r_Li, cell) % 1
#         h, _ = np.histogramdd(fc, bins = (bins_edge[0], bins_edge[1], bins_edge[2]))
#         h_mean, h_rms = update_mean_rms(h_mean, h_rms, h.astype('float'), i+1)
#     return h_mean, h_rms 

def get_histogram(file_path, chunks_start, chunks_size, cell, bins_edge, specorder):
    h_mean = np.zeros([len(b)-1 for b in bins_edge]).astype('float')
    h_rms = np.zeros([len(b)-1 for b in bins_edge]).astype('float')

    for i, frame in enumerate(iread_frame_chunks(file_path, chunks_start, chunks_size)):
        r = frame.get_positions()
        an = frame.get_atomic_numbers()
        r_Li = r[an == 3]
        fc =  get_fractional_coord(r_Li, cell) % 1
        h, _ = np.histogramdd(fc, bins = (bins_edge[0], bins_edge[1], bins_edge[2]))
        h_mean, h_rms = update_mean_rms(h_mean, h_rms, h.astype('float'), i+1)
    return h_mean, h_rms 

def get_histogram_with_bar(file_path, chunks_start, chunks_size, cell, bins_edge, specorder):
    h_mean = np.zeros([len(b)-1 for b in bins_edge]).astype('float')
    h_rms = np.zeros([len(b)-1 for b in bins_edge]).astype('float')
    bar_format = '\t{desc:<21.20}{percentage:3.1f}%|{bar:40}{r_bar}'
    N_frame = len(chunks_size)
    with tqdm(total=N_frame, unit_scale = True, bar_format=bar_format, desc='[collecting]', disable=bool(logger.handlers[0].level < logging.INFO)) as pbar:
        for i, frame in enumerate(iread_frame_chunks(file_path, chunks_start, chunks_size, specorder)):
            r = frame.get_positions()
            an = frame.get_atomic_numbers()
            r_Li = r[an == 3]
            fc =  get_fractional_coord(r_Li, cell) % 1
            h, _ = np.histogramdd(fc, bins = (bins_edge[0], bins_edge[1], bins_edge[2]))
            h_mean, h_rms = update_mean_rms(h_mean, h_rms, h.astype('float'), i+1)
            pbar.update(1)
    return h_mean, h_rms 


def save_metadata(outdir, meta_data, unitcell):
    metada_path = os.path.join(outdir, 'meta_data.json')
    logger.debug(f"Saving metadata to {metada_path}")
    pd.DataFrame(meta_data, index=[0]).to_json(metada_path)
    # unit call
    cell_path = os.path.join(outdir, 'unit_cell.npy')
    logger.debug(f"Saving unit cell to {cell_path}")
    np.save(cell_path, unitcell.cell.array)    


def save_data_3D(outdir, mesh_real, h_mean, h_rms, dV):
    # mesh 3D
    mesh_mean_path = os.path.join(outdir, 'mesh_abc.npy')
    logger.debug(f"Saving 3D mesh to {mesh_mean_path}")
    np.save(mesh_mean_path, mesh_real)
    # histogram 3D
    h_mean_path = os.path.join(outdir, 'hist_mean_abc.npy')
    logger.debug(f"Saving 3D histogram (mean) to {h_mean_path}")
    np.save(h_mean_path, h_mean)
    h_rms_path = os.path.join(outdir, 'hist_rms_abc.npy')
    logger.debug(f"Saving 3D histogram (rms) to {h_rms_path}")
    np.save(h_rms_path, h_rms)
    # probability density function 3D
    pdf_mean_path = os.path.join(outdir, 'pdf_mean_abc.npy')
    logger.debug(f"Saving 3D PDF (mean) to {pdf_mean_path}")
    np.save(pdf_mean_path, h_mean / (h_mean.sum() * dV) )
    pdf_rms_path = os.path.join(outdir, 'pdf_rms_abc.npy')
    logger.debug(f"Saving 3D PDF (rms) to {pdf_rms_path}")
    np.save(pdf_rms_path, h_rms / (h_mean.sum() * dV))
    

def save_data_2D(outdir, mesh_ab_real, h_ab_mean, h_ab_rms, dS_ab):
    mesh_mean_ab_path = os.path.join(outdir, 'mesh_ab.npy')
    logger.debug(f"Saving 2D mesh to {mesh_mean_ab_path}")
    np.save(mesh_mean_ab_path, mesh_ab_real)
    # histogram 2D
    h_mean_ab_path = os.path.join(outdir, 'hist_mean_ab.npy')
    logger.debug(f"Saving 2D histogram (mean) to {h_mean_ab_path}")
    np.save(h_mean_ab_path, h_ab_mean)
    h_rms_ab_path = os.path.join(outdir, 'hist_rms_ab.npy')
    logger.debug(f"Saving 2D histogram (rms) to {h_rms_ab_path}")
    np.save(h_rms_ab_path, h_ab_rms)
    # probability density function 2D
    pdf_mean_ab_path = os.path.join(outdir, 'pdf_mean_ab.npy')
    logger.debug(f"Saving 2D PDF (mean) to {pdf_mean_ab_path}")
    np.save(pdf_mean_ab_path, h_ab_mean / (h_ab_mean.sum() * dS_ab) )
    pdf_rms_path = os.path.join(outdir, 'pdf_rms_ab.npy')
    logger.debug(f"Saving 2D PDF (rms) to {pdf_rms_path}")
    np.save(pdf_rms_path, h_ab_rms / (h_ab_mean.sum() * dS_ab))

# def list_of_strings(arg):
#     "Custom argparser type for list"
#     return arg.split(',')


# =============== MAIN ===============
# Argument parser
def main():
    parser = argparse.ArgumentParser(
        prog='Histogram calculation',
    )
    parser.add_argument(
        "-i", "--input", action="store", type=str, 
        help='path to the LAMMPS input file', default='input.lammps'
        )
    parser.add_argument(
        "-t", "--trajectory-dump-files", action="store", type=str, 
        help='path to output trajectory (DUMP file)', nargs='*'
        )
    parser.add_argument(
        "-d", "--discretization-size", action='store',
        help='discretization step size (A)', default=0.05, type=float
        )
    parser.add_argument(
        "-uc", "--unit-cell", action="store", type=str, 
        help='path to the unit cell file', required=False
        )
    parser.add_argument(
        "-sc", "--supercell-size", action="store", type=int, 
        help='supercell size described by 3 integer numbers equal to the number of repetition per direction', 
        required=False, nargs=3
        )
    parser.add_argument(
        "-lsc", "--lammps-specorder", action="store", type=str, 
        help='ordered list of atom-type to convert the atom within LAMMPS (integer starting from 1) into element', 
        required=False,  default=['Li', 'F'], nargs='*'
        )
    parser.add_argument(
        "-o", "--output-folder", action="store", type=str, 
        help='output folder', default='pp_hist'
        )
    parser.add_argument(
        "-sf", "--saving-frequency", action="store", type=int, 
        help='saving frequency', default=1000
        )

    logger.info(" START ".center(100, "="))
    args = parser.parse_args()
    input_file_path = args.input
    trj_file_paths = args.trajectory_dump_files
    discretization = args.discretization_size
    unit_cell_file_path = args.unit_cell
    supercell_size = args.supercell_size
    specorder = args.lammps_specorder
    output_folder = args.output_folder
    saving_frequency = args.saving_frequency

    # print arguments (debug)
    logger.debug("Arguments:")
    logger.debug("\t--input:".ljust(28)+f"{input_file_path}")
    logger.debug("\t--output-folder:".ljust(28)+f"{output_folder}")
    logger.debug("\t--trajectory-dump-files:".ljust(28)+f"{trj_file_paths}")
    logger.debug("\t--discretization-size:".ljust(28)+f"{discretization}")
    logger.debug("\t--unit-cell:".ljust(28)+f"{unit_cell_file_path}")
    logger.debug("\t--supercell-size:".ljust(28)+f"{supercell_size}")
    logger.debug("\t--specorder:".ljust(28)+f"{specorder}")
    logger.debug("\t--saving-frequency:".ljust(28)+f"{saving_frequency}")

    # maing out folder
    OUTDIR = Path(output_folder)
    OUTDIR.mkdir(exist_ok=True, parents=True)
    logger.debug(f"Making output folder: {OUTDIR}")

    meta_data = {}
    # Reading input file
    logger.debug("Read LAMMPS input file")
    dt, dump_step, T, geom_file = get_lammps_info(input_file_path)
    logger.debug("\tSimulation settings:")
    logger.debug(f"\t\tgeom:         {geom_file}")
    logger.debug(f"\t\tdt:            {dt}")
    logger.debug(f"\t\ttemperature:   {T}")
    logger.debug(f"\t\tdump frequency:{dump_step}")

    meta_data["dt"] = dt
    meta_data["dump_step"] = dump_step
    meta_data["T"] = T
    meta_data["geom"] = geom_file
    
    # Converting specorder into Z_of_type
    logger.debug(f"Converting specorder into Z_of_type:")
    Z_of_type = {}
    for i, spe in enumerate(specorder):
        Z_of_type[i+1] = Atom(spe).number
    logger.debug(f"\tZ_of_type:{Z_of_type}")

    # Reading unit cell file
    if unit_cell_file_path is None and supercell_size is None:
        logger.error("At least one between --unit-cell and --supercell-size have to be defined")
        raise AttributeError("At least one between --unit-cell and --supercell-size have to be defined")
    elif unit_cell_file_path:
        logger.debug("Read unit cell file")
        unitcell = read(unit_cell_file_path)
        cell = unitcell.cell     
    elif supercell_size:
        unitcell = read(geom_file, format="lammps-data", units='metal', Z_of_type=Z_of_type, style='atomic')
        cell = unitcell.cell
        cell[0] = cell[0] / supercell_size[0]
        cell[1] = cell[1] / supercell_size[1]
        cell[2] = cell[2] / supercell_size[2]
        unitcell.set_cell(cell=cell)

    logger.info(f"Unit cell size {unitcell.cell.cellpar}")
    logger.info(f"cell tensor = [{unitcell.cell[0]}")
    logger.info(f"               {unitcell.cell[1]}")
    logger.info(f"               {unitcell.cell[2]}]")

    # Discratization
    discretization, edge_real, edge_fractional, center_real, center_fractional = get_constant_step_bins(unitcell.cell, discretization)
    base = get_normal_base(unitcell.cell)
    discretization_cell = np.dot(discretization*np.eye(3), base)
    dV = np.linalg.det(discretization_cell)
    dS_ab = np.linalg.norm(np.cross(discretization_cell[0], discretization_cell[1]))

    logger.info(f"New discretization size {discretization}")
    logger.info(f"Numbers of bins in each direction :{[len(edge_real[i]) for i in range(3)]}")

    _, _, _, mesh_fractional = get_orthogonal_mesh(center_fractional[0], center_fractional[1], center_fractional[2])
    nx, ny, nz, d = mesh_fractional.shape
    mesh_real = get_real_coord(mesh_fractional.reshape(nx*ny*nz, d), unitcell.cell).reshape(nx, ny, nz, d)
    logger.info(f"Mesh shape: {[nx, ny, nz, d]}")
    mesh_ab_real = mesh_real[:,:,0, :2]

    # Reading trajectory dump files
    # trj_file_paths = glob.glob(trj_file_path)
    bar_format = '\t{desc:<21.20}{percentage:3.1f}%|{bar:40}{r_bar}'
    N_files = len(trj_file_paths)
    # h_mean_all = np.zeros([len(b)-1 for b in edge_fractional]).astype('float')
    # h_var_all = np.zeros([len(b)-1 for b in edge_fractional]).astype('float')
    meta_data["frames"] = 0
    n_frame_read = 0
    with tqdm(total=N_files, unit_scale = True, bar_format=bar_format, desc='PP files', disable=bool(logger.handlers[0].level < logging.INFO)) as pbar:
        bins_edge = edge_fractional
        h_mean = np.zeros([len(b)-1 for b in bins_edge]).astype('float64')
        h_rms = np.zeros([len(b)-1 for b in bins_edge]).astype('float64')    
        for file_path in trj_file_paths:
            logger.debug(f"Reading {os.path.basename(file_path)}")
            chunks_start, chunks_size = warmup(file_path)
            # meta_data["frames"] += len(chunks_size)
            meta_data["frames"] = n_frame_read
            # h_mean, h_rms = get_histogram_with_bar(file_path, chunks_start, chunks_size, unitcell.cell, edge_fractional)
            bar_format_2 = '\t{desc:<21.20}{percentage:3.1f}%|{bar:40}{r_bar}'
            N_frame = len(chunks_size)
            logger.info(f"Total frames in {file_path}: {N_frame}")            
            with tqdm(total=N_frame, unit_scale = True, bar_format=bar_format_2, desc='[collecting]', disable=bool(logger.handlers[0].level < logging.INFO)) as pbar2:
                with tqdm(total=N_frame, unit_scale = True, bar_format=bar_format_2, desc='[saved]', disable=bool(logger.handlers[0].level < logging.INFO)) as pbar3:
                    for i, frame in enumerate(iread_frame_chunks(file_path, chunks_start, chunks_size, specorder)):
                        frame_uc = frame.copy()
                        frame_uc.set_cell(unitcell.cell)
                        frame_uc.wrap()
                        r = frame_uc.get_positions()
                        an = frame_uc.get_atomic_numbers()
                        r_Li = r[an == 3]
                        fc =  get_fractional_coord(r_Li, unitcell.cell) % 1.0
                        h, _ = np.histogramdd(fc, bins = (bins_edge[0], bins_edge[1], bins_edge[2]), density=False)
                        h_mean, h_rms = update_mean_rms(h_mean, h_rms, h.astype('float64'), n_frame_read+1)
                        pbar2.update(1)
                        n_frame_read += 1
                        if n_frame_read % saving_frequency == 0 :
                            logger.debug(f">>>>> SAVING up to frame {n_frame_read}")
                            h_ab_mean = np.sum(h_mean, axis=2)
                            h_ab_rms = np.sqrt(np.sum(h_rms.copy()**2, axis=2))                    
                            save_metadata(OUTDIR, meta_data, unitcell)
                            save_data_3D(OUTDIR, mesh_real, h_mean, h_rms, dV)
                            save_data_2D(OUTDIR, mesh_ab_real, h_ab_mean, h_ab_rms, dS_ab)
                            pbar3.update(saving_frequency)
            # h_mean_all += h_mean
            # h_var_all += np.power(h_rms, 2)
            pbar.update(1)

    # Ending
    # h_mean = h_mean_all / N_files
    # del h_mean_all
    # h_rms = np.sqrt(h_var_all / N_files)
    # del h_var_all

    # h_ab_mean = np.sum(h_mean, axis=2)
    # h_ab_rms = np.sqrt(np.sum(h_rms.copy()**2, axis=2))

    # # save to file
    # makedir(OUTDIR)
    # metdata


    # mesh 2D


    h_ab_mean = np.sum(h_mean, axis=2)
    h_ab_rms = np.sqrt(np.sum(h_rms.copy()**2, axis=2))                    
    save_metadata(OUTDIR, meta_data, unitcell)
    save_data_3D(OUTDIR, mesh_real, h_mean, h_rms, dV)
    save_data_2D(OUTDIR, mesh_ab_real, h_ab_mean, h_ab_rms, dS_ab)

    logger.info(" END ".center(100, "="))


if __name__ == '__main__':
    main()