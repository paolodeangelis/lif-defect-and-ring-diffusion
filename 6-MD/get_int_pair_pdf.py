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
import joblib
from dscribe.descriptors import SOAP, LMBTR
import csv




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
            
def save_config(atoms, i_frame, trj_file, fname):
    atoms.info.update(
        {
            "trj_file":trj_file,
            "frame": i_frame,
        }
    )
    write(fname, atoms, append=True, columns=['symbols', 'positions'])
    
def read_pair(line):
    line_splitted = line.split()
    return int(line_splitted[0]), int(line_splitted[1]), bool(int(line_splitted[2]))

def get_center(ai, aj, frame, reference):
    atomi = frame[ai]
    atomj = frame[aj]
    # print(atomi)
    # print(atomj)
    # r_li_ref = reference.positions[np.where(np.array(reference.get_chemical_symbols()) == 'Li')[0], : ]
    r_ref = reference.positions
    r_a = np.stack([atomi.position, atomj.position])
    distances = ase.geometry.get_distances(r_ref,r_a,cell=reference.cell,pbc=True)[1]
    ghost_center = reference[np.argmin(np.min(distances, axis=1))]
    return ghost_center

def ger_ghost_distances(ai, aj, frame, aghost):
    atomi = frame[ai]
    atomj = frame[aj]
    atoms = Atoms(symbols=["Li", "Li", "H"], positions=np.stack([atomi.position, atomj.position, aghost.position]), cell=frame.cell, pbc=True)
    r_a = np.stack([atomi.position, atomj.position])
    D, d = ase.geometry.get_distances(r_a,aghost.position,cell=frame.cell,pbc=True)
    D = D.reshape(2,3)
    d = d.reshape(2)
    r1 = D[0]
    r2 = D[1]
    atoms_cent = Atoms(symbols=["Li", "Li", "H"], positions=np.stack([r1, r2, [0., 0., 0.]]), cell=frame.cell, pbc=True)
    d1 = d[0]
    d2 = d[1]
    # r12 = atomi.position - atomj.position
    d12 = ase.geometry.get_distances(atomi.position, atomj.position,cell=frame.cell,pbc=True)[1][0, 0]
    return atoms, atoms_cent, d1, d2, d12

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

class DwellTimeAnalyzer:
    """
    A class to perform live (frame-by-frame) dwell-time analysis on a trajectory
    where the collective variable (CV) is binned into intervals. As soon as the
    CV leaves an interval, a dwell event is recorded in a CSV file.
    """
    def __init__(self, bin_edges, dt, csv_filename):
        """
        Parameters
        ----------
        bin_edges : array-like
            Array of bin edges defining the intervals. For example, 21 edges
            for 20 intervals in the range [-2, 2].
        dt : float
            Timestep between frames (units of your trajectory).
        csv_filename : str
            Name/path of the CSV file to write dwell events.
        """
        self.bin_edges = np.asarray(bin_edges)
        self.dt = dt
        self.csv_filename = csv_filename

        # State variables to track the current dwell
        self.current_interval_idx = None
        self.current_interval_start_frame = None
        
        # Open CSV file and write header
        self._file = open(self.csv_filename, mode='w', newline='')
        self._writer = csv.writer(self._file)
        self._writer.writerow(["lower_bound", "upper_bound", "center",
                               "start_frame", "end_frame", "dwell_time", "dwell_time_2"])

    def _find_interval(self, cv_value):
        """
        Find which interval the CV value falls into using np.searchsorted.
        Returns:
          - An integer index of the interval [0, len(bin_edges)-2], or
          - None if the CV is out of the bin_edges range.
        """
        idx = np.searchsorted(self.bin_edges, cv_value, side='right') - 1
        # If idx is outside [0, len(bin_edges)-2], it's out of range
        if idx < 0 or idx >= len(self.bin_edges) - 1:
            return None
        return idx

    def update(self, cv_value, frame_idx):
        """
        Process one frame at a time. If the CV has transitioned
        from the previous interval to a new interval, record the
        ended dwell event and start a new one.

        Parameters
        ----------
        cv_value : float
            The collective variable at the current frame.
        frame_idx : int
            The index of the current frame (e.g., 0-based).
        """
        interval_idx = self._find_interval(cv_value)

        # Check if the interval has changed
        if interval_idx != self.current_interval_idx:
            # If we had an existing interval, it just ended
            if self.current_interval_idx is not None:
                self._write_dwell_event(end_frame=frame_idx)
            
            # Start a new dwell event if we're in a valid interval
            self.current_interval_idx = interval_idx
            self.current_interval_start_frame = frame_idx if interval_idx is not None else None

    def _write_dwell_event(self, end_frame):
        """
        Write the dwell event for the interval that just ended
        (current_interval_idx) to the CSV file. The dwell time
        includes a +dt correction (0.5 dt at entry and exit).
        """
        # Number of frames spent = end_frame - start_frame
        start_frame = self.current_interval_start_frame
        n_frames = end_frame - start_frame  # frames in this interval

        dwell_time = n_frames * self.dt + self.dt*np.random.rand()/2 + self.dt*np.random.rand()/2 # +dt correction
        dwell_time_2 = n_frames * self.dt + self.dt # +dt correction
        
        # Interval boundaries
        lower_bound = self.bin_edges[self.current_interval_idx]
        upper_bound = self.bin_edges[self.current_interval_idx + 1]

        # Write row: [lower_bound, upper_bound, start_frame, end_frame, dwell_time]
        self._writer.writerow([
            f"{lower_bound:.6g}",
            f"{upper_bound:.6g}",
            f"{np.mean([lower_bound, upper_bound]):.6g}",
            start_frame,
            end_frame,
            f"{dwell_time:.6g}",
            f"{dwell_time_2:.6g}"
        ])

    def finalize(self, final_frame_idx=None):
        """
        Close out any last interval dwell if we're still in one when the
        trajectory finishes. Optionally takes a final_frame_idx if you want
        to treat the trajectory as ending exactly at final_frame_idx.

        Parameters
        ----------
        final_frame_idx : int or None
            If None, use the last frame in the dwell. Otherwise,
            treat the trajectory as though it ended at final_frame_idx.
        """
        if self.current_interval_idx is not None and self.current_interval_start_frame is not None:
            if final_frame_idx is None:
                # If user hasn't specified the final frame index,
                # we'll just say the dwell ended exactly at the last frame + 1
                final_frame_idx = self.current_interval_start_frame + 1
            self._write_dwell_event(end_frame=final_frame_idx)
        self._file.close()
        
        
class RandomFrameSaver:
    """
    This class receives frames (with an ASE Atoms object and a CV value)
    and saves frames to subfolders corresponding to bin ranges, based on
    a random acceptance criterion. Each bin can only hold up to 'max_frames'
    frames, after which further frames in that bin are ignored.
    """

    def __init__(self, bin_edges, output_dir, max_frames, save_probability=0.1):
        """
        Parameters
        ----------
        bin_edges : array-like
            Array of bin edges for classifying the CV.
            E.g., np.linspace(-2, 2, 21) for 20 bins.
        output_dir : str
            Path to the main output directory, e.g. "out".
        max_frames : int
            Maximum number of frames to be saved per bin.
        save_probability : float
            Probability of saving a frame that falls into a non-full bin.
        """
        self.bin_edges = np.asarray(bin_edges)
        self.output_dir = output_dir
        self.max_frames = max_frames
        self.save_probability = save_probability

        # Number of bins is (len(bin_edges) - 1)
        self.n_bins = len(self.bin_edges) - 1

        # Keep track of how many frames have been saved in each bin
        self.bin_counts = np.zeros(self.n_bins, dtype=int)

        # Create the output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

    def _find_bin_index(self, cv_value):
        """
        Returns the index of the bin in which cv_value falls,
        or None if it's out of the defined bin range.
        """
        idx = np.searchsorted(self.bin_edges, cv_value, side='right') - 1
        # Check if index is out of range
        if idx < 0 or idx >= self.n_bins:
            return None
        return idx

    def _get_bin_center(self, bin_index):
        """
        Returns the midpoint of the bin specified by 'bin_index'.
        """
        lower = self.bin_edges[bin_index]
        upper = self.bin_edges[bin_index + 1]
        return 0.5 * (lower + upper)

    def is_full(self):
        """
        Returns True if *all* bins have reached the maximum number of saved frames.
        """
        return np.all(self.bin_counts >= self.max_frames)

    def update(self, cv_value, atoms):
        """
        Accepts a single frame (CV value and the ASE 'Atoms' object),
        decides whether to save the frame, and if so, writes it to
        an XYZ file in the appropriate subfolder.

        Parameters
        ----------
        cv_value : float
            The collective variable value for this frame.
        atoms : ase.Atoms
            The atomic configuration for this frame.
        """
        # If we have already filled all bins, there's nothing more to do.
        if self.is_full():
            return

        bin_idx = self._find_bin_index(cv_value)
        # If out of range, skip
        if bin_idx is None:
            return

        # If this bin has already reached max, skip
        if self.bin_counts[bin_idx] >= self.max_frames:
            return

        # Random check to decide if we save the frame
        if random.random() < self.save_probability:
            # We save this frame
            self._save_frame(bin_idx, atoms)
            # Increment the count
            self.bin_counts[bin_idx] += 1

    def _save_frame(self, bin_idx, atoms):
        """
        Saves the given ASE 'atoms' object to the subfolder named according to
        the bin center. The frame is written to a numbered .xyz file using
        the bin_counts as the index for the next filename.
        """
        bin_center = self._get_bin_center(bin_idx)
        # Create a label for this bin, e.g. "bin_-1.9" or something similar
        # (rounded to e.g. 3 decimals to avoid excessive subfolder names)
        bin_subfolder_name = f"bin_{bin_center:.3f}"
        bin_subfolder_path = os.path.join(self.output_dir, bin_subfolder_name)
        os.makedirs(bin_subfolder_path, exist_ok=True)

        # Next file index for this bin is (bin_counts[bin_idx] + 1)
        # (We do +1 so that the first saved frame is "1.xyz", second is "2.xyz", etc.)
        file_index = self.bin_counts[bin_idx] 
        filename = os.path.join(bin_subfolder_path, f"{file_index}.xyz")
        filename_all = os.path.join(bin_subfolder_path, f"all.xyz")

        # Write the frame in XYZ format
        write(filename, atoms)
        write(filename_all, atoms, append=True)

def update_kde(center, sigma, mesh, num_prev_samples, prev_density=None):
    """
    Update the kernel density estimate (KDE) with a new sample using a Gaussian kernel.

    Parameters
    ----------
    center : float
        The new sample value (i.e. the center of the Gaussian kernel).
    sigma : float
        The standard deviation (bandwidth) for the Gaussian kernel.
    mesh : numpy.ndarray
        A 1D array of points where the density is evaluated.
    num_prev_samples : int
        The number of samples that have been processed before this new sample.
    prev_density : numpy.ndarray, optional
        The current density estimate (evaluated on the same mesh) based on previous samples.
        If None, then this function treats the new sample as the first sample.

    Returns
    -------
    updated_density : numpy.ndarray
        The updated KDE evaluated on the provided mesh.
    
    Notes
    -----
    The Gaussian kernel is given by:
    
        K(x; μ, σ) = (1 / (σ * sqrt(2π))) * exp[ -0.5 * ((x - μ)/σ)^2 ]
    
    When processing a new sample in a streaming (online) fashion, one common update rule is:
    
        f_new(x) = (n * f_old(x) + K(x; center, sigma)) / (n + 1)
    
    where n is the number of previous samples. This rule simply averages the new kernel contribution
    with the previous density.
    """
    # Evaluate the Gaussian kernel for the new sample at each point in the mesh.
    new_kernel = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((mesh - center) / sigma)**2)
    if center > np.max(mesh):
        logger.warning(f"Point out of bond ({center:.3f} > {np.max(mesh):.3f})")
    if center < np.min(mesh):
        logger.warning(f"Point out of bond ({center:.3f} < {np.min(mesh):.3f})")
    
    # If no previous density exists (first sample), then the KDE is just the new kernel.
    if prev_density is None or num_prev_samples == 0:
        updated_density = new_kernel
    else:
        # Update the density: weight the previous density and add the new kernel, then renormalize.
        updated_density = (num_prev_samples * prev_density + new_kernel) / (num_prev_samples + 1)
    
    return updated_density

# Argument parser
parser = argparse.ArgumentParser(
    prog='PAIRS cv',
    description='Compute Li pairs atoms collective variables',
)
parser.add_argument("-f", "--files", action="store", type=list[Path], help='LAMMPS dump files', nargs='+', required=True)
parser.add_argument("-b", "--bounds", action="store", type=list[float], help='1D mesh bounds (dmin, dmax)', nargs=2, required=False, default=[-3.5, 3.5])
parser.add_argument("-mr", "--mesh-res", action="store", type=float, help='1D mesh resolution (Nx)', required=False, default=500)
# parser.add_argument("-c", "--coordinates", action="store", type=list[str], help='Name of the coordinates to sample', nargs='+', required=True)
parser.add_argument("-s", "--sigma", action="store", type=float, help="Gaussian KDE sigma ('bandwidth')", required=False, default=0.02)
parser.add_argument("-o", "--output-dir", action="store", type=Path, help='Output directory', required=True)
parser.add_argument("-npy", "--output-npy", action="store", type=Path, help='Output PDF file', required=True)
parser.add_argument("-bf", "--buffer-flush", action="store", type=int, help='Buffer flush frequency', required=False, default=1000)
parser.add_argument("-sf", "--save-freq", action="store", type=int, help="Saving freq", required=False, default=5000)
parser.add_argument("-t", "--save-traj", action='store_true', help='Save trj', required=False)
parser.add_argument("-r", "--reference", action="store", type=Path, help='Reference bulk system directory', required=False, default=Path('/media/paolo/DATA6/PAOLO/work/NN_ForceField/6-MD/_init_conf/LiF_conventional_relaxed_5x5x5.cif'))
parser.add_argument("-dt", "--timestep", action="store", type=float, help='Timestep', required=False, default=0.025)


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
    out_npy = args.output_npy
    buffer_flush = args.buffer_flush
    bounds = args.bounds
    bounds = convert_argpars(bounds, float)
    mesh_res = int(args.mesh_res)
    sigma = float(args.sigma)
    n_save = args.save_freq
    save_traj = args.save_traj
    reference = args.reference
    dt = args.timestep
    return in_files, out_dir, out_npy, bounds, sigma, mesh_res, n_save, buffer_flush, save_traj, reference, dt


RECOPUTE_C = True

# MAIN
def main():
    in_files, out_dir, out_npy, bounds, sigma, mesh_res, n_save, buffer_flush, save_traj, reference, dt = get_arguments()
    logger.info(" INFO ".center(80, "="))
    logger.info("Post-procesing the files:")
    for file in in_files:
        logger.info(f"\t{file}")
    logger.info(f"Reference (bulk) system: {reference}")
    logger.info(f"Mesh bounds (dmin, dmax): {bounds}")
    logger.info(f"Mesh resolution (Nx): {mesh_res}")  
    logger.info(f"Gaussian KDE sigma: {sigma}")  
    logger.info(f"Result will be saved in: '{out_dir}'")  
    logger.info(f"Result PDF will be saved in: '{out_npy}'") 
    logger.info(f"Saving frequency: {n_save}")  
    logger.info(f"Timestep: {dt}") 
    # PP
    logger.info(" START ".center(80, "="))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_frames = out_dir / "frame_bins"
    out_dir_frames.mkdir(parents=True, exist_ok=True)
    out_npy_path = out_dir / out_npy
    n_sample = 0
    n_sample_sym = 0
    areference = read(reference)
    areference_li = areference[np.where(np.array(areference.get_chemical_symbols()) == 'Li')[0]]
    out_mesh = np.linspace(min(bounds), max(bounds), mesh_res)
    out_mesh_2 = np.linspace(0, 4., mesh_res)
    out_pdf = np.zeros(out_mesh.shape)
    out_pdf_sym = np.zeros(out_mesh.shape)
    out_pdf_2 = np.zeros(out_mesh_2.shape)
    frame_saver = RandomFrameSaver(np.linspace(-2.3, 2.3, 44), output_dir=out_dir_frames, max_frames=40, save_probability=0.9)
    for path_data in tqdm(in_files, desc="Post-processing files"):
        logger.debug(f"\nPost-processing file: {path_data}")
        pair_file_name = os.path.basename(path_data)
        logger.info(f"PP file {path_data}")
        if "dump.lammpstrj" in path_data:
            dt_coor = 10
            logger.warning("corrector factor applied")
        else:
            dt_coor = 1
            logger.warning("corrector factor unapplied")
        out_file_name = str(pair_file_name)[:-4] + "_dist.csv"
        out_dwell_file_name = str(pair_file_name)[:-4] + "_dwell.csv"
        out_file_path = out_dir / out_file_name
        out_dwell_file_path = out_dir / out_dwell_file_name
        out_trj_path = out_dir / (str(pair_file_name)[:-4] + "_trj.xyz")
        out_trj_centered_path = out_dir / (str(pair_file_name)[:-4] + "_centered_trj.xyz")
        dt = 0.025 * dt_coor
        dwell_analyzer = DwellTimeAnalyzer(np.linspace(-3.25, 3.25, 14), dt, out_dwell_file_path)
        # Open out files
        if save_traj:
            if out_file_path.exists():
                logger.warning(f"{out_file_path} already exist, it will be overwrite!")
            if out_trj_path.exists():
                logger.warning(f"{out_trj_path} already exist, it will be overwrite!")
                os.remove(out_trj_path)
            if out_trj_centered_path.exists():
                logger.warning(f"{out_trj_centered_path} already exist, it will be overwrite!")
                os.remove(out_trj_centered_path)
            out_file = open(out_file_name, "w")
            out_file.write("d1,d2,d12,d1-d2,d2-d1\n")
        with open(path_data, 'r') as filep:
            for i, line in tqdm(enumerate(filep), desc='Getting distances'):
                if i == 0:
                    trj_path_rel = line.split()[-1]
                    pair_file_dir = Path(os.path.dirname(path_data))
                    trj_path_abs = pair_file_dir / line.split()[-1]
                    logger.debug(f"\nReading trj: {trj_path_abs}")
                    trj_reader = iread_dumb_to_ase(trj_path_abs, specorder=["Li", "F"])
                    continue
                iframe = next(trj_reader)
                ai, aj, event = read_pair(line)
                if event or (RECOPUTE_C and i % 5 == 0) :
                    # print(event, "new center")
                    aghost = get_center(ai, aj, iframe, areference_li)
                atoms, atoms_cent, d1, d2, d12 = ger_ghost_distances(ai, aj, iframe, aghost)
                if save_traj:
                    out_file.write(f"{d1:15.10e},{d2:15.10e},{d12:15.10e},{d1-d2:15.10e},{d2-d1:15.10e}\n")
                    frame_saver.update(d1-d2, iframe)
                    # print(atoms)
                    # print( atoms_cent)
                    # print(d1, d2, d1-d2)
                    save_config(atoms, i-1, trj_path_rel, out_trj_path)
                    save_config(atoms_cent, i-1, trj_path_rel, out_trj_centered_path)
                out_pdf = update_kde(d1-d2, sigma, out_mesh, n_sample, prev_density=out_pdf)
                out_pdf_2 = update_kde(d12, sigma, out_mesh_2, n_sample, prev_density=out_pdf_2)
                out_pdf_sym = update_kde(d1-d2, sigma, out_mesh, n_sample_sym, prev_density=out_pdf_sym)
                n_sample_sym += 1
                out_pdf_sym = update_kde(d2-d1, sigma, out_mesh, n_sample_sym, prev_density=out_pdf_sym)
                n_sample_sym += 1
                dwell_analyzer.update(d1-d2, i-1)
                # logger.debug(f"d1={d1:15.10e},d2={d2:15.10e},d12={d12:15.10e},d1-d2={d1-d2:15.10e},d2-d1={d2-d1:15.10e}")
                if n_sample % n_save == 0:
                    print(" "*200, end='\r')
                    logger.debug(f"Saving [{n_sample // n_save:>5d}] in {out_npy_path}")
                    np.save(out_npy_path, np.stack([out_mesh, out_pdf, out_mesh, out_pdf_sym, out_mesh_2, out_pdf_2]))
                    # break
                n_sample += 1
                if i % buffer_flush == 0 and save_traj:
                    out_file.flush()
            del trj_reader
            out_file.close()
        # break
    # END
    logger.info(" END ".center(80, "=")) 
        
        
    
if __name__ == "__main__":
    main()
