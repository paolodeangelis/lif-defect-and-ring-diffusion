#!/usr/bin/env python

from functools import partial
import psutil
import platform
import os
from ase.io import read
from ase import Atom
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging
import multiprocessing as mp
from ase import Atoms
from ase.io.lammpsrun import read_lammps_dump_text
from ase.io.extxyz import write_extxyz
from io import StringIO
from cProfile import Profile
from pstats import SortKey, Stats
import logging
import argparse
from pyevtk.hl import gridToVTK
from pyevtk.vtk import VtkGroup

SIGMA = 0.1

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

# Parsers
parser = argparse.ArgumentParser(
    prog='FRODO the ring finder',
)
parser.add_argument(
    "-i", "--input", action="store", type=str, 
    help='path to the LAMMPS input file', default='input.lammps'
    )
parser.add_argument(
    "-ref", "--reference", action="store", type=str, 
    help='path to the reference crystal file', required=True
    )
parser.add_argument(
    "-t", "--trajectory-dump-files", action="store", type=str, 
    help='path to output trajectory (DUMP file)', nargs='*'
    )
parser.add_argument(
    "-g", "--gpus", action="store",
    help='id of the GPUs to use', nargs='*'
    )
parser.add_argument(
    "-lsc", "--lammps-specorder", action="store", type=str, 
    help='ordered list of atom-type to convert the atom within LAMMPS (integer starting from 1) into element', 
    required=False,  default=['Li', 'F'], nargs='*'
    )
parser.add_argument(
    "-o", "--output-folder", action="store", type=str, 
    help='output folder', default='pp_ring'
    )
parser.add_argument(
    "-r", "--range", action="store", type=str,
    help='range of frame to post-processing (format = start:end or start:step:end)'
    )
parser.add_argument(
    "-rc", "--r-cut-off", action="store", type=float,
    help='cut-off radius for spatial average', default=5.0
    )

logger.info(" START ".center(80, "="))
args = parser.parse_args()
GPU_IDS = args.gpus
GPU = GPU_IDS is not None

# DEFINING FUNCTIONS ==========================================================

if GPU:
    os.environ["NVIDIA_VISIBLE_DEVICES"] = ",".join([f"{ig}" for ig in GPU_IDS])
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join([f"{ig}" for ig in GPU_IDS])
    import jax
    logger.info(" Running using GPU/CPU (with JAX) ".center(80, "+"))
    # devices = jax.devices()
    # jax.default_device = [devices[ig] for ig in GPU_IDS]
    import jax.numpy as npx
    from jax.numpy import float16 as f16
    from jax.numpy import float32 as f32
    from jax.numpy import int32 as i32
    # print(f"devices: {jax.device_count()}")
    # print(f"local devices: {jax.local_device_count()}")
else:
    import numpy as npx
    from numpy import float32 as f16 # numpy do not support linear algebra with half precision
    from numpy import float32 as f32
    from numpy import int32 as i32
    logger.info(" Running using CPU (with NumPy) ".center(80, "+"))

logger.info("---- System info ".ljust(80, '-'))
uname = platform.uname()
logger.info(f"\tSystem: {uname.system}")
logger.info(f"\tNode Name: {uname.node}")
logger.info(f"\tRelease: {uname.release}")
logger.info(f"\tVersion: {uname.version}")
logger.info(f"\tMachine: {uname.machine}")
logger.info(f"\tProcessor: {uname.processor}")

logger.info("---- CPU info ".ljust(80, '-'))
# number of cores
logger.info(f"\tPhysical cores: {psutil.cpu_count(logical=True)}")
logger.info(f"\tTotal cores: {psutil.cpu_count(logical=True)}")
# CPU frequencies
cpufreq = psutil.cpu_freq()
logger.info(f"\tMax Frequency: {cpufreq.max:.2f}Mhz")
logger.info(f"\tMin Frequency: {cpufreq.min:.2f}Mhz")
logger.info(f"\tCurrent Frequency: {cpufreq.current:.2f}Mhz")

if GPU:
    logger.info("---- GPU info ".ljust(80, '-'))
    available_devices = jax.devices()
    logger.info(f"\tCUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")
    logger.info(f"\tAvailable devices: {available_devices}")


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
            

def get_lammps_info(path):
    dt, dump_step, T, geom_file = [None]*4
    with open(path, "r") as file_:
        for line in file_:
            if "variable" in line and "DUMP_FREQ" in line:
                dump_step = float(line.split()[3])
            elif "variable" in line and "TEMP" in line:
                T = float(line.split()[3])
            elif "variable" in line and "dt" in line and dt is None:
                dt = float(line.split()[3])
            elif "read_data" in line :
                line = line.strip()
                line = line.strip('"')
                geom_file = line.split()[1]
                geom_file = os.path.join(
                    os.path.dirname(path), geom_file
                )
    return dt, dump_step, T, geom_file

            
def get_fractional_coord(r, cell):
    return npx.linalg.solve(cell.T, r.T).T 


def get_real_coord(r_fc, cell):
    return npx.dot(cell, r_fc.T).T
  

def get_dist_pbc(ra, rb, cell):
    if len(ra.shape) < 2:
        ra = ra[np.newaxis, :]
    if len(rb.shape) < 2:
        rb = rb[np.newaxis, :]
    ra_f = get_fractional_coord(ra, cell)
    rb_f = get_fractional_coord(rb, cell)
    nra = ra_f.shape[0]
    nrb = rb_f.shape[0]
    ra_f_ext = npx.tile(ra_f, (nrb, 1)).reshape(nrb, nra, 3)
    rb_f_ext = npx.tile(rb_f, (nra, 1)).reshape(nra, nrb, 3)
    ra_f_ext = npx.moveaxis(ra_f_ext, 0, 1)
    D_f = ra_f_ext - rb_f_ext
    D_f = D_f.reshape(nra*nrb, 3)
    D_f = npx.mod(D_f + f32([0.5, 0.5, 0.5]), f32([1, 1, 1])) - f32([0.5, 0.5, 0.5])
    D = get_real_coord(D_f, cell)
    d = npx.linalg.norm(D, axis=1)
    return D.reshape(nra, nrb, 3), d.reshape(nra, nrb)


def get_dist_pbc_f16(ra, rb, cell):
    if len(ra.shape) < 2:
        ra = ra[np.newaxis, :]
    if len(rb.shape) < 2:
        rb = rb[np.newaxis, :]
    ra_f = get_fractional_coord(ra, cell)
    rb_f = get_fractional_coord(rb, cell)
    nra = ra_f.shape[0]
    nrb = rb_f.shape[0]
    ra_f_ext = npx.tile(ra_f, (nrb, 1)).reshape(nrb, nra, 3)
    rb_f_ext = npx.tile(rb_f, (nra, 1)).reshape(nra, nrb, 3)
    ra_f_ext = npx.moveaxis(ra_f_ext, 0, 1)
    D_f = ra_f_ext - rb_f_ext
    D_f = D_f.reshape(nra*nrb, 3)
    D_f = npx.mod(D_f + f16([0.5, 0.5, 0.5]), f16([1, 1, 1])) - f16([0.5, 0.5, 0.5])
    D = get_real_coord(D_f, cell)
    d = npx.linalg.norm(D, axis=1)
    return D.reshape(nra, nrb, 3), d.reshape(nra, nrb)
    

def compute_envsimilarity_cv_fast(ra, r_ref, cell, sigma=1., n_norm=1., r_cut=5.0):
    sigma = f16(sigma)
    n_norm = f16(n_norm)
    r_cut = f16(r_cut)
    na = ra.shape[0]
    ra = f16(ra)
    r_ref = f16(r_ref)
    nref = r_ref.shape[0]
    refD, d = get_dist_pbc_f16(r_ref[0,:], r_ref, cell)
    id = npx.argsort(d, axis=1)
    d_sorted = npx.take_along_axis(d, id, axis=1)
    d_sorted = d_sorted[d_sorted<r_cut]
    n_dsorted = d_sorted.shape[0]
    id = npx.stack((id, id, id), axis=-1)
    refD = npx.take_along_axis(refD, id, axis=1)
    del id, d
    refD = refD.reshape(1*nref, 3)
    refD = refD[:n_dsorted, :]
    D, d = get_dist_pbc_f16(ra, ra, cell)
    id = npx.argsort(d, axis=1)
    id = npx.stack((id, id, id), axis=-1)
    D = npx.take_along_axis(D, id, axis=1)
    D = D[:,:n_dsorted, :]
    nDr, nDc, d = D.shape
    # print(nDr, nDc, d)
    D_flat = D.reshape(nDr*nDc, d)
    _, xhi_i= get_dist_pbc(D_flat, refD, cell)
    del _
    xhi_i = xhi_i.reshape(nDr, nDc, n_dsorted)
    ki = npx.sum(npx.exp(- npx.square(xhi_i) / 4 / sigma), axis=2)
    ki = f32(ki)
    del xhi_i
    out = npx.sum(ki, axis=1) / n_norm
    return out


def less_than(r, r0, d0):
    r0 = f32(r0)
    d0 = f32(d0)
    out = npx.ones(r.shape, dtype=f32)
    out = out.at[r > d0].set(npx.exp(-npx.square(r[r > d0] - d0) / f32(2.) / r0 / r0))
    return out


def update_frames(frame_0, frame_1, frame_next):
    if frame_1:
        frame_prev = frame_1.copy()
    else:
        frame_prev = None
    return frame_prev, frame_next.copy()


def update_position(r_0, r_1, r_next, cell):
    if r_1 is not None:
        r_prev = r_1.copy()
        # dr = r_next - r_prev
        dr, _ = get_dist_pbc_f16(r_next, r_prev, cell)
        dr = dr[0,0,:]
    else:
        r_prev = None
        dr = npx.zeros(3, dtype=f32)
    return r_prev, r_next.copy(), dr


def get_velocity(frame_0, frame_1, dt):
    if frame_0:
        r0 = frame_0.get_positions()
        r1 = frame_1.get_positions()
        v = (r1 - r0) / dt
    else:
        v = npx.zeros((len(frame_1), 3))
    frame_1.set_velocities(v)
    return frame_0, frame_1


def get_com(r, m, weight=1):
    r = f32(r)
    m = f32(m)
    weight = f32(weight)
    rcom = npx.sum(weight[...,npx.newaxis]*m[...,npx.newaxis]*r, axis=0)  / npx.sum(weight*m)
    return rcom


def get_readius(r, r_com, cell, weight):
    _, d = get_dist_pbc_f16(r_com, r, cell)
    return npx.sqrt(npx.sum(npx.square(d) * weight) / npx.sum(weight))


def get_moments_of_inertia(r, m, rcom, weight=1):
    r = f32(r)
    m = f32(m)
    # if rcom is None:
    #     rcom = get_com(r, m, weight=weight)
    r = r - rcom
    m = m[..., npx.newaxis]
    I11 = npx.sum( m * weight * (npx.square(r[:,1]) + npx.square(r[:,2]) ) ) / npx.sum(weight)
    print()
    I22 = npx.sum( m * weight * (npx.square(r[:,0]) + npx.square(r[:,2]) ) ) / npx.sum(weight)
    I33 = npx.sum( m * weight * (npx.square(r[:,0]) + npx.square(r[:,1]) ) ) / npx.sum(weight)
    I12 = npx.sum( -m * weight * (r[:,0]*r[:,1]) )  / npx.sum(weight)
    I13 = npx.sum( -m * weight * (r[:,0]*r[:,2]) ) / npx.sum(weight)
    I23 = npx.sum( -m * weight * (r[:,1]*r[:,2]) ) / npx.sum(weight)
    Itensor = npx.array([[I11, I12, I13],
                         [I12, I22, I23],
                         [I13, I23, I33]])
    evals, evecs = npx.linalg.eigh(Itensor)
    return evals, evecs.transpose()


def get_angular_momentum(r, q, rcom, weight=1.):
    r = f32(r)
    q = f32(q)
    # if rcom is None:
    #     rcom = get_com(r, m, weight=weight)
    # else:
    #     rcom = f32(rcom)
    r = r - rcom
    M = npx.sum(npx.cross(r, q) * weight[..., npx.newaxis], axis=0)
    return M


def write_vector(file, vector, name, header=False):
    if header:
        file.write(",".join([f"{name}_{i}".rjust(18) for i in range(vector.shape[0])]))
        file.write("\n")
    file.write(",".join([f"{v:>18.8e}" for v in vector]))
    file.write("\n")
    

def write_scalar(file, step, time, values, names, header=False):
    if header:
        h = ["step", "time"] +names
        file.write(",".join([f"{i}".rjust(18) for i in h]))
        file.write("\n")
    to_print = ["{:d}".format(int(step)).ljust(18), f"{time:>18.8g}"] + [f"{v:>18.8e}" for v in values]
    file.write(",".join(to_print))
    file.write("\n")
    

def main():
    input_file_path = args.input
    output_folder = args.output_folder
    trj_file_paths = args.trajectory_dump_files
    specorder = args.lammps_specorder
    reference = args.reference
    range = args.range
    rcut = args.r_cut_off

    if range:
        range = [int(i) for i in range.split(':')]
        if len(range) < 2:
            range.append(-1)
        if len(range) < 3:
            range = [range[0], 1, range[1]]
    # print arguments (debug)
    logger.debug("Arguments:")
    logger.debug("\t--input:".ljust(28)+f"{input_file_path}")
    logger.debug("\t--reference:".ljust(28)+f"{reference}")    
    logger.debug("\t--output-folder:".ljust(28)+f"{output_folder}")
    logger.debug("\t--trajectory-dump-files:".ljust(28)+f"{trj_file_paths}")
    logger.debug("\t--specorder:".ljust(28)+f"{specorder}")
    logger.debug("\t--range:".ljust(28)+f"{range}")
    logger.debug("\t--r-cut-off:".ljust(28)+f"{rcut}")

    OUTDIR = Path(output_folder)
    OUTDIR.mkdir(exist_ok=True, parents=True)

    # Reading input file
    dt, dump_step, T, geom_file = get_lammps_info(input_file_path)
    dt_dump = f32(dt * dump_step)
    logger.debug("Simulation settings:")
    logger.debug(f"\tgeom:           {geom_file}")
    logger.debug(f"\tdt:             {dt}")
    logger.debug(f"\ttemperature:    {T}")
    logger.debug(f"\tdump frequency: {dump_step}")
    logger.debug(f"\tdump time step: {dt_dump}")

    # Converting specorder into Z_of_type
    logger.debug(f"Converting specorder into Z_of_type:")
    Z_of_type = {}
    for i, spe in enumerate(specorder):
        Z_of_type[i+1] = Atom(spe).number
    logger.debug(f"\tZ_of_type:{Z_of_type}")

    cell = read(geom_file, format="lammps-data", units='metal', Z_of_type=Z_of_type, style='atomic').get_cell()
    cell_tensor = npx.asarray(cell.array, dtype='float32')

    logger.info(f"Unit cell size {cell.cellpar}")
    logger.info(f"cell tensor = [{cell[0]}")
    logger.info(f"               {cell[1]}")
    logger.info(f"               {cell[2]}]")

    # Start readings
    N_files = len(trj_file_paths)
    n_frame_read = 0
    n_frame_postp = 0
    if range:
        N_to_pp = int((range[2] - range[0]))
        logger.info(f"Frame to post-processing {N_to_pp}")
    else:
        N_to_pp = None
        range = [0, 1, -1]
        logger.info("Frame to post-processing ALL (unknown)")

    # Reference
    system_ref = read(reference)
    r = system_ref.get_positions()
    symb =  np.array(system_ref.get_chemical_symbols())
    cell_ref = f32(system_ref.get_cell().array)
    R_LI_REF = r[symb == 'Li'].copy()
    NORM_REF = np.mean(compute_envsimilarity_cv_fast(R_LI_REF, R_LI_REF, cell_ref, sigma = SIGMA, r_cut=rcut))
    envsimilarity = partial(compute_envsimilarity_cv_fast, 
                            sigma = SIGMA, n_norm=NORM_REF, r_cut=rcut)
    
    bar_format_1 = '\t{desc:<21.20}{percentage:3.1f}%|{bar:40}{r_bar}'
    bar_format_2 = '\t{desc:<21.20}{percentage:3.1f}%|{bar:40}{r_bar}'
    frame_0, frame_1 = (None, None)
    r_ring_0, r_ring_1 = (None, None)
    r_ring_unwrap = None
    r_ring_unwrap_0 = None
    vtk_times = []
    vtk_paths = []
    out_result_path = os.path.join(OUTDIR, f"ring.csv")
    out_result_file = open(out_result_path, "w")
    out_trj_path = os.path.join(OUTDIR, f"ring.xyz")
    out_trj_file = open(out_trj_path, "w")
    out_momentum_path = os.path.join(OUTDIR, f"momentum.csv")
    out_momentum_file = open(out_momentum_path, "w")
    out_com_path = os.path.join(OUTDIR, f"com.csv")
    out_com_file = open(out_com_path, "w")
    out_ucom_path = os.path.join(OUTDIR, f"unw_com.csv")
    out_ucom_file = open(out_ucom_path, "w")
    out_I1_path = os.path.join(OUTDIR, f"I1.csv")
    out_I1_file = open(out_I1_path, "w")
    out_I2_path = os.path.join(OUTDIR, f"I2.csv")
    out_I2_file = open(out_I2_path, "w")
    out_I3_path = os.path.join(OUTDIR, f"I3.csv")
    out_I3_file = open(out_I3_path, "w")
    NAMES_PRINT = ["n_ring", "msd", "radius", "w_0", "w_1", "w_2", "momentum_norm"]
    # out_file.write(f"{'frame':<14s}{'step':<14s}{'time':<14s}{'v_max':<14s}{'v_min':<14s}{'v_mean':<14s}{'v_std':<14s}{'vort_max':<14s}{'vort_min':<14s}{'vort_mean':<14s}{'vort_std':<14s}\n")
    with tqdm(total=N_files, unit_scale = True, bar_format=bar_format_1, desc='PP files', disable=bool(logger.handlers[0].level < logging.INFO)) as pbar_files:
        with tqdm(total=N_to_pp, unit_scale = True, bar_format=bar_format_2, desc='[collecting]', disable=bool(logger.handlers[0].level < logging.INFO)) as pbar_pp:
            for file_path in trj_file_paths:
                logger.debug(f"Reading {os.path.basename(file_path)}")
                for ni_frame, frame_i in enumerate(iread_dumb_to_ase(file_path, specorder=specorder)):
                    logger.debug(f"Frame read =            {n_frame_read}")
                    logger.debug(f"Frame post-processing = {n_frame_postp// range[1]}")
                    if n_frame_read >= range[0] and (n_frame_read < range[2] or range[2] < 0) :
                        frame_0, frame_1 = update_frames(frame_0, frame_1, frame_i)
                        logger.debug(f"Frame 0 = {frame_0}")
                        logger.debug(f"Frame 1 = {frame_1}")                                             
                        if n_frame_postp % range[1] == 0:
                            logger.debug(f"-- Post processing frame = {n_frame_postp} ({n_frame_read}) --")
                            time = n_frame_postp * dt_dump
                            logger.debug("Computing velocity")
                            frame_0, frame_1 = get_velocity(frame_0, frame_1, dt_dump)
                            logger.debug("Computing environment similarity")
                            cell_1 = f32(frame_1.get_cell().array)
                            symb_1 = np.array(frame_1.get_chemical_symbols())
                            r = f32(frame_1.get_positions())
                            m = f32(frame_1.get_masses())
                            q = f32(frame_1.get_momenta())
                            r_Li = r[symb_1 == "Li"]
                            m_Li = m[symb_1 == "Li"]
                            q_Li = q[symb_1 == "Li"]
                            cv_envsim = envsimilarity(r_Li, R_LI_REF, cell_1)
                            logger.debug("Computing scaling weight")
                            weight = less_than(cv_envsim, 0.05, 0.5)
                            i_ring = np.where(weight > 0.5)[0]
                            n_ring = len(i_ring)
                            logger.debug(f"{n_ring} atoms below environment similarity threshold")
                            logger.debug("Computing COM ring")
                            rcom_1 = get_com(r_Li, m_Li, weight=weight)
                            logger.debug(f"COM Ring: {rcom_1} A")
                            r_ring_0, r_ring_1, dr = update_position(r_ring_0, r_ring_1, rcom_1, cell_1)
                            logger.debug(f"Ring prev: {r_ring_0} A, Ring now: {r_ring_1} A, Delta: {dr} A")
                            if r_ring_unwrap is None:
                                r_ring_unwrap = rcom_1.copy()
                                r_ring_unwrap_0 = rcom_1.copy()
                            r_ring_unwrap = r_ring_unwrap + dr
                            logger.debug(f"Writing COM ring")
                            write_vector(out_com_file, rcom_1, "com", header=n_frame_postp==0)
                            write_vector(out_ucom_file, r_ring_unwrap, "ucom", header=n_frame_postp==0)
                            msd = npx.sum(npx.square(r_ring_unwrap - r_ring_unwrap_0))
                            logger.debug(f"MSD: {msd:8.2g} A^2")
                            logger.debug(f"RMSD: {npx.sqrt(msd):8.2g} A")
                            logger.debug("Computing ring radius")
                            radius = get_readius(r_Li, r_ring_1, cell_1, weight=weight)
                            logger.debug(f"Radius: {radius:8.2g} A")
                            logger.debug("Computing inertial axis")
                            w, I = get_moments_of_inertia(r_Li, m_Li, rcom_1, weight=weight)
                            logger.debug(f"Writing inertial axis")
                            write_vector(out_I1_file, I[2,:], "I1", header=n_frame_postp==0)
                            write_vector(out_I2_file, I[1,:], "I2", header=n_frame_postp==0)
                            write_vector(out_I3_file, I[0,:], "I3", header=n_frame_postp==0)
                            logger.debug("Computing angular momentum")
                            M = get_angular_momentum(r_Li, q_Li, rcom_1, weight=weight)
                            logger.debug(f"Angular momentum: {M} auA/ps")
                            logger.debug(f"Writing momentum")
                            write_vector(out_momentum_file, M, "momentum", header=n_frame_postp==0)
                            logger.debug("Making frame ring trajectory")
                            frame_r = np.concatenate((rcom_1[np.newaxis, :], r_Li[i_ring]), axis=0)
                            frame_sym = ["X"]  + ["Li"]*len(i_ring)
                            ring_frame = Atoms(frame_sym, frame_r, cell=cell_1, pbc=True)
                            ring_frame.arrays['envsimilarity'] = np.concatenate(([.5], cv_envsim[i_ring]), axis=0) 
                            logger.debug("Saving frame ring trajectory")
                            write_extxyz(out_trj_file, ring_frame, comment=f'Step {n_frame_read}')
                            step = n_frame_postp // range[1]
                            time = n_frame_postp * dt_dump
                            values = [n_ring, msd, radius, w[0], w[1], w[2], npx.linalg.norm(M)]
                            write_scalar(out_result_file, ni_frame, time, values, NAMES_PRINT, header=n_frame_postp==0)
                        n_frame_postp += 1 
                        pbar_pp.update(1)               
                    n_frame_read += 1
                    if n_frame_read > range[2] and range[2] > 0:
                        logger.info(f"Reading stop (end of post-processing interval)")
                        break               
            pbar_files.update(1)
    out_result_file.close()
    out_trj_file.close()
    out_momentum_file.close()
    out_com_file.close()
    out_ucom_file.close()
    out_I1_file.close()
    out_I2_file.close()
    out_I3_file.close()

    logger.info(" END ".center(80, "="))
    
    
if __name__ == '__main__':
    with Profile() as profile:
        main()
    logger.info("PROFILING result:")
    Stats(profile).strip_dirs().sort_stats("cumtime").print_stats("frodo.py")
    

