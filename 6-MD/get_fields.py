#!/usr/bin/env python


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
from ase.io.lammpsrun import read_lammps_dump_text
from io import StringIO
from cProfile import Profile
from pstats import SortKey, Stats
import logging
import argparse
from pyevtk.hl import gridToVTK
from pyevtk.vtk import VtkGroup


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
    prog='Velocity and vortocity calculation',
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
    "-g", "--gpus", action="store",
    help='id of the GPUs to use', nargs='*'
    )
parser.add_argument(
    "-d", "--discretization-step", action='store',
    help='discretization step size (A)', nargs='*'
    )
parser.add_argument(
    "-N", "--discretization-size", action='store',
    help='discretization size', nargs='*'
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
    "-r", "--range", action="store", type=str,
    help='range of frame to post-processing (format = start:end or start:step:end)'
    )
parser.add_argument(
    "-rc", "--r-cut-off", action="store", type=float,
    help='cut-off radius for spatial average', default=1.0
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
    from jax.numpy import float32 as f32
    from jax.numpy import int32 as i32
    # print(f"devices: {jax.device_count()}")
    # print(f"local devices: {jax.local_device_count()}")
else:
    import numpy as npx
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


if GPU:
    get_fractional_coord = jax.jit(get_fractional_coord)


def get_real_coord(r_fc, cell):
    return npx.dot(cell, r_fc.T).T


if GPU:
    get_real_coord = jax.jit(get_real_coord)
    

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


if GPU:
    get_dist_pbc = jax.jit(get_dist_pbc)
    

def build_scalar_field_vect(mesh, ra, scalars, cell, rcut=4.0, filter=None):
    rcut = f32(rcut)
    nx, ny, nz, dim = mesh.shape
    rc = mesh.reshape(nx*ny*nz, dim)
    na = ra.shape[0]
    nc = rc.shape[0]
    _, d = get_dist_pbc(rc, ra, cell)
    ic, ia = npx.where(d <= rcut)
    mask = npx.zeros((nc, na), dtype=f32)
    if GPU:
        mask = mask.at[ic, ia].set(1.)
    else:
        mask[ic, ia] = f32(1.)
    scalars_ext = npx.tile(scalars, (nc, 1)).reshape(nc, na)
    if filter is not None:
        # print(ic, ia)
        # print(mask)
        # print(scalars_ext[ic, ia], scalars_ext[ic, ia].shape)
        field = npx.sum(scalars_ext*filter(d)*mask, axis=1)
    else:
        field = npx.sum(scalars_ext*mask, axis=1)
    return field.reshape(nx,ny,nz)


def build_vector_field_vect(mesh, ra, vector, cell, rcut=4.0, filter=None):
    rcut = f32(rcut)
    nx, ny, nz, dim = mesh.shape
    rc = mesh.reshape(nx*ny*nz, dim)
    na = ra.shape[0]
    nc = rc.shape[0]
    _, d = get_dist_pbc(rc, ra, cell)
    ic, ia = npx.where(d <= rcut)
    mask = npx.zeros((nc, na, 1), dtype=f32)
    if GPU:
        mask = mask.at[ic, ia].set(1.)
    else:
        mask[ic, ia, :] = f32(1.)
    vector_ext = npx.tile(vector, (nc, 1)).reshape(nc, na, 3)
    if filter is not None:
        # print(ic, ia)
        # print(mask)
        # print(scalars_ext[ic, ia], scalars_ext[ic, ia].shape)
        field = npx.sum(vector_ext*filter(d[:,:, npx.newaxis])*mask, axis=1)
    else:
        field = npx.sum(vector_ext*mask, axis=1)
    return field.reshape(nx,ny,nz,3)


def build_mean_velocity_field(mesh, ra, mass, velocity, cell, rcut=4.0, filter=None):
    momentum =  velocity*mass[:, npx.newaxis]
    momentum_field = build_vector_field_vect(mesh, ra, momentum, cell, rcut=rcut, filter=filter)
    mass_field = build_scalar_field_vect(mesh, ra, mass, cell, rcut=rcut, filter=filter)
    velocity_field = momentum_field / mass_field[..., npx.newaxis]
    return mass_field, velocity_field


def compute_vorticity(velocity, dx, dy, dz):
    # Using central difference
    dv_xy = (velocity[1:-1, 2:, 1:-1, 0] - velocity[1:-1, :-2, 1:-1, 0]) / (2*dy)
    dv_xz = (velocity[1:-1, 1:-1, 2:, 0] - velocity[1:-1, 1:-1, :-2, 0]) / (2*dz)
    dv_yx = (velocity[2:, 1:-1, 1:-1, 1] - velocity[:-2, 1:-1, 1:-1, 1]) / (2*dx)
    dv_yz = (velocity[1:-1, 1:-1, 2:, 1] - velocity[1:-1, 1:-1, :-2, 1]) / (2*dz)
    dv_zx = (velocity[2:, 1:-1, 1:-1, 2] - velocity[:-2, 1:-1, 1:-1, 2]) / (2*dx)
    dv_zy = (velocity[1:-1, 2:, 1:-1, 2] - velocity[1:-1, :-2, 1:-1, 2]) / (2*dy)
    vort_x = dv_zy - dv_yz
    vort_y = dv_xz - dv_zx
    vort_z = dv_yx - dv_xy
    vorticity = npx.stack((vort_x, vort_y, vort_z), axis=-1)
    return vorticity

def get_mesh(cell, N=None, dxyz=None, extend=1):
    lengths = f32(cell.cellpar()[:3])
    if N is not None and dxyz is None:
        if isinstance(N, int):
            logger.debug("Converting discretization number `N` into a vector")
            N = N*npx.ones(3, dtype=i32)
            logger.debug(f"N = {N}")
        if len(N) ==1:
            N = N*npx.ones(3, dtype=i32)
        logger.debug("Computing discretization length `dxyz`")
        dxyz = lengths/f32(N)
        logger.debug(f"dxyz = {dxyz}")
    elif N is None and dxyz is not None:
        if isinstance(dxyz, float):
            logger.debug("Converting discretization length `dxyz` into a vector")
            dxyz = f32(dxyz)*npx.ones(3, dtype=f32)
            logger.debug(f"dxyz = {dxyz}")
        if len(dxyz) ==1:
            dxyz = dxyz*npx.ones(3, dtype=f32)
        logger.debug("Computing discretization step `N`")
        N = i32(lengths/dxyz)
        logger.debug(f"N = {N}")
        # new rounded step
        dxyz = lengths/f32(N)
        logger.debug(f"new dxyz = {dxyz}")
    else:
        logger.error("At least one between --mesh-step and --mesh-size have to be defined")
        raise AttributeError("At least one between --mesh-step and --mesh-size have to be defined")
    ext_x, ext_y, ext_z = dxyz*extend
    dx, dy, dz = dxyz
    lx, ly, lz = lengths
    vx = npx.arange(-ext_x, lx + ext_x + dx/2, dx,  dtype=f32)
    vy = npx.arange(-ext_y, ly + ext_y + dy/2, dy,  dtype=f32)
    vz = npx.arange(-ext_z, lz + ext_z + dz/2, dz,  dtype=f32)
    cx = f32(0.5) * (vx[1:] + vx[:-1])
    cy = f32(0.5) * (vy[1:] + vy[:-1])
    cz = f32(0.5) * (vz[1:] + vz[:-1])
    # vXX, vYY, vZZ = npx.meshgrid(vx, vy, vz, indexing='ij')
    # vmesh = npx.stack((vXX, vYY, vZZ ), axis=-1)
    cXX, cYY, cZZ = npx.meshgrid(cx, cy, cz, indexing='ij')
    cmesh = npx.stack((cXX, cYY, cZZ ), axis=-1)
    logger.debug("--- Cell discretization ".ljust(80, '-'))
    logger.debug(f"\tCell lengths: {lengths}")
    logger.debug(f"\tCell discretization steps: Nx={N[0]}, Ny={N[1]}, Nz={N[2]}")
    logger.debug(f"\tCell discretization length: dx={dxyz[0]}, dy={dxyz[1]}, dz={dxyz[2]}")
    logger.debug("Mesh (extended) vertices:")
    logger.debug(f"\tX: min={vx.min()} A, max={vx.max()} A, N={vx.shape[0]}")
    logger.debug(f"\tY: min={vy.min()} A, max={vy.max()} A, N={vy.shape[0]}")
    logger.debug(f"\tZ: min={vz.min()} A, max={vz.max()} A, N={vz.shape[0]}")
    logger.debug("Mesh (extended) centers:")
    logger.debug(f"\tX: min={cx.min()} A, max={cx.max()} A, N={cx.shape[0]}")
    logger.debug(f"\tY: min={cy.min()} A, max={cy.max()} A, N={cy.shape[0]}")
    logger.debug(f"\tZ: min={cz.min()} A, max={cz.max()} A, N={cz.shape[0]}")
    return dx, dy, dz, cx, cy, cz, cmesh


def update_frames(frame_0, frame_1, frame_next):
    if frame_1:
        frame_prev = frame_1.copy()
    else:
        frame_prev = None
    return frame_prev, frame_next.copy()


def get_fields(frame_0, frame_1, mesh, cell, dt, dx, dy, dz, rcut=3.0, filter=None):
    r_0 = npx.asarray(frame_0.get_positions())
    r_1 = npx.asarray(frame_1.get_positions())
    r_m = f32(.5) * (r_0 + r_1)
    v_m = (r_1 - r_0) / dt
    masses = npx.asarray(frame_1.get_masses())
    masses_field, velocity_field = build_mean_velocity_field(mesh, r_m, masses, v_m, cell, rcut=rcut, filter=filter)
    density_field = masses_field / (f32(4/3) * npx.pi * npx.power(rcut, 3))
    nan_i, nan_j, nan_k, nanh = npx.where(velocity_field != velocity_field)
    if GPU:
        velocity_field = velocity_field.at[nan_i, nan_j, nan_k, nanh].set(f32(0.))
    else:
        velocity_field[nan_i, nan_j, nan_k, nanh] = f32(0.)
    vorticity_field = compute_vorticity(velocity_field, dx, dy, dz)
    return masses_field, density_field, velocity_field, vorticity_field


def save_fields(path, cx, cy, cz, masses, density, velocity, vorticity, fieldData):
    if fieldData:
        field_data_conv = fieldData.copy()
        for k in field_data_conv.keys():
            try:
                field_data_conv[k] = np.array([field_data_conv[k]], dtype=field_data_conv[k].dtype, order="F")
            except AttributeError:
                field_data_conv[k] = np.array([field_data_conv[k]], dtype=type(field_data_conv[k]), order="F")
    else:
        field_data_conv = None
    save_path = gridToVTK(
        path, np.asarray(cx[1:-1]), np.asarray(cy[1:-1]), np.asarray(cz[1:-1]), 
        cellData = {
            'mass': np.asarray(masses),
            'density': np.asarray(density),
            'v_x': np.asarray(velocity[1:-1, 1:-1, 1:-1, 0]),
            'v_y': np.asarray(velocity[1:-1, 1:-1, 1:-1, 1]),
            'v_z': np.asarray(velocity[1:-1, 1:-1, 1:-1, 2]),
            'velocity magnitude': np.linalg.norm(np.asarray(velocity), axis=-1),
            'vort_x': np.asarray(vorticity[:, :, :, 0]),
            'vort_y': np.asarray(vorticity[:, :, :, 1]),
            'vort_z': np.asarray(vorticity[:, :, :, 2]),
            'vorticity magnitude': np.linalg.norm(np.asarray(vorticity), axis=-1),
            },
        fieldData = field_data_conv
        )
    return save_path


def main():
    input_file_path = args.input
    output_folder = args.output_folder
    trj_file_paths = args.trajectory_dump_files
    specorder = args.lammps_specorder
    discretization_step = args.discretization_step
    discretization_size = args.discretization_size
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
    logger.debug("\t--output-folder:".ljust(28)+f"{output_folder}")
    logger.debug("\t--trajectory-dump-files:".ljust(28)+f"{trj_file_paths}")
    logger.debug("\t--specorder:".ljust(28)+f"{specorder}")
    logger.debug("\t--discretization-step:".ljust(28)+f"{discretization_step}")
    logger.debug("\t--discretization-size:".ljust(28)+f"{discretization_size}")
    logger.debug("\t--range:".ljust(28)+f"{range}")
    logger.debug("\t--r-cut-off:".ljust(28)+f"{rcut}")

    OUTDIR = Path(output_folder)
    OUTDIR.mkdir(exist_ok=True, parents=True)

    if discretization_step:
        discretization_step = np.array([float(i) for i in discretization_step])
    if discretization_size:
        discretization_size = np.array([int(i) for i in discretization_size])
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
    dx, dy, dz, cx, cy, cz, cmesh = get_mesh(cell, N=discretization_size, dxyz=discretization_step, extend=1)

    # Start readings
    N_files = len(trj_file_paths)
    n_frame_read = 0
    n_frame_postp = 0
    if range:
        N_to_pp = int((range[2] -  range[0]) /  range[1])
        logger.info(f"Frame to post-processing {N_to_pp}")
    else:
        N_to_pp = None
        range = [0, -1]
        logger.info(f"Frame to post-processing ALL (unknown)")

    bar_format_1 = '\t{desc:<21.20}{percentage:3.1f}%|{bar:40}{r_bar}'
    bar_format_2 = '\t{desc:<21.20}{percentage:3.1f}%|{bar:40}{r_bar}'
    frame_0, frame_1 = (None, None)
    vtk_times = []
    vtk_paths = []
    out_file_path = os.path.join(OUTDIR, f"fields.csv")
    out_file = open(out_file_path, "w")
    out_file.write(f"{'frame':<14s}{'step':<14s}{'time':<14s}{'v_max':<14s}{'v_min':<14s}{'v_mean':<14s}{'v_std':<14s}{'vort_max':<14s}{'vort_min':<14s}{'vort_mean':<14s}{'vort_std':<14s}\n")
    with tqdm(total=N_files, unit_scale = True, bar_format=bar_format_1, desc='PP files', disable=bool(logger.handlers[0].level < logging.INFO)) as pbar_files:
        with tqdm(total=N_to_pp, unit_scale = True, bar_format=bar_format_2, desc='[collecting]', disable=bool(logger.handlers[0].level < logging.INFO)) as pbar_pp:
            for file_path in trj_file_paths:
                logger.debug(f"Reading {os.path.basename(file_path)}")
                for frame_i in iread_dumb_to_ase(file_path, specorder=specorder):
                    logger.debug(f"Frame read =            {n_frame_read}")
                    logger.debug(f"Frame post-processing = {n_frame_postp// range[1]}")
                    if n_frame_read >= range[0] and (n_frame_read < range[2] or range[2] < 0) :
                        frame_0, frame_1 = update_frames(frame_0, frame_1, frame_i)
                        logger.debug(f"Frame 0 = {frame_0}")
                        logger.debug(f"Frame 1 = {frame_1}")
                        if frame_0 is not None and n_frame_postp % range[1] == 0:
                            logger.debug(f"Post processing frame = {n_frame_postp} ({n_frame_read})")
                            masses_field, density_field, velocity_field, vorticity_field = get_fields(frame_0, frame_1, cmesh, cell_tensor, dt_dump, dx, dy, dz, rcut=rcut, filter=None)
                            step = n_frame_postp // range[1]
                            time = n_frame_postp * dt_dump
                            # field_data = {
                            #     'Time (abs)': n_frame_read * dt_dump,
                            #     'Time': n_frame_postp * dt_dump,
                            #     'frame (abs)': n_frame_read,
                            #     'frame': n_frame_postp,
                            #     'step': step, 
                            # }
                            path = os.path.join(OUTDIR, f"field.{step:06d}")
                            save_path = save_fields(path, cx, cy, cz, masses_field, density_field, velocity_field, vorticity_field, None)
                            vtk_times.append(n_frame_postp * dt_dump)
                            vtk_paths.append(save_path)
                            logger.debug(f"Field saved = {save_path}")
                            
                            velocity_field_mod = npx.linalg.norm(velocity_field, axis=-1)
                            vorticity_field_mod = npx.linalg.norm(vorticity_field, axis=-1)
                            v_max, v_mim, v_mean, v_std = (velocity_field_mod.max(), velocity_field_mod.min(), velocity_field_mod.mean(), velocity_field_mod.std())
                            vort_max, vort_min, vort_mean, vort_std = (vorticity_field_mod.max(), vorticity_field_mod.min(), vorticity_field_mod.mean(), vorticity_field_mod.std())
                            out_file.write(f"{n_frame_read:<14d}{step:<14d}{time:<14.4e}{v_max:<14.4e}{v_mim:<14.4e}{v_mean:<14.4e}{v_std:<14.4e}{vort_max:<14.4e}{vort_min:<14.4e}{vort_mean:<14.4e}{vort_std:<14.4e}\n")
                            
                        n_frame_postp += 1 
                        pbar_pp.update(1)               
                    n_frame_read += 1
                    if n_frame_read > range[2] and range[2] > 0:
                        logger.info(f"Reading stop (end of post-processing interval)")
                        break               
            pbar_files.update(1)
    out_file.close()
    print("\n")
    logger.info(f"Merging...")
    out_path = os.path.join(OUTDIR, f"fields_all")
    g = VtkGroup(out_path)
    for t_, path_ in zip(vtk_times, vtk_paths):
        g.addFile(filepath=path_, sim_time=t_)
    g.save()
    logger.info(f"Saved all into {out_path}")
    logger.info(" END ".center(80, "="))
    
    
if __name__ == '__main__':
    with Profile() as profile:
        main()
    logger.info("PROFILING result:")
    Stats(profile).strip_dirs().sort_stats("cumtime").print_stats("get_fields.py")
    

