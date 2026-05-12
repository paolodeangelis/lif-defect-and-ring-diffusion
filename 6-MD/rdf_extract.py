#!/usr/bin/env python

import os, sys, glob
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
from pathlib import Path

import re

from ase import Atoms
from ase.io import write, read, iread
from numpy.random import Generator, PCG64
from tqdm import tqdm
from io import StringIO
from itertools import cycle
    
    
from datetime import datetime
import multiprocessing as mp

TIME_FORMAT = "%H:%M:%S %Z"

def message(msg: str, msg_type: str = "info", add_date: bool = False, **kwargs) -> None:
    """Print on screen useful messages.

    Args:
        msg (str): message to print
        msg_type (str): Optional; type of message
            'error' or 'e'      -- errors messages
            'warning' or 'w'    -- warning messages
            'info' or 'i'       -- info messages
            'debug' or 'd'      -- debug messages

    Returns:
        None

    """
    if add_date:
        msg = f"[{datetime.now().astimezone().strftime(TIME_FORMAT)}] {msg}"

    if msg_type.lower() == "debug" or msg_type.lower() == "d":
        print("\x1b[34m[D]: " + msg + "\x1b[0m", **kwargs)
    elif msg_type.lower() == "info" or msg_type.lower() == "i":
        print("[I]: " + msg, **kwargs)
    elif msg_type.lower() == "warning" or msg_type.lower() == "w":
        print("\x1b[33m[W]: " + msg + "\x1b[0m", **kwargs)
    elif msg_type.lower() == "error" or msg_type.lower() == "e":
        print("\x1b[31m[E]: " + msg + "\x1b[0m", **kwargs)

    return None

def progressbar(percentage: float, info: str = "", screen: int = 100, status: str = "info"):
    if percentage is None:
        percentage = 0.0
    if info != "":
        info = info.strip() + " "
    bar_length = screen - len(info) - 2 - 6
    status_chars = [
        " ",
        "\u258f",
        "\u258e",
        "\u258d",
        "\u258c",
        "\u258b",
        "\u258a",
        "\u2589",
        "\u2588",
    ]
    # if percentage <= 1.:
    #     percentage *= 100
    length = percentage * bar_length / 100
    units = int(length // 1)  # floor of the percentage
    decimal = length % 1  # mantissa of the percentage
    empty = bar_length - units
    full = 1 - int(percentage / 100)
    if status == "success":
        color = "\x1b[32m"
    elif status == "warning":
        color = "\x1b[33m"
    elif status == "danger":
        color = "\x1b[31m"
    else:
        color = "\x1b[0m"
    # Print bar
    text = "{:s}{:s}{:s}\x1b[0m {:4.1f}%".format(
        info,
        color,
        "\u2588" * units + status_chars[int(decimal * 8)] * full + " " * empty,
        percentage,
    )
    return text


def chunkify(file_path, flag=None, lines=None, commets="#", time_indx=-1):
    fileEnd = os.path.getsize(file_path)
    time_0 = None
    time_1 = None
    with open(file_path, 'r') as file_obj:
        chunkEnd = file_obj.tell()
        while True:
            n_read = 0
            chunkStart = chunkEnd
            while True:
                line = file_obj.readline()
                chunkEnd = file_obj.tell()
                if line[0] == commets:
                    chunkStart = file_obj.tell()
                    continue
                if chunkEnd >= fileEnd:
                    break
                if flag:
                    if 'Timestep' in line or (chunkEnd > fileEnd):
                        time_1 = int(line.split()[time_indx])
                        if time_0 is not None:
                            break
                        else:
                            time_0 = time_1
                elif lines:
                    if n_read < lines:
                        if n_read == 0:
                            time_0 = int(line.split()[time_indx])
                            n_read += 1
                        else:
                            n_read += 1
                            continue
                    else:
                        break
                else:
                    raise ValueError("One between `lines` or `flag` inputs has to be feed to the function")
            yield time_0, chunkStart, chunkEnd - chunkStart
            time_0 = time_1
            if chunkEnd >= fileEnd:
                break
            
            
def warmup(file_path, commets="#", time_indx=0):
    #timesteps = []
    #chunkStarts  = []
    #chunkSizes = []
    fileEnd = os.path.getsize(file_path)
    fileRead = 0
    print_enery = 15
    print_i = 0
    with open(file_path, "r") as f_:
        for i, line_ in enumerate(f_):
            if line_[0] == commets:
                continue
            elif line_[0] != commets and i < 5:
                n_lines = int(line_.split()[-1])
                break
            else:
                break
    for i, (timestep_, chunkStart_, chunkSize_) in enumerate(chunkify(file_path, lines=n_lines, commets=commets, time_indx=time_indx)):
        if i == 0:
            N_guess = int(fileEnd * 2) // chunkSize_
            timesteps = np.zeros(N_guess, dtype='uint')
            chunkStarts = np.zeros(N_guess, dtype='uint')
            chunkSizes = np.zeros(N_guess, dtype='uint')
        if i < N_guess:
            timesteps[i] = timestep_
            chunkStarts[i] = chunkStart_
            chunkSizes[i] = chunkSize_
        else:
            timesteps = np.append(timesteps, int(timestep_))
            chunkStarts = np.append(chunkStarts, int(chunkStart_))
            chunkSizes = np.append(chunkSizes, int(chunkSize_))
        #timesteps.append(timestep_)
        #chunkStarts.append(chunkStart_)
        #chunkSizes.append(chunkSize_)
        fileRead = chunkStart_ + chunkSize_
        #print(f'Warming up (Step: {timestep_})', end='\r')
        if print_i % print_enery == 0:
            message(f'Warming up (Step: {timestep_})'.ljust(30) + progressbar(fileRead / fileEnd * 100.0, status='info', screen=70), 
                    msg_type='i', end='\r', flush=True)
        print_i += 1
    #     if i > 2:
    #         break
    # with open(file_path, 'r') as file_obj:
    #     for chunkStart_, chunkSize_ in zip(chunkStarts, chunkSizes):
    #         print(chunkStart_, chunkSize_)
    #         file_obj.seek(chunkStart_)
    #         lines = file_obj.read(chunkSize_)
    #         print(lines)
    return timesteps[:i+1], chunkStarts[:i+1], chunkSizes[:i+1]

def _conv_str(strs):
    out = []
    for s in strs:
        out.append(float(s))
    return out

def read_rdf(lines):
    for i, line in enumerate(lines):  
        line_split = line.split()
        if i == 0 :
            time = int(line_split[0])
            N_bins = int(line_split[1])
        elif i == 1:
            N_data = len(line_split) -1
            rdfs = np.zeros((N_bins, N_data))
            i_bin = int(line_split[0]) -1
            rdfs[i_bin,:] = _conv_str(line_split[1:])
        else:
            i_bin = int(line_split[0]) -1
            rdfs[i_bin,:] = _conv_str(line_split[1:])
    return time, rdfs

def get_chunk_rdfs(file_path, chunkStarts, chunkSizes):
    rdfs = []
    times = []
    with open(file_path, 'r') as file_obj: 
        for chunkStart_, chunkSize_ in zip(chunkStarts, chunkSizes):
            file_obj.seek(chunkStart_)
            lines = file_obj.read(chunkSize_).splitlines()
            _time, _rdfs = read_rdf(lines)
            rdfs.append(
                _rdfs
            )
            times.append(
                _time
            )
            
    rdfs_mean = np.stack(rdfs, axis=0).mean(axis=0)
    times_mean = np.stack(times, axis=0).mean(axis=0)
    return times_mean, rdfs_mean
            
class Blocks:
    def __init__(self, data, k=5, save_first=True):
        self.data = data
        self.k = k
        self.save_first = save_first
        Ndata = len(data) - save_first
        self.N = (Ndata+k-1)//k
        self.limit_inf = k*(Ndata//k)
        
    def __len__(self):
        return self.N + self.save_first
    
    def __call__(self):
        for i in range(self.N):
            if self.save_first and i == 0:
                 yield self.data[i:i+1]
            if (i+1)*self.k+self.save_first < self.limit_inf:
                yield self.data[i*self.k+self.save_first:(i+1)*self.k+self.save_first]
            else:
                yield self.data[i*self.k+self.save_first:]
                
                
def get_rdf_fast(file_path, timesteps, chunkStarts, chunkSizes, cores=2, k=5, mean_point='upper',  save_first=True):
    # compute new timesteps
    time_blocks = Blocks(timesteps, k=k, save_first=save_first)
    timestep_new = np.zeros(len(time_blocks), dtype='float32')
    for i, block in enumerate(time_blocks()):
        if mean_point == 'upper':
            timestep_new[i] = block.max()
        elif mean_point == 'center':
            timestep_new[i] = block.mean()
        elif mean_point == 'lower':
            timestep_new[i] = block.min()
    # compute new q and bondbatrix
    pool = mp.Pool(cores)
    jobs = []
    chunkStarts_blocks = Blocks(chunkStarts, k=k, save_first=save_first) 
    chunkSizes_blocks = Blocks(chunkSizes, k=k, save_first=save_first) 
    message(f'Running jobs '.ljust(35) + progressbar(0.0, status='info', screen=65), 
                msg_type='i', end='\r', flush=True)
    
    for i, (chunkStart_block, chunkSize_block) in enumerate(zip(chunkStarts_blocks(), chunkSizes_blocks())):
        jobs.append( pool.apply_async(get_chunk_rdfs, (file_path, chunkStart_block, chunkSize_block)) )
        message(f'Running jobs (tot: {i+1}, cores used {cores})'.ljust(35) + progressbar(0.0, status='info', screen=65), 
                msg_type='i', end='\r', flush=True)
    # split q and bondmatrix
    N_steps = N_jobs = len(jobs)
    N_jobs_rest = len(jobs)
    q_ti = None
    rdfs_all = []
    time_all = []
    i = 0
    message(f'Get RDF (Jobs remaining: {N_jobs_rest})'.ljust(35) + progressbar(i / N_jobs * 100.0, status='info', screen=65), 
                msg_type='i', end='\r', flush=True)
    # get data
    while N_jobs_rest > 0:
        job = jobs.pop(0)
        time_mean, rdfs_mean = job.get()
        rdfs_all.append(rdfs_mean)
        time_all.append(time_mean)
        i += 1
        N_jobs_rest = len(jobs)
        message(f'Get RDF (waiting {N_jobs_rest} jobs)'.ljust(35) + progressbar(i / N_jobs * 100.0, status='info', screen=65), 
                msg_type='i', end='\r', flush=True)
    #clean up
    rdfs_all = np.stack(rdfs_all, axis=0)
    time_all = np.stack(time_all, axis=0)
    pool.close()
    message('END             '.ljust(35) + progressbar(100, status='success', screen=65), msg_type='i', end='\n', flush=True)
    return timestep_new, time_all, rdfs_all


def get_rdfs(file_path, cores=2, k=5, mean_point='upper',  save_first=False, commets="#", time_indx=0, nlines=None):
    # chunking the file
    timesteps, chunkStarts, chunkSizes = warmup(file_path, commets=commets, time_indx=time_indx)
    # compunte the average bond data
    timestep_new, time_all, rdfs_all = get_rdf_fast(file_path, timesteps, chunkStarts, chunkSizes, 
                                                                 cores=cores, k=k, mean_point=mean_point,  save_first=save_first)
    return timestep_new, time_all, rdfs_all


# =============== MAIN ===============
# Argument parser
parser = argparse.ArgumentParser(
    prog='RDF 2 numpy',
)
parser.add_argument(
    "-i", "--inputs", action="store", type=str, 
    help='path to the RDF LAMMPS file', required=True, nargs='*'
    )
parser.add_argument(
    "-n", "--cores", action="store", type=int, 
    help='number of cores',  default=2,
    )
parser.add_argument(
    "-k", "--windows-size", action='store',
    help='Block average windows size', default=1, type=int
    )
parser.add_argument(
    "-o", "--output-folder", action="store", type=str, 
    help='output folder', default='pp_rdf'
    )


args = parser.parse_args()
rdfs_file_path = sorted( args.inputs )
n_cores = args.cores
windows_size = args.windows_size
output_folder = args.output_folder

message(" STARTS ".center(100, "="), msg_type='i', end='\n', flush=True)
# maing out folder
OUTDIR = Path(output_folder)
OUTDIR.mkdir(exist_ok=True, parents=True)
message(f"Making output folder: {OUTDIR}", msg_type='i', end='\n', flush=True)


for rdf_file in rdfs_file_path:
    file_basename = os.path.basename(rdf_file)
    message(f" convertint `{file_basename}` ".center(100, "-"), msg_type='i', end='\n', flush=True)
    try:
        timestep_new, time_all, rdfs_all = get_rdfs(rdf_file, cores=n_cores, k=windows_size, mean_point='upper',  save_first=True)

        # rdf_all_mean = np.mean(rdfs_all, axis=0)
        out_base_path = os.path.join(OUTDIR, ".".join(file_basename.split(".")[:-1]))
        np.save(out_base_path + ".data.npy", rdfs_all)
        np.save(out_base_path + ".time.npy", timestep_new)
        message(f" extracted data of `{file_basename}` SAVED ".center(100, "-"), msg_type='i', end='\n', flush=True)
    except ValueError:
        message(f" Someting went wrong... check file `{file_basename}` probably is corrupted ", msg_type='e', end='\n', flush=True)
        message(f" file `{file_basename}` skipped ", msg_type='w', end='\n', flush=True)
    print("  "*100)
