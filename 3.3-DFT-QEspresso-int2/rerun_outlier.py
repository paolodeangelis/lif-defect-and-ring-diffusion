import numpy as np
import os
import glob


RESULT_DIR = 'results'

to_restart = np.loadtxt('to_reastart.txt').astype(int)
for id in to_restart:
    print(f"ID: {id:06d}, ", end='')
    try:
        out_dit = glob.glob(os.path.join(RESULT_DIR, f'{id:06d}-*'))[0]
        print("OUT DIR: True, ", end='')
    except IndexError:
        print("OUT DIR: False, ", end='')
        continue
    try:
        out_file = glob.glob(os.path.join(out_dit, '*.end'))[0]
        print("OUT FILE: True, ", end='')
        os.remove(out_file)
        print("REMOVED")
    except IndexError:
        print("OUT FILE: False, ", end='')
        print("SKIPED")
    