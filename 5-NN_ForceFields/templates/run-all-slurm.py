#! /bin/env python3

import os
import glob
import subprocess
import argparse

def run_slurm_scripts(folder_path, pattern):
    # Search for all matching slurm files in the folder
    slurm_files = glob.glob(os.path.join(folder_path, pattern))
    
    if not slurm_files:
        print("No matching SLURM scripts found in the specified folder.")
        return
    
    # Sort the SLURM files
    slurm_files.sort()
    
    for slurm_file in slurm_files[::-1]:
        # Construct the sbatch command
        sbatch_command = f"sbatch {slurm_file}"
        
        print(f"Running SLURM script: {slurm_file}")
        
        try:
            # Run the sbatch command using subprocess
            subprocess.run(sbatch_command, shell=True, check=True)
            print("Script submitted successfully.")
        except subprocess.CalledProcessError as e:
            print(f"Error submitting script: {e}")
        
        print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search for and run SLURM scripts in a folder.")
    parser.add_argument("-f", "--folder_path", help="Path to the folder containing SLURM scripts", default='.', type=str)
    parser.add_argument("-p", "--pattern", help="Pattern to match SLURM script filenames (e.g., '*.slurm')", type=str,  required=True)
    
    args = parser.parse_args()
    
    run_slurm_scripts(args.folder_path, args.pattern)
