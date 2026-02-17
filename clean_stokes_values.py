#!/usr/bin/env python3
"""
Extract pulse-integrated polarization fractions (L/I, V/I) from .spcal archives
using pdv -F -x -S -o save, robust to weird first columns.
"""

import os
import glob
import subprocess
import re

input_dir = "./"        # folder with .spcal files
output_csv = "polarization_stats.csv"
pdv_cmd = "pdv"             # or full path inside container

files = sorted(glob.glob(os.path.join(input_dir, "*.spcal")))
if not files:
    print(f"No .spcal files found in {input_dir}")
    exit(1)

print(f"Found {len(files)} .spcal files")

with open(output_csv, "w") as f_out:
    f_out.write("filename,MJD,L/I,V/I\n")

    for f in files:
        try:
            # Run pdv -F -x -S -o save
            process = subprocess.Popen(
                [pdv_cmd, "-F", "-x", "-S", "-o", "save", f],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            stdout, stderr = process.communicate()

            stdout = stdout.decode("utf-8", errors="ignore")
            stderr = stderr.decode("utf-8", errors="ignore")

            if process.returncode != 0:
                print(f"ERROR running pdv on {f}:\n{stderr}")
                continue

            found = False
            for line in stdout.splitlines():
                line = line.strip()
                if not line or line.lower().startswith("file"):
                    continue

                # Extract all floats from the line
                floats = re.findall(r"-?\d+\.\d+", line)
                if len(floats) >= 5:
                    # Take last 5 floats: MJD, Freq, L/I, V/I, |V|/I
                    mjd = floats[-5]
                    l_over_i = floats[-3]
                    v_over_i = floats[-2]
                    f_out.write(f"{os.path.basename(f)},{mjd},{l_over_i},{v_over_i}\n")
                    found = True
                    break

            if not found:
                print(f"WARNING: No valid numeric line found for {f}")

        except Exception as e:
            print(f"ERROR processing {f}: {e}")

print(f"Done. Polarization fractions saved to {output_csv}")

