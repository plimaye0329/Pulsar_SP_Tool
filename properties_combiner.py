#!/usr/bin/env python3

import argparse
import csv


def read_csv(filename):
    with open(filename, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def read_txt(filename):
    with open(filename) as f:
        lines = [line.strip() for line in f if line.strip()]

    header_line = lines[0]
    if not header_line.startswith("#"):
        raise ValueError("TXT file header must start with '#'")

    header = header_line.lstrip("#").split()
    rows = [line.split() for line in lines[1:]]

    return header, rows


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Append CSV and TXT files column-wise into one text file. "
            "Rows are matched by order and truncated to the shorter file."
        )
    )

    parser.add_argument("csv_file", help="Input CSV file (with header)")
    parser.add_argument("txt_file", help="Input TXT file (header starts with '#')")
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Output filename for combined table"
    )

    args = parser.parse_args()

    csv_header, csv_rows = read_csv(args.csv_file)
    txt_header, txt_rows = read_txt(args.txt_file)

    n_csv = len(csv_rows)
    n_txt = len(txt_rows)
    n_rows = min(n_csv, n_txt)

    if n_csv != n_txt:
        print(
            f"Warning: Row count mismatch "
            f"(CSV: {n_csv}, TXT: {n_txt}). "
            f"Using first {n_rows} rows."
        )

    combined_header = csv_header + txt_header

    with open(args.output, "w") as out:
        out.write("# " + " ".join(combined_header) + "\n")

        for i in range(n_rows):
            out.write(" ".join(csv_rows[i] + txt_rows[i]) + "\n")


if __name__ == "__main__":
    main()

