"""ATAC peaks -> fixed-length sequences.

Peaks: ENCODE K562 ATAC-seq ENCSR868FGK, pseudoreplicated peaks ENCFF333TAT (GRCh38, narrowPeak).
Genome: UCSC hg38.fa. 200 bp centred on each summit, chr1-22 and chrX. Windows are taken in
order of signalValue and kept if they do not overlap a kept window; windows with N are dropped.
Split by chromosome as in ChromBPNet fold 0: test chr1 chr3 chr6, valid chr8 chr20.

  python prep_peaks.py ENCFF333TAT.bed.gz hg38.fa seqs.npz
"""
import sys
import numpy as np, pandas as pd
from pyfaidx import Fasta

L = 200
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
TEST, VALID = ["chr1", "chr3", "chr6"], ["chr8", "chr20"]

pk = pd.read_csv(sys.argv[1], sep="\t", header=None, usecols=[0, 1, 6, 9], names=["chrom", "start", "signal", "summit"])
pk = pk[pk.chrom.isin(CHROMS)]
pk["s"] = pk.start + pk.summit - L // 2
pk = pk.sort_values("signal", ascending=False)
fa = Fasta(sys.argv[2], as_raw=True, sequence_always_upper=True)

X, chrom, start, signal = [], [], [], []
for c in CHROMS:
    taken = np.zeros(len(fa[c]), bool)
    sub = pk[pk.chrom == c]
    for s, v in zip(sub.s.to_numpy(), sub.signal.to_numpy()):
        if taken[s:s + L].any():
            continue
        seq = fa[c][s:s + L]
        if "N" in seq:
            continue
        taken[s:s + L] = True
        X.append(seq); chrom.append(c); start.append(s); signal.append(v)
    print(c, len(sub), "peaks ->", int(taken.sum()) // L, "windows", flush=True)

X = np.frombuffer("".join(X).encode(), np.uint8).reshape(-1, L)
X = np.searchsorted(np.frombuffer(b"ACGT", np.uint8), X).astype(np.uint8)
chrom = np.array(chrom)
split = np.where(np.isin(chrom, TEST), 2, np.where(np.isin(chrom, VALID), 1, 0)).astype(np.int8)
print("sequences", len(X), "train/valid/test", np.bincount(split))
np.savez_compressed(sys.argv[3], X=X, chrom=chrom, start=np.array(start), signal=np.array(signal, np.float32), split=split)
