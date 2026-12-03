# CTCF motif scanning and classification

Reproduce the per-probe motif annotations used in the MpEMSA-seq analysis. Four FIMO scans produce candidate hits. The classifier retains hits on the forward strand of each oriented probe at the positions listed below. Scanning all four matrices anywhere within a peak-centered window measures a different quantity.

## Run

From the DeepCTCF repository root, run the following in Bash on Linux (or in a Linux environment under WSL on Windows). The motif workflow uses its own Conda environment.

```bash
cd motif_analysis
conda env create -f environment.yml
conda activate ctcf-motif
bash run.sh
```

Each invocation creates a fresh `run.XXXXXX/` directory and prints its path. The Bash entry point records the exact four FIMO commands. Each uses MEME Suite 5.4.1, a p-value threshold of 0.05 and a maximum of 1,000,000 stored scores. Run directories preserve intermediate FASTAs, FIMO hit tables and final outputs for inspection.

## Files and steps

| Path | Role |
|---|---|
| data/final_split_to_12_groups.bed | Study-specific input with group, genomic position, encoded probe sequence and scores, replicate scores and strand. Keep the header and row order for historical sequence IDs. |
| data/final_split_to_12_groups.tsv | Companion table of sequences and affinities supplied for reference. The workflow reads the BED. |
| scripts/4_get_fasta_4fimo.py | For probes designated 41 bp, removes the first base before strand normalization. Reverse-complements negative-strand probes, keeps the first record per unique oriented sequence and uses the original BED line number as the FASTA ID. |
| matrices/ | The four MEME-format matrices used below. |
| scripts/3_cluster_merge.py | Filters FIMO hits, combines motif calls and writes the per-probe CSV, BED and class-specific FASTAs. |
| scripts/6_Class_group.py | Summarizes class counts by affinity group from the newly generated CSV. |
| expected/final_split_to_12_groups_motif.csv | Historical reference labels for the 118,395 unique probes; used only for validation. |
| scripts/validate.py | Checks sequence-set equality, uniqueness and exact label agreement against the historical CSV. A mismatch returns a nonzero exit status. |

The input contains 120,794 records. Deduplication removes 2,399 records and yields 65,178 probes of 41 bp and 53,217 probes of 42 bp.

## Scan inputs and positional rules

Coordinates are 1-based, relative to the oriented sequence. All accepted intervals are on its positive strand. FIMO scans the complete input sequence; the classifier applies the positional filter afterward.

| Matrix | FASTA | Accepted interval (41 bp) | Accepted interval (42 bp) |
|---|---|---|---|
| motif1_7.meme | all.fasta | 15–33 | 16–34 |
| motif2_41.meme | 41_full.fasta | 1–9 (motif-2) | — |
| motif2_42.meme | 42_full.fasta | — | 1–9 (motif-2′) |
| motif3_2Round.meme | all.fasta | 34–41 | 35–42 |

The two upstream matrices are applied to separate length groups. The upstream-to-core spacing is 5 bp in the 41-bp group and 6 bp in the 42-bp group.

## Expected results

The main output is `run.XXXXXX/fimo/final_split_to_12_groups_motif.csv`. Read the class from its `motifCombination` column. The six classes containing motif-1 account for 118,008 probes.

| CSV label | Number of probes |
|---|---:|
| motif123 | 4,440 |
| motif12 | 22,447 |
| motif12'3 | 3,183 |
| motif12' | 15,681 |
| motif13 | 13,260 |
| motif1 | 58,997 |

The other 387 probes have labels motif23 (18), motif2'3 (16), motif2 (127), motif2' (62), motif3 (40) or None (124). Across all probes, 7,623/118,395 (6.44%) contain a qualifying core, upstream and downstream motif.

Inspect `validation.txt` in the run directory for the number of matched labels, missing/extra sequences and changed labels. Full agreement gives 118,395 matched labels and zero differences in all three categories. The group summaries are in `affinity_groups.txt`.
