"""Compare one motif label per unique oriented probe sequence."""
import csv
import sys
from collections import Counter


def labels(path):
    result = {}
    with open(path, newline='') as source:
        for row in csv.DictReader(source):
            seq = row['seq']
            if seq in result:
                raise ValueError(f'Duplicate sequence in {path}: {seq}')
            result[seq] = row['motifCombination']
    return result


expected, observed = map(labels, sys.argv[1:])
shared = expected.keys() & observed.keys()
missing = len(expected.keys() - shared)
extra = len(observed.keys() - shared)
changed = sum(expected[s] != observed[s] for s in shared)
print(f'Matched labels: {len(shared)-changed}/{len(expected)}')
print(f'Missing sequences: {missing}; extra sequences: {extra}; changed labels: {changed}')
for label, count in sorted(Counter(observed.values()).items()):
    print(label, count, sep='\t')
if not expected or missing or extra or changed:
    sys.exit('Validation failed; see validation.txt in the run directory.')
