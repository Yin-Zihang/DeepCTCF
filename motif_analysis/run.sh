#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
version=$(fimo --version 2>&1)
if [[ "$version" != "5.4.1" ]]; then
    echo "Expected FIMO 5.4.1; found $version" >&2
    exit 1
fi
work=$(mktemp -d "$root/run.XXXXXX")
echo "Output directory: $work"
cd "$work"
mkdir -p fimo/5e-2
python "$root/scripts/4_get_fasta_4fimo.py"
cd fimo
scan() {
    fimo --max-stored-scores 1000000 --thresh 5e-2 \
        --o "5e-2/$1" "$root/matrices/$2" "$3"
}
scan motif1 motif1_7.meme all.fasta
scan motif2_41 motif2_41.meme 41_full.fasta
scan motif2_42 motif2_42.meme 42_full.fasta
scan motif3_2Round motif3_2Round.meme all.fasta
python "$root/scripts/3_cluster_merge.py"
cd "$work"
python "$root/scripts/6_Class_group.py" > affinity_groups.txt
python "$root/scripts/validate.py" "$root/expected/final_split_to_12_groups_motif.csv" \
    fimo/final_split_to_12_groups_motif.csv > validation.txt
cat validation.txt
