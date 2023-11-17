#! /usr/bin/env sh
set -x

echo "Launching jobs..."
sbatch scripts/sbatch/adan56_dragn_v44_pi.sh
sleep 3
sbatch scripts/sbatch/adan56_dragn_v44_ppi.sh
sleep 3
sbatch scripts/sbatch/adan56_dragn_v44_ri.sh
sleep 3
sbatch scripts/sbatch/adan56_dragn_v44_2_pi.sh
sleep 3
sbatch scripts/sbatch/adan56_dragn_v44_2_ppi.sh
sleep 3
sbatch scripts/sbatch/adan56_dragn_v44_2_ri.sh
echo "Done!"
