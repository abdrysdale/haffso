#! /usr/bin/env sh
set -x

echo "Launching jobs..."
sbatch scripts/sbatch/adan56_dragn_v51_2_ppi.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v51_2_ri.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v13_pi.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v13_ppi.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v13_ri.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v44_pi.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v44_ppi.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v44_ri.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v51_pi.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v51_ppi.sh
sleep 60
sbatch scripts/sbatch/adan56_dragn_v51_ri.sh
echo "Done!"
