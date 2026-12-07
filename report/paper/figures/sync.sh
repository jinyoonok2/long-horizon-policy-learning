#!/bin/sh
# Copy the figures used in the report (PDF) from the PAP project store. Rerun after regenerating them there.
R=/bigtemp/xna8aw/part-aware-policy-learning/artifacts/report_20261204
cd "$(dirname "$0")" || exit 1
for f in fig_door_astar fig_alignment_success fig_pick_diagnosis; do cp "$R/charts/$f.pdf" .; done
for f in fig_chain_episode fig_locator_examples fig_pick_examples; do cp "$R/frames/$f.pdf" .; done
cp "$R/frames/fig_method.png" .  # method diagram cropped from the course presentation (slide 5)
ls fig_* | wc -l
