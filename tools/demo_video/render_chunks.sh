#!/usr/bin/env bash
# usage: render_chunks.sh EPISODE_DIR SCENE_DIR OUTPUT_DIR CHUNKS [extra render args]
set -euo pipefail
E=$1; S=$2; O=$3; C=$4; shift 4
cd "$(dirname "$0")/../.."
source env.sh >/dev/null 2>&1
export PYTHONPATH="$PWD" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json OMP_NUM_THREADS=2 LP_NUM_THREADS=2
T=$(python3 -c "import json;print(json.load(open(json.load(open('$E/receipt.json'))['case_path']))['target'])")
N=$(python3 -c "import json;print(sum(1 for _ in open('$E/privileged/truth.jsonl')))")
mkdir -p "$O"
step=$(( (N + C - 1) / C ))
for ((i=0; i<C; i++)); do
  a=$((i*step)); b=$(( (i+1)*step < N ? (i+1)*step : N ))
  "$PART_PYTHON" -m tools.demo_video.render_states --scene "$S" --episode "$E" --target "$T" \
    --output "$O/part_$(printf %02d $i).mp4" --rows "$a:$b:1" "$@" > "$O/part_$(printf %02d $i).log" 2>&1 &
done
wait
ls "$O"/part_*.mp4 | sed 's/^/file /' > "$O/parts.txt"
"$($PART_PYTHON -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" -y -loglevel error -f concat -safe 0 -i "$O/parts.txt" -c copy "$O/states.mp4"
echo "done $N states -> $O/states.mp4"
