#!/bin/bash
# On the GPU: puts trousers on with NeDO, from ppf's sewn cloth, or tests NeDO against the textbook. In the folder of the files (send_nedo.py):
#   bash nedo_job.sh wear       job.npz, sewn.npz (the film of the sewing) and fabric.json -> worn.npz
#   bash nedo_job.sh tests      nedo_tests.py as it is, and with each planted fault, which must fail
# What it says goes into trial.txt. NeDO, warp and torch are pinned: another version is another solver.
cd "$(dirname "$0")" || exit 1
out=/content/out; mkdir -p $out; log=$out/trial.txt
say() { echo "[$(date +%T)] $*" | tee -a $log; }
keep() { grep -vE "^(Module [^ ]+ [^ ]+ load|Warp |   |Kernel)" | cut -c1-400 | tee -a $log; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee -a $log
export CUDA_VISIBLE_DEVICES=0 NEDO=/content/nedo_src PYTHONUNBUFFERED=1
keep_all() { [ -d /kaggle/working ] && cp -r $out/. /kaggle/working/; }      # Kaggle gives back this folder, Modal the other
trap keep_all EXIT
say setup
WARP="warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
pip install -q uv > /dev/null 2>&1; uv venv -q --python 3.14 /content/nv 2>&1 | tail -3
uv pip install -q --python /content/nv/bin/python --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
  torch==2.14.1+cu126 numpy==2.5.3 scipy==1.18.1 PyYAML==6.0.3 trimesh==5.1.1 smplx==0.1.28 "$WARP" 2>&1 | tail -5 | tee -a $log
git clone -q https://github.com/zhojyu/nedo $NEDO && git -C $NEDO checkout -q 7fdfb8c074c44d8257089f992e37cb431ed58933 || { say "NeDO did not come"; exit 1; }
run() { timeout 700 /content/nv/bin/python "$@" 2>&1 | keep; return "${PIPESTATUS[0]}"; }
code=0
if [ "$1" = wear ]; then
  say wear; run nedo_wear.py job.npz sewn.npz fabric.json $out/worn.npz || code=1
else
  say tests; run nedo_tests.py 0 || code=1
  for f in bend stretch rest slack stuck; do
    say "planted fault: $f"
    FAULT=$f run nedo_tests.py 0; got=$?      # 9: it ran and an answer was off. A crash or a timeout proves nothing
    [ $got = 9 ] || { say "the fault $f was not caught (exit $got)"; code=1; }
  done
fi
say "end, exit $code"
exit $code
