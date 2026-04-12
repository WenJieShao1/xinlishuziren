#!/usr/bin/env bash
cd /mnt/ai4s/zhouhaojie/shaowenjie/OpenAvatarChat
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate oac

export CONDA_PREFIX="/home/zhouhaojie/.conda/envs/oac"
export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"

python src/demo.py --config config/chat_with_openai_compatible_musetalk.yaml
#bash /mnt/ai4s/zhouhaojie/zhangxinrui/xinli/run.sh