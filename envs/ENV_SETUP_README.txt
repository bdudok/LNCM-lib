# Description of installation process

# The main env (lncm, including suite2p for motion correction) is built with uv: see installation.md in the repo root.
# This file describes envs for other tools.

# For deeplabcut, we need a separate env (on GPU system with NVIDIA CUDA installed):
-clone DLC repo
-cd to repo root
conda env create -f DEEPLABCUT.yaml	
conda activate DEEPLABCUT
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
python -m deeplabcut

# For treadmill (PyControl_LNCM)
the lncm env does not work for this (gui written for an older pyqtgraph binding),
 use the default PyControl installation and add zmq if necessary