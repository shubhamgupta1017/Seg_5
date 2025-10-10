to start the env:- pyenv activate referdino-py311

donwload this in ckpt dir
https://huggingface.co/liangtm/referdino/blob/main/ryt_mevis_swinb.pth

download these wieghts in pretrained dir
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth

//to inference 
python demo_video.py --video test_vid.mp4  --text "playing cat" -ckpt ckpt/ryb_mevis_swinb.pth


nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2023 NVIDIA Corporation
Built on Fri_Jan__6_16:45:21_PST_2023
Cuda compilation tools, release 12.0, V12.0.140
Build cuda_12.0.r12.0/compiler.32267302_0

print(torch.__version__)   2.5.1+cu121

print(torch.version.cuda) 12.1


//install pyAv
//setup python -m pip install ruamel.yaml
