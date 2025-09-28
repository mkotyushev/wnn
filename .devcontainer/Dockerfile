ARG CUDA_VERSION=12.8.0

# Base CUDA devel image
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04

# Apt-get installs
RUN \
    apt update && \
    apt-get -y install git unzip wget tmux curl libxrender1

# Install Miniconda
RUN \
    wget https://repo.anaconda.com/miniconda/Miniconda3-py311_25.5.1-1-Linux-x86_64.sh && \
    bash Miniconda3-py311_25.5.1-1-Linux-x86_64.sh -b && \
    rm Miniconda3-py311_25.5.1-1-Linux-x86_64.sh

# Add conda path to PATH
ENV PATH="/root/miniconda3/bin:${PATH}"

# Create conda env
RUN conda init bash && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

RUN \
    conda create \
    --name project \
    python=3.11 \
    gcc_linux-64 gxx_linux-64 libgcc \
    -c conda-forge -y

# Update current shell to use env
SHELL ["conda", "run", "-n", "project", "/bin/bash", "-c"]

# Upgrade pip
RUN python -m pip install --upgrade pip

# Install torch & other related deps: 
# - not in requirements.txt because order of install matters
# - torch first due to some dependencies importing torch during install
RUN export CUDA_VERSION_STR=cu$(echo $CUDA_VERSION | sed -e "s/\.//g" -e "s/.$//") && \
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/$CUDA_VERSION_STR

# Set working directory
WORKDIR /workspace/wnn

# Install requirements
COPY requirements.txt .
RUN pip install -r requirements.txt 

# Add repo folder to PYTHONPATH
ENV PYTHONPATH="/workspace/wnn:${PYTHONPATH}"
ARG PYTHONPATH="/workspace/wnn:${PYTHONPATH}"