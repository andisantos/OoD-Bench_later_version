FROM nvidia/cuda:13.0.1-runtime-ubuntu22.04

#### Configure non-root user inside docker
ARG USERNAME=andreza.santos
ARG USER_UID=10209
ARG USER_GID=1000

RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    # [Optional] Add sudo support. Omit if you don't need to install software after connecting.
    && apt-get update \
    && apt-get install -y sudo gcc wget vim git libgl1 tmux screen \
    && usermod -aG sudo $USERNAME \
    && echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers
####

# OoD-Bench versions of packages
USER $USERNAME
ENV PATH=/home/$USERNAME/.conda/bin:$PATH
ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS=true

RUN wget --quiet \
    https://repo.anaconda.com/miniconda/Miniconda3-py39_25.7.0-2-Linux-x86_64.sh -O ~/miniconda.sh \
    && bash ~/miniconda.sh -b -p ~/.conda \
    && rm -f ~/miniconda.sh \
    && conda --version \ 
    && python3 --version

RUN conda install pytorch==1.10.2 torchvision==0.11.3 --channel pytorch
RUN conda install wandb --channel conda-forge
RUN conda install numpy==1.26.4 scikit-learn==0.24.2 pillow==11.3.0 
RUN conda install pandas tqdm matplotlib jupyter notebook seaborn pip
RUN conda install python-mnist --channel sorki

RUN pip3 install opencv-python==3.4.18.65 && \
    pip3 install -U "ray[data,train,tune,serve]"
RUN pip3 install scipy==1.5.4
