FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget build-essential libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /molgpt

RUN pip install --no-cache-dir torch --extra-index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir \
    rdkit \
    pandas \
    numpy \
    tqdm \
    matplotlib \
    seaborn \
    scikit-learn \
    wandb \
    git+https://github.com/molecularsets/moses.git

ENV WANDB_MODE=disabled

CMD ["bash"]
