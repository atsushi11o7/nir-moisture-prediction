FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive

ENV PIP_ROOT_USER_ACTION=ignore \
    PYTHONPATH=/workspace \
    PATH=/opt/venv/bin:/root/.local/bin:${PATH}

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    curl \
    ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# GitHub CLI (公式リポジトリから)
RUN mkdir -p -m 755 /etc/apt/keyrings \
 && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
      -o /etc/apt/keyrings/githubcli-archive-keyring.gpg \
 && chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
      > /etc/apt/sources.list.d/github-cli.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends gh \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# venv 作成
RUN python3 -m venv /opt/venv

# Python パッケージ
RUN pip install --upgrade pip \
 && pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install \
      "numpy>=1.26" \
      "pandas>=2.2" \
      "scipy>=1.12" \
      "scikit-learn>=1.5" \
      "hydra-core>=1.3" \
      "omegaconf>=2.3" \
      "wandb>=0.17" \
      "lightgbm>=4.3" \
      "xgboost>=2.1" \
      "catboost>=1.2" \
      "optuna>=3.6" \
      "matplotlib>=3.8" \
      "seaborn>=0.13" \
      "plotly>=5.18" \
      "jupyterlab>=4.0" \
      "ipykernel>=6.29" \
      "ipywidgets>=8.1" \
      "tqdm>=4.66" \
      "joblib>=1.3" \
      "pyts>=0.13"

RUN python -m ipykernel install \
    --name nir-moisture-prediction-dev \
    --display-name "Python (nir-moisture-prediction-dev)" \
    --sys-prefix

# Claude Code
RUN curl -fsSL https://claude.ai/install.sh | bash

CMD ["bash"]