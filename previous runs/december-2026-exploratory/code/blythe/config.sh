
export PYTHON_MODULE="Python/3.10.8-GCCcore-12.2.0"

export WORK_ROOT="$CLUSTER_HOME"

export REPO_DIR="$WORK_ROOT/sls/Jenga-AE"

export VENV_DIR="$WORK_ROOT/venvs/jenga"

export XDG_CACHE_HOME="$WORK_ROOT/.cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"

export GPU_TAG="l40"

export HF_HOME="$REPO_DIR/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
