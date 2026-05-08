<h1 align="center">
  <a href="https://github.com/SakanaAI/sparser-faster-llms">
<img src="figures/logo.png" width="300" /></a><br>
<b>Sparser, Faster, Lighter Transformer Language Models</b><br>
</h1>
<p align="center">
  📚 <a href="https://arxiv.org/abs/2603.23198">[Paper]</a> |
  🤗 <a href="https://huggingface.co/collections/SakanaAI/sparser-faster-lighter-transformers">[Checkpoints]</a>
  🐠 <a href="https://pub.sakana.ai/sparser-faster-llms">[Blog (coming soon)]</a>
</p>

This repository contains the reference code for the paper **Sparser, Faster, Lighter Transformer Language Models**. It includes sparse training code and our custom CUDA kernels designed for H100 GPUs for sparse models, leveraging the TwELL packing format.

## Installation

The repository expects a CUDA 12.8+ environment:

```bash
git clone https://github.com/SakanaAI/sparser-faster-llms.git
cd sparser-faster-llms
bash scripts/install.sh
# or uv
# python -m venv .venv
# source .venv/bin/activate
# bash scripts/install.sh --uv
```

### GB10 / CUDA 13.1

On NVIDIA GB10 (DGX Spark), use the CUDA 13.1 toolkit for local extension builds
and PyTorch's CUDA 13.0 (`cu130`) wheels:

```bash
cd sparser-faster-llms
python -m venv .venv
source .venv/bin/activate

export CUDA_HOME=/usr/local/cuda-13.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=12.1a

bash scripts/install.sh --build-twell
```

On GB10, TwELL selects a CUDA-core dense-to-TwELL gate projection backend
instead of the Hopper WGMMA/TMA D2T backend that CUDA rejects for `sm_121`.
The packed sparse projection kernels are shared with the Hopper path.

The default install path is aimed at benchmarking/demo use and avoids optional
training packages that may need extra platform-specific builds. For full
training dependencies, run:

```bash
bash scripts/install.sh --full
```

FlashAttention is optional on GB10. The original prebuilt wheel was
CUDA 12.8/x86_64-specific, so the installer skips it unless you request a local
source build:

```bash
bash scripts/install.sh --flash-attn
```

## Repo Structure

```text
.
├── accelerate_configs/          # Accelerate + DeepSpeed launch configs
├── benchmark_inference.py       # Minimal torch vs TwELL inference benchmark
├── benchmark_base.py            # Small benchmark helpers
├── cfgs/                        # Hydra configs for model/data/training
├── custom_data/                 # Pretraining dataset utilities
├── custom_models/
│   ├── sparse_models.py         # Sparse model definitions
│   ├── sparse_testing_utils.py  # Sparse -> HF / TwELL conversion helpers
│   └── twell_modules/           # TwELL CUDA kernels
│       ├── matmul_d2t.cu        # Dense-to-TwELL gate proj (Hopper WGMMA/TMA)
│       ├── matmul_d2t_gb10.cu   # Dense-to-TwELL gate proj (GB10 CUDA-core)
│       ├── matmul_t2d*.cu       # TwELL-to-dense kernels
│       ├── matmul_gated_t2d.cu  # Gated TwELL-to-dense fused kernel
│       ├── mlp_twell.cu         # TwELL MLP fused kernel
│       ├── twell.cpp            # C++ extension binding
│       └── twell.py             # Python API and JIT loader
├── demo_data/
│   └── tiny_train.txt           # Tiny corpus for smoke-testing the training pipeline
├── energy_utils.py              # Optional GPU energy measurement helpers
├── launch.sh                    # Main multi-GPU training entrypoint
├── load_dataset.py              # Dataset loading glue
├── requirements-demo.txt        # Lightweight requirements for benchmarking/demo
├── requirements.txt             # Full training requirements
├── scripts/
│   ├── check_gb10_cuda.py       # Preflight CUDA checks and optional TwELL compile
│   └── install.sh               # Installation script (supports --uv, --full, --build-twell, --flash-attn)
├── train.py                     # Hydra training entrypoint
└── trainers/
    └── logging_trainer.py       # Trainer used by the public training path
```

## Roadmap

- [x] Sparse model training code
- [x] TwELL inference kernels
- [ ] Efficient TwELL training kernels

## Inference Benchmarking

We release pretrained sparse checkpoints on the Hugging Face Hub at:

- `SakanaAI/SparseLM0.5B`
- `SakanaAI/SparseLM1B`
- `SakanaAI/SparseLM1.5B`
- `SakanaAI/SparseLM2B`

You can benchmark our kernels against the Hugging Face PyTorch reference with our benchmarking scripts `benchmark_inference.py`, e.g.:

```bash
python benchmark_inference.py \
  --model-path SakanaAI/SparseLM1.5B \
  --batch-size 1 \
  --seq-len 256 \
  --reps 20 \
  --warmup-reps 3 \
  --attn-implementation sdpa \
  --implementations auto \
  --out-csv results/benchmark_inference/SparseLM1.5B_gb10_demo.csv
```

For the original larger benchmark:

```bash
python benchmark_inference.py \
  --model-path SakanaAI/SparseLM1.5B \
  --reps 500 \
  --warmup-reps 5 \
  --out-csv results/benchmark_inference/SparseLM1.5B.csv
```

We provide two implementations of the TwELL kernels: the default `twell` implementation, and a `twell-flex` variant that is expected to be slightly faster in cases of non-uniform sparsity patterns (differences are still expected to be only less than 0.1% overall). You can enable the `twell-flex` variant with the `--flex-kernels` flag, e.g.:

```bash
python benchmark_inference.py \
  --model-path SakanaAI/SparseLM1.5B \
  --reps 500 \
  --warmup-reps 5 \
  --out-csv results/benchmark_inference/SparseLM1.5B-flex.csv
  --flex-kernels
```

To also measure GPU energy during the benchmark loop:

```bash
python benchmark_inference.py \
  --model-path SakanaAI/SparseLM1.5B \
  --reps 500 \
  --warmup-reps 5 \
  --measure-energy \
  --out-csv results/benchmark_inference/SparseLM1.5B_energy.csv
```

You can benchmark your own local sparse models by overriding `--model-path /path/to/local/checkpoint_dir`.

## Training Smoke-Test (GB10 / CPU)

A tiny demo corpus (`demo_data/tiny_train.txt`) lets you verify the full training
pipeline without downloading any dataset. The command below runs 100 steps on a
single GPU with a miniature model config (suitable for any GB10 or H100 node):

```bash
WANDB_MODE=disabled python train.py \
  run_cfg@_global_=sparsity_gated_0p5b \
  model_args.attn_implementation=sdpa \
  report_to=null \
  max_steps=100 num_train_epochs=1 \
  train_batch_size=1 per_device_train_batch_size=1 \
  gradient_accumulation_steps=1 \
  max_seq_length=64 \
  model_custom_config.max_position_embeddings=64 \
  model_custom_config.hidden_size=128 \
  model_custom_config.intermediate_size=256 \
  model_custom_config.sparsity_new_intermediate_size=256 \
  model_custom_config.num_hidden_layers=2 \
  model_custom_config.num_attention_heads=4 \
  model_custom_config.num_key_value_heads=4 \
  dataset_id_or_path=null dataset_local_directory=null \
  +make_dataset_fn.train_file=demo_data/tiny_train.txt \
  validation_split_percentage=20 \
  data_preprocessing_num_workers=1 \
  dataloader_num_workers=0 dataloader_prefetch_factor=null \
  do_eval=false eval_strategy=no \
  save_strategy=no save_final_model=false \
  output_dir=results/smoke_test
```

## Training (Torch)

We provide simple functionality using standard PyTorch for Sparse training:

```bash
./launch.sh <num_gpus> <run_cfg> [zero1|offload|offload_optim] [hydra overrides...]
```

We provide premade Hydra configs to obtain sparse models at different sizes:

- `sparsity_gated_0p5b`
- `sparsity_gated_1b`
- `sparsity_gated_1p5b`
- `sparsity_gated_2b`

For training on H100 GPUs, we recommend the default settings, `zero1` optimization, and no parameter offloading:

```bash
./launch.sh 8 sparsity_gated_1p5b zero1
```

The default logging functionality saves results both locally and to [Weights & Biases](https://wandb.ai/). To disable Weights & Biases logging, please modify the provided configuration files with:

```yaml
report_to: null
```

## Citation

If you find our work or this repository useful and want to cite our paper, you can use the following:

```bibtex
@article{sakanaXnvidia2026sparser,
  title={Sparser, Faster, Lighter Transformer Language Models},
  author={Cetin, Edoardo and Peluchetti, Stefano and Castillo, Emilio and Naruse, Akira and Murakami, Mana and Jones, Llion},
  journal={arXiv preprint arXiv:2603.23198},
  year={2026}
}
```
