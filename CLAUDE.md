# CLAUDE.md — MatMul-Free LM

## Project Overview

**MatMul-Free LM** (`mmfreelm`) is a language model architecture that eliminates Matrix Multiplication (MatMul) operations entirely. It implements the HGRN-Bit model — a recurrent architecture using 1.58-bit quantized (BitNet) linear layers — and is fully compatible with the HuggingFace Transformers library.

**Paper:** [MatMul-Free LM (arXiv 2406.02528)](https://arxiv.org/abs/2406.02528)
**Adapted from:** [flash-linear-attention](https://github.com/sustcsonglin/flash-linear-attention)

### Pre-trained Models
| Model | Layers | Hidden Dim | Trained Tokens |
|-------|--------|-----------|----------------|
| [MMfreeLM-370M](https://huggingface.co/ridger/MMfreeLM-370M) | 24 | 1024 | 15B |
| [MMfreeLM-1.3B](https://huggingface.co/ridger/MMfreeLM-1.3B) | 24 | 2048 | 100B |
| [MMfreeLM-2.7B](https://huggingface.co/ridger/MMfreeLM-2.7B) | 32 | 2560 | 100B |

---

## Installation

```bash
# From GitHub (recommended for users)
pip install -U git+https://github.com/ridgerchu/matmulfreellm

# Development install (editable)
pip install -e .
```

### Requirements
- Python >= 3.7
- PyTorch >= 2.0
- Triton >= 2.2
- `einops`
- `transformers` (HuggingFace)
- `ninja`
- CUDA >= 11.6 (for GPU kernels; compute capability 8.0+ for best performance)

### Build Environment Variables
| Variable | Default | Effect |
|----------|---------|--------|
| `FLA_FORCE_BUILD` | `FALSE` | Force rebuild CUDA extensions |
| `FLA_SKIP_CUDA_BUILD` | `TRUE` | Skip CUDA compilation (pure Python fallback) |
| `FLA_FORCE_CXX11_ABI` | `FALSE` | Use C++11 ABI |

---

## Repository Structure

```
matmulfreellm/
├── mmfreelm/                    # Main package
│   ├── __init__.py              # Exports HGRNBitModel, HGRNBitForCausalLM; version = '0.1'
│   ├── utils.py                 # @contiguous decorator for Triton kernel inputs
│   ├── layers/
│   │   ├── __init__.py
│   │   ├── hgrn_bit.py          # HGRNBitAttention — the core recurrent attention layer
│   │   └── utils.py             # Layer utilities
│   ├── models/
│   │   ├── __init__.py          # Exports HGRNBitConfig, HGRNBitModel, HGRNBitForCausalLM
│   │   ├── utils.py             # RecurrentCache (HuggingFace Cache subclass)
│   │   └── hgrn_bit/
│   │       ├── __init__.py
│   │       ├── configuration_hgrn_bit.py  # HGRNBitConfig
│   │       ├── modeling_hgrn_bit.py       # Full model (with norm)
│   │       └── modeling_hgrn_bit_nonorm.py  # Variant without norm
│   ├── modules/
│   │   ├── __init__.py          # Exports: ShortConvolution, FusedCrossEntropyLoss,
│   │   │                        #   LayerNorm, RMSNorm, LayerNormLinear, RMSNormLinear,
│   │   │                        #   FusedRMSNormSwishGate
│   │   ├── activations.py       # swiglu, swiglu_linear functions
│   │   ├── convolution.py       # ShortConvolution, LongConvolution, ImplicitLongConvolution
│   │   ├── feature_map.py       # Feature map utilities
│   │   ├── fused_cross_entropy.py  # FusedCrossEntropyLoss (Triton-backed)
│   │   ├── fused_norm_gate.py   # FusedRMSNormSwishGate (RMSNorm + Swish gate, Triton)
│   │   ├── l2norm.py            # L2 normalization
│   │   ├── layernorm.py         # LayerNorm, RMSNorm, LayerNormLinear, RMSNormLinear
│   │   └── utils.py             # Module utilities
│   └── ops/
│       ├── __init__.py
│       ├── bitnet.py            # BitLinear_Fuse (non-fused reference implementation)
│       ├── fusedbitnet.py       # FusedBitLinear (fused Triton kernel for quant + norm + linear)
│       ├── utils.py             # Op utilities
│       └── hgrn/
│           ├── __init__.py
│           ├── naive.py         # naive_recurrent_hgrn (reference PyTorch, for testing)
│           ├── chunk.py         # Chunked recurrence (not currently used in main model)
│           └── recurrent_fuse.py  # fused_recurrent_hgrn (Triton kernel, used in training/inference)
├── generate.py                  # Example generation script
├── setup.py                     # Package build configuration
├── README.md                    # Project documentation
└── __assets__/                  # Images for README (logo, architecture diagrams)
```

---

## Architecture

### Core Concepts

1. **MatMul-Free:** All matrix multiplications are replaced by 1.58-bit quantized operations (BitNet). Weights are ternary {-1, 0, +1}; activations are quantized to 8-bit integers.

2. **HGRN-Bit:** Based on HGRN2 ("Gated Linear RNNs with State Expansion"). Processes sequences as recurrent states rather than attention matrices, enabling constant memory during generation.

3. **HuggingFace Compatible:** Implements `PreTrainedModel`, `PretrainedConfig`, and `Cache` interfaces for drop-in use with `AutoModel`, `AutoModelForCausalLM`, and the generation API.

### Model Hierarchy

```
HGRNBitForCausalLM          ← CausalLM head (BitLinear lm_head)
└── HGRNBitModel             ← Encoder backbone
    ├── Embedding            ← Token embeddings
    ├── lower_bounds         ← Optional learnable per-layer lower bounds (nn.Parameter)
    ├── HGRNBitBlock × N     ← N transformer-like blocks
    │   ├── RMSNorm          ← Pre-attention norm
    │   ├── HGRNBitAttention ← Recurrent HGRN attention (BitLinear projections)
    │   ├── RMSNorm          ← Pre-MLP norm (fused with residual)
    │   └── HGRNBitMLP       ← Feed-forward (BitLinear with SwiGLU)
    └── RMSNorm              ← Final output norm
```

### HGRNBitAttention (`mmfreelm/layers/hgrn_bit.py`)

The core attention mechanism. Key design decisions:
- **Projections:** `i_proj`, `f_proj`, `g_proj`, `o_proj` are all `FusedBitLinear`
- **Recurrence mode:** Only `fused_recurrent` is supported (Triton kernel)
- **Optional short conv:** `use_short_conv=True` adds a causal conv1d before projections
- **Lower bound gating:** `f = lower_bound + (1 - lower_bound) * sigmoid(f)` for layers > 0
- **State:** Recurrent hidden state of shape `[batch, num_heads, head_dim]`

Forward pass data flow:
```
hidden_states
  → [optional: ShortConvolution]
  → i_proj (BitLinear) → input gate (i)
  → f_proj (BitLinear) → forget gate (f = sigmoid)
  → i = swiglu(i, 1 - f)          # input modulated by forget gate
  → fused_recurrent_hgrn(i, f)    # Triton recurrent kernel
  → g_proj (BitLinear) → g
  → FusedRMSNormSwishGate(g, recurrent_output)  # gated normalization
  → o_proj (BitLinear)
```

### Quantization (`mmfreelm/ops/fusedbitnet.py`)

**`BitLinear`** (base class, pure PyTorch):
- Applies `RMSNorm` to input
- Quantizes activations to 8-bit per-token: `scale = 127 / max(|x|); y = round(x * scale) / scale`
- Quantizes weights to 1.58-bit per-tensor: `scale = 1 / mean(|w|); u = round(w * scale).clamp(-1,1) / scale`
- Uses Straight-Through Estimator (STE) via `.detach()` for gradient flow

**`FusedBitLinear`** (production, Triton-fused):
- Fuses RMSNorm + quantization into a single Triton kernel (`_layer_norm_fwd_quant_kernel`)
- Reduces memory bandwidth vs sequential PyTorch ops
- Used throughout the model by default (aliased as `BitLinear` in import)

### HGRN Recurrent Kernel (`mmfreelm/ops/hgrn/recurrent_fuse.py`)

`fused_recurrent_hgrn(x, g, initial_state, output_final_state)`:
- **Forward:** `h_t = g_t * h_{t-1} + x_t` (elementwise, no MatMul)
- **Input shape:** `[batch, heads, seq_len, head_dim]`
- Autotuned over block sizes (BD=32/64/128) and warp counts
- Supports initial state for KV-cache style generation
- Reference (non-fused) implementation in `mmfreelm/ops/hgrn/naive.py` for correctness testing

### RecurrentCache (`mmfreelm/models/utils.py`)

Subclass of HuggingFace `Cache`. Stores one tensor per layer (the recurrent hidden state) instead of key/value pairs. Handles legacy tuple format via `from_legacy_cache()` / `to_legacy_cache()`.

---

## Configuration (`HGRNBitConfig`)

Key parameters and their defaults:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `vocab_size` | 32000 | Vocabulary size |
| `hidden_size` | 2048 | Model hidden dimension |
| `num_hidden_layers` | 24 | Number of HGRN blocks |
| `attn_mode` | `"fused_recurrent"` | Only `"fused_recurrent"` is supported |
| `num_heads` | 1 | Number of recurrent heads |
| `expand_ratio` | 1 | Hidden dim expansion for attention |
| `use_short_conv` | `False` | Add causal conv1d before projections |
| `conv_size` | 4 | Kernel size for short convolution |
| `share_conv_kernel` | `True` | Share conv weights across i/f projections |
| `use_lower_bound` | `True` | Learnable per-layer forget gate lower bounds |
| `hidden_ratio` | 4 | MLP intermediate size ratio |
| `intermediate_size` | auto | MLP intermediate size (overrides hidden_ratio) |
| `hidden_act` | `"swish"` | MLP activation function |
| `rms_norm_eps` | 1e-6 | RMSNorm epsilon |
| `fuse_cross_entropy` | `True` | Use Triton-fused cross entropy loss |
| `initializer_range` | 0.02 | Weight initialization std |

---

## Usage

### Initialize from Config

```python
from mmfreelm.models import HGRNBitConfig
from transformers import AutoModel

config = HGRNBitConfig()
model = AutoModel.from_config(config)
```

### Load Pre-trained Model

```python
import mmfreelm  # Must import to register model type with AutoModel
from transformers import AutoModelForCausalLM, AutoTokenizer

name = 'ridger/MMfreeLM-1.3B'
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name).cuda().half()
```

### Generation

```python
input_prompt = "In a shocking finding, scientist discovered"
input_ids = tokenizer(input_prompt, return_tensors="pt").input_ids.cuda()
outputs = model.generate(input_ids, max_length=32, do_sample=True, top_p=0.4, temperature=0.6)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True)[0])
```

> **Important:** Always `import mmfreelm` before using `AutoModel`/`AutoModelForCausalLM`. This registers `HGRNBitConfig` and `HGRNBitForCausalLM` with the HuggingFace auto-class registry.

> **Note:** Set `TOKENIZERS_PARALLELISM=false` to avoid tokenizer parallelism warnings (see `generate.py`).

---

## Development Conventions

### Code Style
- All files begin with `# -*- coding: utf-8 -*-`
- Type hints used throughout (from `typing` module)
- `__future__` annotations enabled (`from __future__ import annotations`)
- No external linter configuration present; follow PEP 8

### Triton Kernels
- All GPU-accelerated ops use Triton JIT kernels (not CUDA C++)
- Kernels use `@triton.autotune` for automatic warp/block tuning
- Kernel inputs must be contiguous — use the `@contiguous` decorator from `mmfreelm/utils.py`
- Custom `torch.autograd.Function` classes wrap each kernel pair (forward + backward)
- Kernels are tested by running the containing module as `__main__` (see `recurrent_fuse.py`)

### Quantization Pattern
When adding new quantized linear layers, follow this pattern:
1. Apply RMSNorm to the input (per the BitNet design)
2. Quantize activations per-token (8-bit)
3. Quantize weights per-tensor (1.58-bit / ternary)
4. Apply STE: `x_quant = x + (quant(x) - x).detach()`
5. Use `FusedBitLinear` to fuse steps 1-3 into a single Triton kernel

### Model Registration
To register a new model type with HuggingFace AutoClasses, add entries in the model's `__init__.py` and ensure `AutoConfig.register()` / `AutoModel.register()` are called. The current `hgrn_bit` type is registered via the `model_type = 'hgrn_bit'` attribute in `HGRNBitConfig`.

### Weight Initialization
- Linear/Conv1d/BitLinear: `normal_(mean=0, std=config.initializer_range)`
- Embeddings: `normal_(mean=0, std=config.initializer_range)`
- Residual projections (`o_proj.weight`, `down_proj.weight`): scaled by `1/sqrt(2 * num_hidden_layers)` (GPT-2 scheme)
- HGRNBitAttention internals: `xavier_uniform_(gain=2**-2.5)`

### Gradient Checkpointing
Supported via `HGRNBitPreTrainedModel.supports_gradient_checkpointing = True`. Enable with `model.gradient_checkpointing_enable()`. Incompatible with `use_cache=True` during training.

---

## Key Implementation Notes

1. **No `past_key_values` manipulation in generation:** The `generate()` method overrides the base to catch `AttributeError` on `past_key_values` and provide a helpful message. Beam search and other strategies that manipulate KV-cache directly are not supported.

2. **Left-padding handling:** In `HGRNBitAttention.forward()`, if `attention_mask` is provided, input gates are masked: `i = i.mul_(attention_mask.unsqueeze(-1))`.

3. **Recurrent state initialization:** `HGRNBitAttention.init_state(batch_size)` returns zero-initialized state tensors. Called in `HGRNBitModel.forward()` when `use_cache=True` and no prior state exists.

4. **MLP intermediate size:** Automatically computed as `int(hidden_size * hidden_ratio * 2/3)` rounded up to nearest multiple of 256. This ensures the SwiGLU-style gated MLP has the right parameter count.

5. **Lower bounds:** When `use_lower_bound=True`, the model learns `lower_bounds` (shape `[num_layers, hidden_size]`). Applied through softmax + cumsum to ensure monotonically increasing lower bounds across layers.

6. **`modeling_hgrn_bit_nonorm.py`:** An alternative model variant that skips certain normalization steps. Not the default; use `modeling_hgrn_bit.py` unless specifically targeting the no-norm variant.

---

## Testing / Verification

No formal test suite exists. Individual ops can be verified by running them as scripts:

```bash
# Test and benchmark fused recurrent HGRN kernel
python -m mmfreelm.ops.hgrn.recurrent_fuse

# This compares naive vs Triton output and prints gradients diff + performance benchmarks
```

This requires a CUDA GPU with sufficient memory.

---

## Common Tasks for AI Assistants

### Adding a New Module
1. Create file in `mmfreelm/modules/` or `mmfreelm/ops/`
2. Export from the appropriate `__init__.py`
3. Follow the `# -*- coding: utf-8 -*-` file header convention
4. If adding a Triton kernel, wrap in a `torch.autograd.Function` and apply the `@contiguous` decorator

### Modifying the Attention Layer
- The attention layer is in `mmfreelm/layers/hgrn_bit.py:HGRNBitAttention`
- The recurrent kernel is in `mmfreelm/ops/hgrn/recurrent_fuse.py`
- Always test kernel changes against `naive.py` reference

### Adding a New Model Variant
1. Create `mmfreelm/models/<model_name>/` directory
2. Add `configuration_<model_name>.py` with `PretrainedConfig` subclass (set `model_type`)
3. Add `modeling_<model_name>.py` with `PreTrainedModel` subclass
4. Export from `mmfreelm/models/__init__.py`
5. Export from `mmfreelm/__init__.py`

### Changing Quantization Behavior
- `activation_quant()` and `weight_quant()` in `mmfreelm/ops/fusedbitnet.py` are the reference implementations
- The Triton kernel `_layer_norm_fwd_quant_kernel` is the fused production version
- Both forward and backward kernels must be updated together

### Using the Model for Fine-tuning
The model is compatible with standard HuggingFace training pipelines. Key considerations:
- Use `fuse_cross_entropy=True` (default) for memory-efficient training
- Enable `gradient_checkpointing` for long sequences
- `use_cache` is automatically disabled during training
