"""The vLLM engine settings of the audit's sampling (scripts/audit_generate.py), recorded in each manifest.

`dtype` is pinned: vLLM's default, "auto", takes the dtype from the model's config, which for a checkpoint saved with
float32 master weights (trainer flag --master-weights fp32) would be float32. Every sample, base or checkpoint, is
drawn in bfloat16 so that they stay comparable. For the base model this changes nothing: it already samples in bf16.
"""
ENGINE = {"gpu_memory_utilization": 0.85, "max_model_len": 2048, "dtype": "bfloat16"}
