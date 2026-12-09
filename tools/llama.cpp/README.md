# Vendored llama.cpp GGUF converter

`convert_hf_to_gguf.py` and `gguf-py/` are copied unmodified from
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) tag `b8763`
(commit `ff5ef8278615a2462b79b50abdf3cc95cfb31c6f`), MIT licensed (see `LICENSE`).
This is the exact version used to produce the `qwen3-reranker-0.6b` and
`decider-0.8b` NPU GGUFs. The script picks up the local `gguf-py/` automatically,
so the PyPI `gguf` package is not needed.

```bash
python3 -m venv .venv-convert
.venv-convert/bin/pip install -r tools/llama.cpp/requirements.txt
.venv-convert/bin/python tools/llama.cpp/convert_hf_to_gguf.py <hf-model-dir> --outtype q8_0 --outfile <out.gguf>
```

See the Models section of the top-level README for the per-model commands.
