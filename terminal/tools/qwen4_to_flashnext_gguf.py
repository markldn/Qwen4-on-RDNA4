#!/usr/bin/env python3
"""tools/qwen4_to_flashnext_gguf.py - re-lay a published Qwen4-35B-A3B GGUF (llama.cpp's fused layout) into the
Flash-Next tensor layout that Strata's pack builder and engine read (build the engine with -DSTRATA_GEOMETRY=q4_lite).

    python tools/qwen4_to_flashnext_gguf.py SHARD1.gguf OUT.gguf [--keep-mtp]

What changes (weights are copied byte for byte, nothing is re-quantized; every split is a row range of one tensor):

  blk.N.hc_{attn,ffn}_down_inject.weight [H, lr+hc]  ->  hc_*_down.weight [H, lr] (first lr rows)
                                                         hc_*_inject.weight [H, hc] (last hc rows)
  blk.N.attn_qkv_gate.weight  [n, qkv+gate]          ->  attn_qkv.weight [n, qkv] (first rows), attn_gate.weight [n, gate]
  blk.N.ssm_beta_alpha.weight [n, 2*v]               ->  ssm_beta.weight [n, v] (first rows), ssm_alpha.weight [n, v]
  the in-file MTP block (blk.<block_count-1>)        ->  dropped (the engine's qwen4exp family counts no in-file MTP layers)
  metadata: block_count, attention.recurrent_layers and attention.compress_ratios lose the MTP entry,
            qwen4exp.nextn_predict_layers and the split.* keys are removed (the output is one standalone file; the
            n-gram table shard is passed to the engine with --ple-gguf), tokenizer.ggml.pre qwen4 -> qwen35 (the
            same pre-tokenizer regex; the Qwen4 README says it uses the Qwen3.5 vocabulary).

The order inside each fused tensor is the one llama.cpp's qwen4exp graph reads (src/models/qwen4exp.cpp, create_merged).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

# gguf-py: `pip install gguf`, or point GGUF_PY at llama.cpp/gguf-py.
if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])

import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

SKIP_KEYS = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture",
             "qwen4exp.nextn_predict_layers"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep-mtp", action="store_true", help="keep blk.<last> (the engine will refuse the file)")
    a = ap.parse_args()

    r = GGUFReader(a.src)
    arch = r.fields["general.architecture"].contents()
    assert arch == "qwen4exp", arch
    block_count = int(r.fields["qwen4exp.block_count"].contents())
    nextn = int(r.fields["qwen4exp.nextn_predict_layers"].contents()) if "qwen4exp.nextn_predict_layers" in r.fields else 0
    trunk = block_count if a.keep_mtp else block_count - nextn
    hc = int(r.fields["qwen4exp.hyper_connection.count"].contents())
    lr = int(r.fields["qwen4exp.hyper_connection.low_rank"].contents())
    n_embd = int(r.fields["qwen4exp.embedding_length"].contents())
    v_heads = int(r.fields["qwen4exp.ssm.time_step_rank"].contents())
    value_dim = int(r.fields["qwen4exp.ssm.inner_size"].contents())
    k_heads = int(r.fields["qwen4exp.ssm.group_count"].contents())
    state = int(r.fields["qwen4exp.ssm.state_size"].contents())
    qkv_rows = 2 * state * k_heads + value_dim          # attn_qkv rows == the GDN conv channels
    print(f"arch {arch}: {block_count} blocks, trunk {trunk}, hc {hc}, low rank {lr}, qkv rows {qkv_rows}, "
          f"gate rows {value_dim}, v heads {v_heads}")

    w = GGUFWriter(a.dst, "qwen4exp", use_temp_file=False)
    for key, fld in r.fields.items():
        if key in SKIP_KEYS or key.startswith("split."):
            continue
        val = fld.contents()
        vtype = fld.types[0]
        sub = fld.types[-1] if vtype == GGUFValueType.ARRAY else None
        if key == "qwen4exp.block_count":
            val = trunk
        elif key in ("qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios"):
            val = list(val)[:trunk]
        elif key == "tokenizer.ggml.pre" and val == "qwen4":
            val = "qwen35"
        w.add_key_value(key, val, vtype, sub)

    plan = []   # (name, ne, type, src_offset, nbytes)

    def piece(t, name, row0, rows):
        ne = [int(x) for x in t.shape]
        row_bytes = t.n_bytes // ne[1]
        assert row_bytes * ne[1] == t.n_bytes
        plan.append((name, [ne[0], rows], t.tensor_type, t.data_offset + row0 * row_bytes, rows * row_bytes))

    for t in r.tensors:
        n = t.name
        if n.startswith("blk."):
            layer = int(n.split(".")[1])
            if layer >= trunk:
                continue
            s = n.split(".", 2)[2]
            pre = f"blk.{layer}."
            if s in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
                which = s.split("_")[1]                                     # attn | ffn
                assert int(t.shape[1]) == lr + hc, (n, list(t.shape))
                piece(t, f"{pre}hc_{which}_down.weight", 0, lr)
                piece(t, f"{pre}hc_{which}_inject.weight", lr, hc)
                continue
            if s == "attn_qkv_gate.weight":
                assert int(t.shape[1]) == qkv_rows + value_dim, (n, list(t.shape))
                piece(t, f"{pre}attn_qkv.weight", 0, qkv_rows)
                piece(t, f"{pre}attn_gate.weight", qkv_rows, value_dim)
                continue
            if s == "ssm_beta_alpha.weight":
                assert int(t.shape[1]) == 2 * v_heads, (n, list(t.shape))
                piece(t, f"{pre}ssm_beta.weight", 0, v_heads)
                piece(t, f"{pre}ssm_alpha.weight", v_heads, v_heads)
                continue
        plan.append((n, [int(x) for x in t.shape], t.tensor_type, t.data_offset, t.n_bytes))

    for name, ne, ttype, off, nbytes in plan:
        w.add_tensor_info(name, list(reversed(ne)), np.dtype(np.float32), nbytes, ttype)
    print(f"{len(r.tensors)} source tensors -> {len(plan)} output tensors")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    f = w.fout[0]
    w.write_padding(f, f.tell())       # the data section starts on the alignment boundary the tensor offsets assume
    data = r.data
    done = 0
    total = sum(p[4] for p in plan)
    t0 = time.time()
    CH = 256 << 20
    for name, ne, ttype, off, nbytes in plan:
        pos = 0
        while pos < nbytes:
            n = min(CH, nbytes - pos)
            f.write(memoryview(data[off + pos: off + pos + n]))
            pos += n
        w.write_padding(f, nbytes)
        done += nbytes
        if done // (4 << 30) != (done - nbytes) // (4 << 30):
            print(f"  {done / 1e9:6.1f} / {total / 1e9:.1f} GB  {done / (time.time() - t0) / 1e6:6.0f} MB/s", flush=True)
    w.close()
    print(f"done: {a.dst} ({pathlib.Path(a.dst).stat().st_size / 1e9:.1f} GB) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
