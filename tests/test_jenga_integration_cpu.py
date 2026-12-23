import os

import pytest
import torch
import torch.nn.functional as F

from conftest import needs_jenga
from test_checkpoints import _fake_release

N_LAYERS, SEQ = 17, 512


def _ref_flash(q, k, v, attention_mask, query_length, is_causal=True, dropout=0.0, position_ids=None, **kw):
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
    return o.transpose(1, 2)


@pytest.fixture(scope="module")
def jenga_model(tmp_path_factory):
    if os.environ.get("JREPRO_SKIP_SLOW") == "1":
        pytest.skip("slow test disabled")
    import jenga.models.modeling_llama as ml
    from transformers import LlamaConfig
    from jrepro.checkpoints import freeze_and_hash_predictor, load_predictor_strict
    from jrepro.models import apply_lora
    ml._flash_attention_forward = _ref_flash
    d = str(tmp_path_factory.mktemp("pred") / "predictor")
    cfg_layers, _ = _fake_release(d, layers=N_LAYERS)
    c = LlamaConfig(hidden_size=4096, intermediate_size=64, num_hidden_layers=N_LAYERS, num_attention_heads=32,
                    num_key_value_heads=32, vocab_size=128, max_position_embeddings=1024)
    c.attn_implementation = "flash_attention_2"
    c.pool_size, c.thresh, c.sparse, c.mlp_cut = 64, 0.4, 0.4, 0.5
    c.predictor_layers = cfg_layers["layers"]
    torch.manual_seed(0)
    m = ml.LlamaForCausalLM(c).float()
    rep = load_predictor_strict(m, d, num_layers=N_LAYERS)
    m, linfo = apply_lora(m, ["q_proj", "k_proj", "v_proj", "o_proj"], lora_seed=42)
    h, n = freeze_and_hash_predictor(m)
    m.config.use_cache = False
    m.enable_input_require_grads()
    m.gradient_checkpointing_enable()
    m.train()
    return m, rep, linfo, h


def _steps(m, recorder, n_steps=2):
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    g = torch.Generator().manual_seed(1)
    losses = []
    for s in range(n_steps):
        recorder.begin_step(s)
        x = torch.randint(0, 128, (1, SEQ), generator=g)
        loss = m(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss))
    return losses


@needs_jenga
def test_fixed_rule_retention_and_checkpoint_dedup(jenga_model):
    from jrepro.checkpoints import predictor_state_hash
    from jrepro.retention import RetentionRecorder
    from jrepro.selection import install, uninstall
    m, rep, linfo, h0 = jenga_model
    assert rep["loaded_tensors"] == 12 * N_LAYERS and rep["bias_tensors"] == 6 * N_LAYERS
    rec = RetentionRecorder(None)
    install(None, rec)
    lora_b0 = {n: p.detach().clone() for n, p in m.named_parameters() if "lora_B" in n}
    losses = _steps(m, rec)
    uninstall()
    assert all(torch.isfinite(torch.tensor(losses)))
    n_blocks = SEQ // 64
    assert [r[:4] for r in rec.rows] == [(s, l, int(n_blocks * 0.4), n_blocks) for s in (0, 1) for l in (15, 16)]
    assert rec.duplicate_calls == 4 and rec.duplicate_mismatch == 0
    assert predictor_state_hash(m) == h0
    unchanged = [n for n, p in m.named_parameters() if "lora_B" in n and torch.equal(p, lora_b0[n])]
    assert not unchanged, f"LoRA parameters without gradient: {unchanged[:4]} ({len(unchanged)})"


@needs_jenga
def test_adaptive_policy_runs_in_model(jenga_model):
    from jrepro.retention import RetentionRecorder
    from jrepro.selection import AdaptivePolicy, install, uninstall
    m, *_ = jenga_model
    pol = AdaptivePolicy(0.9, 0.2, 0.8)
    rec = RetentionRecorder(pol)
    install(pol, rec)
    _steps(m, rec, 1)
    uninstall()
    ks = [r[2] for r in rec.rows]
    assert len(ks) == 2 and all(int(8 * 0.2) <= k <= int(8 * 0.8) for k in ks)
    s = rec.summary()
    assert s["n_steps"] == 1 and s["duplicate_calls_ignored"] == 2


def test_lora_init_identical_regardless_of_prior_rng_use():
    from transformers import LlamaConfig, LlamaForCausalLM
    from jrepro.models import apply_lora
    c = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, vocab_size=50)
    torch.manual_seed(0)
    a = LlamaForCausalLM(c)
    torch.manual_seed(0)
    b = LlamaForCausalLM(c)
    torch.randn(1000)
    _, ia = apply_lora(a, ["q_proj", "k_proj", "v_proj", "o_proj"], 42)
    _, ib = apply_lora(b, ["q_proj", "k_proj", "v_proj", "o_proj"], 42)
    _, ic = apply_lora(LlamaForCausalLM(c), ["q_proj", "k_proj", "v_proj", "o_proj"], 1)
    assert ia["lora_init_sha256"] == ib["lora_init_sha256"] != ic["lora_init_sha256"]
