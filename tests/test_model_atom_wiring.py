"""Exercise real Qwen3 constructor wiring without importing device dependencies."""
import runpy
import sys
from types import ModuleType, SimpleNamespace


def test_qwen3_binds_selected_attention_and_ffn_in_every_layer(monkeypatch):
    class Module:
        pass

    class Dummy(Module):
        def __init__(self, *args, **kwargs):
            pass

    class Attention(Dummy):
        def __init__(self, *args):
            self.ops = args[-1]

    def install(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    nn = install("torch.nn", Module=Module, ModuleList=list)
    dist = install("torch.distributed", get_world_size=lambda: 1)
    install("torch", nn=nn, distributed=dist, Tensor=object)
    install("transformers", Qwen3Config=SimpleNamespace)
    install("nanoxpu.layers.activation", SiluAndMul=Dummy)
    install("nanoxpu.layers.attention", Attention=Attention)
    install("nanoxpu.layers.layernorm", RMSNorm=Dummy)
    install("nanoxpu.layers.linear", QKVParallelLinear=Dummy,
            MergedColumnParallelLinear=Dummy, RowParallelLinear=Dummy)
    install("nanoxpu.layers.rotary_embedding", get_rope=lambda *a, **kw: Dummy())
    install("nanoxpu.layers.embed_head", VocabParallelEmbedding=Dummy, ParallelLMHead=Dummy)

    qwen = runpy.run_module("nanoxpu.models.qwen3", run_name="_qwen3_atom_test")
    config = SimpleNamespace(hidden_size=8, num_attention_heads=2, num_key_value_heads=1,
                             max_position_embeddings=32, rms_norm_eps=1e-6,
                             intermediate_size=16, hidden_act="silu", vocab_size=32,
                             num_hidden_layers=3, tie_word_embeddings=False)
    attention, ffn = object(), object()
    model = qwen["Qwen3ForCausalLM"](config, attention, ffn)
    other = qwen["Qwen3ForCausalLM"](config, attention, ffn)
    rope = model.model.layers[0].self_attn.rotary_emb
    assert other.model.layers[0].self_attn.rotary_emb is not rope
    config.model_type = "qwen2"
    legacy = qwen["Qwen3ForCausalLM"](config, attention, ffn)
    assert all(not layer.self_attn.qk_norm for layer in legacy.model.layers)
    for index, layer in enumerate(model.model.layers):
        assert layer.layer_id == index
        assert layer.self_attn.attn.ops is attention
        assert layer.ffn_executor is ffn
        assert layer.self_attn.rotary_emb is rope
