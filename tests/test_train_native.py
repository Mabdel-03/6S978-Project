"""sft.train_native loss: recipe v1 (weights 1/1) equals HF's causal-LM loss; recipe v2 weights the label token."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=101, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()


def test_v1_equals_hf_loss_and_v2_weights_label():
    from dnaharness.sft.train_native import weighted_loss
    m = _tiny()
    T, n_t = 30, 8
    x = torch.randn(1, T, 32)
    tgt = torch.randint(0, 101, (n_t,))
    y = torch.cat([torch.full((T - n_t,), -100), tgt]).unsqueeze(0)
    is_label = torch.zeros(n_t, dtype=torch.bool)
    is_label[5] = True
    with torch.no_grad():
        hf = m(inputs_embeds=x, labels=y).loss
        v1, lab1 = weighted_loss(m, x, y, is_label, 1.0, 1.0)
        v2, lab2 = weighted_loss(m, x, y, is_label, 1.0, 0.0)          # label token only
    assert torch.allclose(hf, v1, atol=1e-5)
    assert torch.allclose(v2, lab2, atol=1e-6) and torch.allclose(lab1, lab2)
