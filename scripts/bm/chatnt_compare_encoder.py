"""Compare ChatNT's DNA encoder weights with the public NT-v2 500M multi-species checkpoint (CPU, safetensors only).

    python scripts/bm/chatnt_compare_encoder.py <R>
"""
import json, sys
from safetensors import safe_open
R = sys.argv[1]
pub = R + '/hf_cache/hub/models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species/snapshots/06615c1660c892fc199840c18123f8385b3542a8/model.safetensors'
snap = R + '/hf_cache/hub/models--InstaDeepAI--ChatNT/snapshots/862ba01ce8206f289700e35aa5a2805304c155ca/'
idx = json.load(open(snap + 'model.safetensors.index.json'))['weight_map']
pre = 'biobrain_encoder.nt_model.'
pairs = {'embed_layer.weight': 'esm.embeddings.word_embeddings.weight',
         'attention_blocks.0.mha.w_q.weight': 'esm.encoder.layer.0.attention.self.query.weight',
         'attention_blocks.14.mha.w_v.weight': 'esm.encoder.layer.14.attention.self.value.weight',
         'attention_blocks.28.mha.w_k.weight': 'esm.encoder.layer.28.attention.self.key.weight',
         'attention_blocks.28.fc1.weight': 'esm.encoder.layer.28.intermediate.dense.weight',
         'attention_blocks.28.fc2.weight': 'esm.encoder.layer.28.output.dense.weight',
         'lm_head._first_layer_norm.weight': 'esm.encoder.emb_layer_norm_after.weight'}
with safe_open(pub, 'pt') as fp:
    for a, b in pairs.items():
        k = pre + a
        with safe_open(snap + idx[k], 'pt') as fc:
            x = fc.get_tensor(k).float()
        y = fp.get_tensor(b).float() if b in fp.keys() else None
        if y is None:
            print(a, 'public key missing'); continue
        if x.shape != y.shape:
            print(a, 'shape', tuple(x.shape), tuple(y.shape)); continue
        d = (x - y).abs()
        rel = d.norm() / y.norm()
        print(f"{a}: shape {tuple(x.shape)} maxabs {d.max():.3e} rel_fro {rel:.3e} cos {(x.flatten()@y.flatten()/x.norm()/y.norm()):.5f}")
