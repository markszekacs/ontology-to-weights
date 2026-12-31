"""Optional local Hugging Face feature capture for a decoder with final RMSNorm.

Explicit norm path and argmax parity are required. No checkpoint is downloaded.
This adapter is experimental; architecture-specific integration may be needed.
"""
from __future__ import annotations
import numpy as np


def capture(model_dir, norm_path, prompts, device="cpu"):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the optional hf extra") from exc
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False).to(device).eval().requires_grad_(False)
    norm = model.get_submodule(norm_path)
    head = model.get_output_embeddings()
    eps = getattr(norm,"variance_epsilon",getattr(norm,"eps",None))
    if eps is None or not hasattr(norm,"weight") or head is None or not hasattr(head,"weight"):
        raise ValueError("Select the final RMSNorm and a linear language-model head")
    weights = norm.weight.detach().float().cpu().numpy()
    matrix = head.weight.detach().float().cpu().numpy()
    bias = None if getattr(head,"bias",None) is None else head.bias.detach().float().cpu().numpy()
    hidden, expected = [], []
    for prompt in prompts:
        if not isinstance(prompt,str) or not prompt:
            raise ValueError("Each prompt must be nonempty text")
        found = []
        handle = norm.register_forward_pre_hook(lambda module,args: found.append(args[0][:,-1].detach().float().cpu().numpy()[0]))
        try:
            inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                logits = model(**inputs, use_cache=False).logits[0,-1]
        finally:
            handle.remove()
        if len(found) != 1:
            raise ValueError("Selected final norm was not called exactly once")
        hidden.append(found[0]); expected.append(int(logits.argmax()))
    h = np.array(hidden)
    replay=(h/np.sqrt(np.mean(h*h,axis=1,keepdims=True)+float(eps))*weights)@matrix.T
    if bias is not None: replay += bias
    if not np.array_equal(replay.argmax(1),expected):
        raise ValueError("Output-head argmax parity failed; this checkpoint is not supported by this adapter")
    decoder={"head":matrix,"norm":weights,"eps":float(eps)}
    if bias is not None: decoder["bias"]=bias
    return h, decoder, tok
