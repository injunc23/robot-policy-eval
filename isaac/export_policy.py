"""Export the full policy (prior, adapter, frozen reference, decoder) as one TorchScript file.

The exported function takes a flat observation and uniform noise, so a request is reproducible:
the same observation and noise always give the same action. It needs only torch to run.
"""
import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

from protomotions.utils.simulator_imports import import_simulator_before_torch


class PlainDict(dict):
    """The part of TensorDict's interface the policy modules use. TensorDict itself cannot be traced."""

    def __init__(self, source=(), batch_size=None, device=None):
        super().__init__(source)

    @property
    def batch_size(self):
        return next(iter(self.values())).shape[:1]

    @property
    def device(self):
        return next(iter(self.values())).device

    def set(self, key, value):
        self[key] = value
        return self

    def clone(self, recurse=True):
        return PlainDict(self)


def addmm_activation(bias, x, weight, *, beta=1, alpha=1, use_gelu=False):
    """torch._addmm_activation as CUDA computes it. The CPU kernel uses exact GELU instead of the tanh
    approximation, which shifts logits by about 0.05 and changes sampled tokens."""
    import torch
    y = torch.addmm(bias, x, weight, beta=beta, alpha=alpha)
    return torch.nn.functional.gelu(y, approximate="tanh") if use_gelu else y.relu()


def share_equal_parameters(module):
    """Store identical tensors once. The frozen reference repeats the prior's weights."""
    first = {}
    for m in module.modules():
        for name, p in list(m._parameters.items()):
            if p is not None:
                key = (tuple(p.shape), hashlib.sha256(p.detach().numpy().tobytes()).digest())
                m._parameters[name] = first.setdefault(key, p)
    return sum(p.numel() for p in first.values())


@contextmanager
def traceable():
    """Swap TensorDict and the fused GELU kernel for traceable, device-independent versions."""
    import torch
    from tensordict import TensorDict

    fused = torch._addmm_activation
    torch._addmm_activation = addmm_activation

    patched = [m for name, m in list(sys.modules.items())
               if name.startswith("protomotions.") and getattr(m, "TensorDict", None) is TensorDict]
    for m in patched:
        m.TensorDict = PlainDict
    try:
        yield
    finally:
        for m in patched:
            m.TensorDict = TensorDict
        torch._addmm_activation = fused


def make_module(actor, keys, widths, cached):
    import torch

    if cached:
        from controllers.cached_attention import CachedPrior

    levels = actor.latent_tokenization.num_fsq_levels
    scalars_per_token = actor.latent_tokenization.fsq_scalars_per_prior_token
    vocab_size = int(actor.prior_with_peft.base_prior.vocab_size)

    class Standalone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = actor

        def forward(self, obs, noise):
            obs_td = PlainDict(zip(keys, obs.split(widths, dim=1), strict=True))
            wrapped = self.actor.prior_with_peft
            inputs = self.actor.build_prior_input(obs_td)
            prior, ref = wrapped.base_prior, wrapped.reference_prior
            ctx, ref_ctx = wrapped._context_embedding(inputs), wrapped._context_embedding(inputs, prior=ref)
            kw, ref_kw = wrapped._task_transformer_kwargs(inputs), wrapped._reference_task_transformer_kwargs(inputs)
            if cached:
                fast, ref_fast = CachedPrior(prior), CachedPrior(ref)
                state, ref_state = fast.begin(ctx, kw["task_c"]), ref_fast.begin(ref_ctx, ref_kw["task_c"])
            token = tokens = None
            for i in range(prior.num_tokens):
                if cached:
                    logits = fast.next_logits(ctx, token, i, state)
                    ref_logits = ref_fast.next_logits(ref_ctx, token, i, ref_state)
                else:
                    logits = prior.next_logits_from_context(ctx, tokens, transformer_kwargs=kw)
                    ref_logits = ref.next_logits_from_context(ref_ctx, tokens, transformer_kwargs=ref_kw)
                # Keep the reference's top-p set, renormalize, then sample by inverse CDF.
                ref_probs = ref_logits.softmax(-1)
                ordered, order = ref_probs.sort(descending=True, dim=-1)
                keep_sorted = (ordered.cumsum(-1) - ordered) <= wrapped.prior_top_p
                keep = torch.zeros_like(ref_probs).scatter(-1, order, keep_sorted.to(ref_probs.dtype))
                probs = (logits / wrapped.temperature).softmax(-1) * keep
                weights = torch.where(probs.sum(-1, keepdim=True) < 1e-3, ref_probs * keep, probs)
                cdf = weights.double().cumsum(-1)
                token = (cdf <= noise[:, i:i + 1].double() * cdf[:, -1:]).sum(-1, keepdim=True)
                token = token.clamp(max=vocab_size - 1)
                tokens = token if tokens is None else torch.cat((tokens, token), dim=1)
            if not cached:
                codes = actor.fsq_indices_to_codes(actor.prior_tokens_to_fsq_indices(tokens))
            else:
                # The same base-L digit unpacking, without device constants in the trace.
                digits = [tokens // levels**i % levels for i in range(scalars_per_token)]
                codes = torch.stack(digits, dim=-1).flatten(1).float() - levels // 2
            return self.actor._decode(obs_td, codes)

    return Standalone().eval()


def export(agent, obs, out: Path, name: str, checkpoint_sha: str):
    import torch
    from setup_policy import sha256

    actor = agent.model._actor
    keys = ["max_coords_obs", "previous_actions", "task_obs", "nearest_surface", "terrain_height"]
    widths = [obs[k].shape[1] for k in keys]
    flat = torch.cat([obs[k] for k in keys], dim=1).to(agent.device)
    num_tokens = actor.prior_with_peft.base_prior.num_tokens
    generator = torch.Generator(device=agent.device).manual_seed(0)
    noise = torch.rand((len(flat), num_tokens), device=agent.device, generator=generator)
    n = min(len(flat), 256)
    # Reference: the original modules on CUDA, exactly as the simulator runs them.
    with torch.no_grad():
        plain = make_module(actor, keys, widths, cached=False)
        expected = torch.cat([plain(flat[i:i + 64], noise[i:i + 64]) for i in range(0, n, 64)])
    with torch.no_grad(), traceable():
        # Traced on CPU so no CUDA device is baked into the file.
        module = make_module(actor, keys, widths, cached=True).cpu()
        for p in module.parameters():
            p.requires_grad_(False)
        parameters = share_equal_parameters(module)
        traced = torch.jit.trace(module, (flat[:3].cpu(), noise[:3].cpu()), check_trace=False)
        out.mkdir(parents=True, exist_ok=True)
        torch.jit.save(traced, out / "policy.pt")
        loaded = torch.jit.load(out / "policy.pt", map_location="cpu")
        got = torch.cat([loaded(flat[i:i + 64].cpu(), noise[i:i + 64].cpu()) for i in range(0, n, 64)])
        loaded = torch.jit.load(out / "policy.pt", map_location=agent.device)
        got_cuda = torch.cat([loaded(flat[i:i + 64], noise[i:i + 64]) for i in range(0, n, 64)]).cpu()
    # Rounding can still flip a sampled token that lands on a CDF boundary, so count rows, not just the max.
    def compare(actions):
        error = (actions - expected.cpu()).abs().amax(dim=1)
        return dict(median_max_abs_error=error.median().item(), rows_over_1e_3=int((error > 1e-3).sum()))

    parity = dict(reference="original modules, no KV cache, CUDA", rows=n, cpu=compare(got), cuda=compare(got_cuda))
    if max(parity[d]["rows_over_1e_3"] for d in ("cpu", "cuda")) > 0.05 * n:
        raise RuntimeError(f"The exported policy does not match the original: {parity}")
    manifest = dict(
        policy_name=name, checkpoint_sha256=checkpoint_sha, artifact_sha256=sha256(out / "policy.pt"),
        observation=[dict(name=k, width=w) for k, w in zip(keys, widths, strict=True)], obs_dim=sum(widths),
        action_dim=expected.shape[1], num_tokens=num_tokens, parameters=parameters,
        parity=parity)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    torch.save(dict(obs=flat[:512].cpu(), noise=noise[:512].cpu(), action=expected[:256].cpu()), out / "samples.pt")
    print(json.dumps(manifest, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--policy-name", required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--obs", type=Path, required=True, help="obs.pt written by collect_rollouts.py")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    launcher = import_simulator_before_torch("isaaclab")
    import torch
    from setup_policy import build, closing, sha256
    env, agent = build(a.checkpoint, a.assets, 4, 0, launcher)
    with closing(env):
        export(agent, torch.load(a.obs), a.out, a.policy_name, sha256(a.checkpoint))


if __name__ == "__main__":
    from protomotions.launch.startup import run_reporting_failures
    run_reporting_failures(main)
