from __future__ import annotations

import collections

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def ppo_update(net, opt, trans: list, cfg, adv_norm, ent_coef: float, update_rng: np.random.Generator, clip_low: float,
               clip_high: float, device: torch.device | None = None) -> dict:
    from ppo.model import AUX_IGNORE, collate
    from ppo.trainer import update_autocast

    device = device or torch.device("cpu")
    autocast = update_autocast(cfg, device)
    advs = np.array([t.advantage for t in trans], dtype=np.float64)
    adv_norm.update(advs)
    mean, std = adv_norm.mean, adv_norm.std
    n = len(trans)
    order = np.arange(n)
    stats: dict[str, float] = collections.defaultdict(float)
    for _ in range(cfg.epochs):
        update_rng.shuffle(order)
        for s in range(0, n, cfg.minibatch):
            mb = [trans[i] for i in order[s : s + cfg.minibatch]]
            b = collate([t.feat for t in mb], device)
            with autocast:
                logits, value, aux = net(b)
            logits, value, aux = logits.float(), value.float(), aux.float()
            logp = F.log_softmax(logits, dim=-1)
            act = torch.tensor([t.action_idx for t in mb], dtype=torch.long, device=device)
            new_lp = logp.gather(1, act.unsqueeze(1)).squeeze(1).clamp(-20, 20)
            old_lp = torch.tensor([t.old_logprob for t in mb], device=device).clamp(-20, 20)
            adv = torch.tensor([(t.advantage - mean) / std for t in mb], dtype=torch.float32, device=device)
            ret = torch.tensor([t.ret for t in mb], dtype=torch.float32, device=device)
            ratio = (new_lp - old_lp).exp()
            surr = torch.min(ratio * adv, ratio.clamp(1 - clip_low, 1 + clip_high) * adv)
            pi_loss = -surr.mean()
            v_loss = F.mse_loss(value, ret)
            p = logp.exp()
            ent_rows = -(p * logp.masked_fill(~b.act_mask, 0.0)).sum(1)
            multi = b.act_mask.sum(1) >= 2
            ent = ent_rows[multi].mean() if bool(multi.any()) else logits.new_zeros(())
            aux_loss = F.cross_entropy(aux.reshape(-1, aux.size(-1)), b.aux_room.reshape(-1), ignore_index=AUX_IGNORE)
            if torch.isnan(aux_loss):
                aux_loss = logits.new_zeros(())
            loss = pi_loss + cfg.value_coef * v_loss - ent_coef * ent + cfg.aux_coef * aux_loss
            if torch.isnan(loss):
                stats["nan_batches"] += 1
                continue
            opt.zero_grad()
            loss.backward()
            gn = nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                kl = (old_lp - new_lp).mean()
                low = (ratio < 1 - clip_low).float()
                high = (ratio > 1 + clip_high).float()
                pos = adv > 0
            stats["pi"] += pi_loss.item()
            stats["v"] += v_loss.item()
            stats["ent"] += float(ent.item())
            stats["aux"] += float(aux_loss.item())
            stats["kl"] += float(kl.item())
            stats["clipfrac"] += float((low + high).mean().item())
            stats["clipfrac_low"] += float(low.mean().item())
            stats["clipfrac_high"] += float(high.mean().item())
            stats["clipfrac_low_active"] += float((low * ~pos).mean().item())
            stats["clipfrac_high_active"] += float((high * pos).mean().item())
            stats["grad_norm"] += float(gn)
            stats["_ev_ss_res"] += float(((ret - value) ** 2).sum().item())
            stats["_ev_sum"] += float(ret.sum().item())
            stats["_ev_sq"] += float((ret**2).sum().item())
            stats["_ev_n"] += len(mb)
            stats["nb"] += 1
    nb = max(1.0, stats["nb"])
    out = {k: v / nb for k, v in stats.items() if not k.startswith("_") and k != "nb"}
    out["nb"] = stats["nb"]
    if stats["_ev_n"] > 1:
        var = stats["_ev_sq"] / stats["_ev_n"] - (stats["_ev_sum"] / stats["_ev_n"]) ** 2
        out["explained_variance"] = 1.0 - (stats["_ev_ss_res"] / stats["_ev_n"]) / max(1e-8, var)
    return out
