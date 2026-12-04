# instruct.py - Lyra SFT-1 SECOND VOICE
"""Supervised fine-tuning: turn the pretrained base into an assistant.

The loss mask keeps only the second voice in each exchange. Role markers and
user text carry weight zero; assistant content and its terminating EOS carry
weight one. That EOS target is what stops the base model's habit of answering
and then drifting into more document text.

Batches are length-bucketed with one example per row and padding masked out.
Packing several examples into one row would need block-diagonal attention,
which Lyra's causal SDPA path does not support, so rows stay isolated.
"""
import argparse
import json
import math
import os
import re
import shutil
import signal
import sys
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

from data import Tokenizer, SPECIAL_TOKENS
from model import GPT, GPTConfig
from pinned import PinnedSlots

RESET = "\033[0m"; BOLD = "\033[1m"
def fg(n): return f"\033[38;5;{n}m"
def bg(n): return f"\033[48;5;{n}m"

VIOLET, INK, DIMINK, FAINT = 99, 252, 244, 240
GREEN, YELLOW, RED, PANEL = 77, 214, 196, 238
STRIDES = {"none": 0, "selective": 2, "full": 1}
# must match sft_data.py: snapping to these ceilings gives six static shapes
BUCKETS = (128, 256, 384, 512, 768, 1024)
ANSI_RE = re.compile(r"\033\[[0-9;]*m")
SPIN = "⠋⠙⠹⠸⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"

PROBES = [
    "Hello!",
    "What is the capital of France?",
    "Who are you?",
    "Explain gravity in one sentence.",
]


def vislen(s): return len(ANSI_RE.sub("", s))
def pad(s, w):
    gap = w - vislen(s)
    return s + " " * gap if gap > 0 else s


def sparkline(vals, width=28):
    vals = list(vals)[-width:]
    if len(vals) < 2:
        return fg(DIMINK) + "·" * width + RESET
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    return fg(VIOLET) + "".join(BLOCKS[max(0, min(7, int((v - lo) / rng * 7)))] for v in vals) + RESET


def bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    filled = frac * width
    full = int(filled)
    parts = " ▏▎▍▌▋▊▉█"
    s = "█" * full
    if full < width:
        s += parts[int((filled - full) * 8)]
        s += "░" * (width - full - 1)
    return s


def vram_info(frac):
    if frac < 0.85: return GREEN, "NORMAL"
    if frac < 0.95: return YELLOW, "HIGH"
    return RED, "CRITICAL"


def fmt_time(s):
    s = max(0, int(s))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


class Dashboard:
    def __init__(self, cfg, params, total_steps, tag, enabled=True):
        self.cfg, self.params, self.total, self.tag = cfg, params, total_steps, tag
        self.enabled = enabled
        self.W = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        self.hist = deque(maxlen=max(10, self.W - 38))
        self.frame = 0
        self.sample = ""
        self.t0 = time.time()
        if enabled:
            sys.stdout.write("\033[?1049h\033[2J\033[?25l"); sys.stdout.flush()

    def panel(self, title, body):
        W = self.W
        rows = [fg(PANEL) + "╭" + fg(VIOLET) + BOLD + f"─{title} " + RESET
                + fg(PANEL) + "─" * max(0, W - 4 - len(title)) + "╮" + RESET]
        for line in body:
            rows.append(fg(PANEL) + "│" + RESET + pad(line, W - 2) + fg(PANEL) + "│" + RESET)
        rows.append(fg(PANEL) + "╰" + "─" * (W - 2) + "╯" + RESET)
        return rows

    def draw(self, st, loss, val, best, lr, eps, vgb, vlive, vresv, vtotal, bucket, bs):
        if not self.enabled:
            return
        self.frame += 1
        W = self.W; bw = W - 38
        spin = fg(VIOLET) + SPIN[self.frame % len(SPIN)] + RESET
        frac = st / self.total if self.total else 0
        rows = self.panel(f" LYRA SFT-1 · {self.cfg.n_layer}L/{self.cfg.n_head}H ", [
            f"{fg(DIMINK)}params{RESET} {fg(INK)}{self.params/1e6:.1f}M{RESET}   "
            f"{fg(DIMINK)}vocab{RESET} {fg(INK)}{self.cfg.vocab_size}{RESET}   "
            f"{fg(DIMINK)}lr{RESET} {fg(INK)}{lr:.2e}{RESET}   {fg(DIMINK)}{self.tag}{RESET}"])
        rows += self.panel(" PROGRESS ", [
            f"{fg(VIOLET)}{bar(frac, bw)}{RESET} {fg(INK)}{frac*100:5.1f}%{RESET}",
            f"{spin} {fg(INK)}step {st:,}/{self.total:,}{RESET}   "
            f"{fg(DIMINK)}examples{RESET} {fg(INK)}{eps:,}{RESET}   "
            f"{fg(DIMINK)}batch{RESET} {fg(INK)}{bs}@{bucket}{RESET}   "
            f"{fg(DIMINK)}ETA{RESET} {fg(INK)}{fmt_time((self.total-st)*max(time.time()-self.t0,1)/max(st,1))}{RESET}"])
        lc = GREEN if loss < 2.0 else (YELLOW if loss < 3.5 else RED)
        vs = f"{fg(INK)}{val:.4f}{RESET}" if val is not None else fg(FAINT) + "  —  " + RESET
        rows += self.panel(" METRICS ", [
            f"{fg(DIMINK)}loss    {RESET} {fg(lc)}{BOLD}{loss:.4f}{RESET}   {sparkline(self.hist, W - 38)}",
            f"{fg(DIMINK)}val     {RESET} {vs}   {fg(DIMINK)}best{RESET} {fg(INK)}{best:.4f}{RESET}"])
        vc, label = vram_info(vgb / vtotal if vtotal else 0)
        rows += self.panel(" VRAM ", [
            f"{fg(vc)}{bar(vgb/vtotal if vtotal else 0, bw)}{RESET} {fg(vc)}{BOLD}{vgb:.2f}{RESET}"
            f"{fg(DIMINK)}/{vtotal:.2f} GB device{RESET}",
            f"{fg(vc)}{BOLD}● {label}{RESET}  {fg(FAINT)}live {vlive:.2f} · reserved {vresv:.2f} GB{RESET}"])
        if self.sample:
            s = self.sample.replace("\n", " ")[: (W - 4) * 3]
            rows += self.panel(" ASSISTANT ", [fg(DIMINK) + s[i:i + W - 4] + RESET
                                               for i in range(0, len(s), W - 4)] or [""])
        sys.stdout.write("\033[H" + "\n".join(rows) + "\n"); sys.stdout.flush()

    def close(self):
        if self.enabled:
            sys.stdout.write("\033[?25h\033[?1049l"); sys.stdout.flush()


class SftSet:
    """Memmapped examples with an (offset, length) index, grouped by bucket."""
    def __init__(self, out_dir, split):
        self.ids = np.memmap(Path(out_dir) / f"{split}_ids.bin", dtype=np.int32, mode="r")
        self.mask = np.memmap(Path(out_dir) / f"{split}_mask.bin", dtype=np.int32, mode="r")
        idx = np.memmap(Path(out_dir) / f"{split}_index.bin", dtype=np.int64, mode="r")
        self.index = idx.reshape(-1, 2)
        self.buckets = defaultdict(list)
        for i, (_, n) in enumerate(self.index):
            # ceiling, not exact length: exact lengths produced hundreds of
            # one-off shapes, thrashed the compile cache, and dropped every
            # group smaller than its own batch size
            w = next((b for b in BUCKETS if b >= int(n)), BUCKETS[-1])
            self.buckets[w].append(i)

    def __len__(self):
        return len(self.index)

    def get(self, i):
        off, n = self.index[i]
        return self.ids[off:off + n], self.mask[off:off + n]


class BatchBuilder:
    """One example per row, right-padded. Buffers cached per (rows, width) so
    every tensor handed to the model is contiguous. A strided slice of one big
    buffer makes inductor insert copies and multiply its stride guards. Host
    buffers rotate (PinnedSlots) so a batch is never overwritten before the GPU
    has copied it."""
    def __init__(self, dataset, device):
        self.ds = dataset
        self.device = device
        self.cache = {}

    def _buf(self, b, width):
        key = (b, width)
        if key not in self.cache:
            h = PinnedSlots(3, (b, width))
            d = [torch.zeros((b, width), dtype=torch.long, device=self.device) for _ in range(3)]
            self.cache[key] = (h, d)
        return self.cache[key]

    def build(self, rows, width):
        b = len(rows)
        host, (dx, dy, dm) = self._buf(b, width)
        hx, hy, hm = host.acquire()
        hx.zero_(); hy.zero_(); hm.zero_()
        hxn, hyn, hmn = hx.numpy(), hy.numpy(), hm.numpy()
        for j, i in enumerate(rows):
            ids, mask = self.ds.get(i)
            n = len(ids)
            # targets shift by one; the final EOS is the last supervised position
            hxn[j, :n - 1] = ids[:-1]
            hyn[j, :n - 1] = ids[1:]
            hmn[j, :n - 1] = mask[1:]
        dx.copy_(hx, non_blocking=True)
        dy.copy_(hy, non_blocking=True)
        dm.copy_(hm, non_blocking=True)
        host.copied()
        return dx, dy, dm


def ce_loss(logits, targets, mask, chunk=1024):
    bt = logits.shape[0] * logits.shape[1]
    lg, tg = logits.reshape(bt, -1), targets.reshape(bt)
    m = mask.reshape(bt).float()
    acc = torch.zeros((), device=logits.device, dtype=torch.float32)
    for i in range(0, bt, chunk):
        ce = F.cross_entropy(lg[i:i + chunk].float(), tg[i:i + chunk], reduction="none")
        acc = acc + (ce * m[i:i + chunk]).sum()
    return acc / m.sum().clamp(min=1.0)


def get_lr(step, warmup, total, hi, lo):
    if step < warmup:
        return hi * (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(1, total - warmup)
    return lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * min(p, 1.0)))


def epoch_batches(dataset, micro_tokens, rng):
    """Yield (rows, width). Batch size derives from bucket width so the token
    footprint per micro-batch stays roughly constant across shapes."""
    order = []
    for width, idxs in dataset.buckets.items():
        rows = list(idxs)
        rng.shuffle(rows)
        bs = max(1, micro_tokens // width)
        for k in range(0, len(rows) - bs + 1, bs):
            order.append((rows[k:k + bs], width))
    rng.shuffle(order)
    return order


@torch.no_grad()
def respond(model, tok, prompt, device, max_new=110, temperature=0.7, top_k=40, penalty=1.15):
    """Local sampler so this file does not depend on model.generate's signature."""
    ids = tok.encode(f"<|user|>{prompt}<|assistant|>")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    stop = {tok.eos_token_id, tok.user_token_id}
    out = []
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    for _ in range(max_new):
        ctx = idx[:, -model.cfg.block_size:]
        with amp:
            logits, _ = model(ctx)
        s = logits[0, -1, :].float()
        if penalty != 1.0:
            seen = torch.unique(idx[0])
            v = s[seen]
            s[seen] = torch.where(v > 0, v / penalty, v * penalty)
        s = s / max(temperature, 1e-6)
        if top_k:
            kth = torch.topk(s, min(top_k, s.size(-1))).values[-1]
            s = torch.where(s < kth, torch.full_like(s, float("-inf")), s)
        nxt = torch.multinomial(F.softmax(s, dim=-1), num_samples=1)
        tid = int(nxt.item())
        if tid in stop:
            break
        out.append(tid)
        idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    return tok.decode(out).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/sft")
    p.add_argument("--base", default="checkpoints/pretrain/best.pt")
    p.add_argument("--ckpt-dir", default="checkpoints/instruct")
    # 2048 not 4096: SFT adds masked-CE temporaries on top of the pretrain
    # footprint, and full checkpointing is the only stride proven on this card
    p.add_argument("--micro-tokens", type=int, default=2048)
    p.add_argument("--accum-steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--checkpoint", choices=list(STRIDES), default="full")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    py_rng = __import__("random").Random(args.seed)

    with open(f"{args.data_dir}/meta.json") as f:
        meta = json.load(f)
    if not meta.get("masked"):
        raise SystemExit("meta says unmasked; run sft_data.py, not data.py, for this dir")

    base = torch.load(args.base, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**base["cfg"])
    if cfg.vocab_size != meta["vocab_size"]:
        raise SystemExit(f"vocab mismatch: base {cfg.vocab_size} vs data {meta['vocab_size']}. "
                         "SFT must reuse the pretrain tokenizer.")

    model = GPT(cfg).to(device)
    model.load_state_dict(base["model"])
    print(f"[sft] base {args.base} step={base.get('step')} val={base.get('best_val'):.4f}")
    del base
    torch.cuda.empty_cache()
    model.set_checkpoint_stride(STRIDES[args.checkpoint])
    raw = model
    if not args.no_compile:
        # dynamic=False: bucketing yields at most six distinct shapes, so compile
        # six static graphs. Letting dynamo mark the dims dynamic disables
        # inductor's static memory planning and inflates the allocation high-water.
        model = torch.compile(model, dynamic=False)

    train = SftSet(args.data_dir, "train")
    val = SftSet(args.data_dir, "val")
    tb = BatchBuilder(train, device)
    vb = BatchBuilder(val, device)

    per_epoch = sum(len(idxs) // max(1, args.micro_tokens // w)
                    for w, idxs in train.buckets.items())
    steps_per_epoch = max(1, per_epoch // args.accum_steps)
    total = args.max_steps if args.max_steps > 0 else max(1, int(steps_per_epoch * args.epochs))
    warmup = max(1, int(total * args.warmup_frac))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0,
                            betas=(0.9, 0.95), fused=(device.type == "cuda"))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_path = f"{args.ckpt_dir}/best.pt"
    last_path = f"{args.ckpt_dir}/last.pt"
    resume_path = last_path if os.path.exists(last_path) else best_path
    start, best = 0, float("inf")
    if args.resume and os.path.exists(resume_path):
        c = torch.load(resume_path, map_location="cpu", weights_only=False)
        if c.get("cfg", {}).get("vocab_size") != cfg.vocab_size:
            print("[sft] checkpoint vocab mismatch, starting fresh")
        else:
            raw.load_state_dict(c["model"])
            opt.load_state_dict(c["optimizer"])
            start, best = c["step"], c["best_val"]
            print(f"[sft] resumed from {resume_path} at step {start}")
        del c
        torch.cuda.empty_cache()

    tok = Tokenizer(f"{args.data_dir}/tok.model")
    vtotal = torch.cuda.get_device_properties(0).total_memory / 1e9 if device.type == "cuda" else 1.0
    tag = f"a{args.accum_steps}·{args.checkpoint}·{'cmp' if not args.no_compile else 'eager'}"
    dash = Dashboard(cfg, raw.num_params(), total, tag, enabled=sys.stdout.isatty())
    step = start
    seen_examples = 0

    def save(path):
        torch.save({"model": raw.state_dict(), "optimizer": opt.state_dict(),
                    "step": step, "best_val": best, "cfg": asdict(cfg),
                    "phase": "sft"}, path)

    def interrupt(sig, frm):
        try:
            save(f"{args.ckpt_dir}/interrupt.pt")
        except Exception:
            pass
        dash.close()
        print(f"\n[sft] interrupted at step {step}; saved interrupt.pt")
        sys.exit(130)
    signal.signal(signal.SIGINT, interrupt)

    @torch.no_grad()
    def evaluate(n=12):
        raw.eval()
        batches = epoch_batches(val, args.micro_tokens, __import__("random").Random(99))[:n]
        tot, cnt = 0.0, 0
        for rows, width in batches:
            x, y, m = vb.build(rows, width)
            with amp:
                lg, _ = raw(x)
            k = int(m.sum())
            if k:
                tot += ce_loss(lg, y, m).item() * k
                cnt += k
        raw.train()
        return tot / max(cnt, 1)

    model.train()
    opt.zero_grad(set_to_none=True)
    running = torch.zeros((), device=device)
    nwin, micro = 0, 0
    shown, val_loss = float("nan"), None
    vgb = vlive = vresv = 0.0
    last_v = 0.0
    probe_i = 0

    try:
        ep = 0
        while step < total:
            batches = epoch_batches(train, args.micro_tokens, py_rng)
            if not batches:
                raise SystemExit("no full batches; lower --micro-tokens")
            for rows, width in batches:
                x, y, m = tb.build(rows, width)
                cur_width, cur_bs = width, len(rows)
                with amp:
                    logits, _ = model(x)
                loss = ce_loss(logits, y, m) / args.accum_steps
                loss.backward()
                running += loss.detach() * args.accum_steps
                seen_examples += len(rows)
                micro += 1
                if micro < args.accum_steps:
                    continue
                micro = 0

                lr = get_lr(step, warmup, total, args.lr, args.lr / 10)
                for g in opt.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                nwin += 1

                if nwin >= args.log_every or step == total:
                    # running holds accum_steps masked means per optimizer step
                    shown = (running / (nwin * args.accum_steps)).item()
                    running.zero_(); nwin = 0
                    dash.hist.append(shown)
                    now = time.time()
                    if now - last_v >= 5.0:
                        free_b, total_b = torch.cuda.mem_get_info()
                        vgb = (total_b - free_b) / 1e9
                        vlive = torch.cuda.memory_allocated() / 1e9
                        vresv = torch.cuda.memory_reserved() / 1e9
                        last_v = now
                    if step % args.eval_every == 0 or step == total:
                        val_loss = evaluate()
                        if val_loss < best:
                            best = val_loss
                            save(best_path)
                        save(last_path)
                        probe = PROBES[probe_i % len(PROBES)]
                        probe_i += 1
                        dash.sample = f"{probe}  ->  {respond(raw, tok, probe, device)}"
                        torch.cuda.empty_cache()
                    dash.draw(step, shown, val_loss, best, lr, seen_examples,
                              vgb, vlive, vresv, vtotal, cur_width, cur_bs)
                    if not dash.enabled:
                        print(f"step {step}/{total} loss {shown:.4f} "
                              f"val {val_loss if val_loss else float('nan'):.4f} "
                              f"lr {lr:.2e} vram {vgb:.2f}GB", flush=True)
                if step >= total:
                    break
            ep += 1
            if args.max_steps <= 0 and ep >= math.ceil(args.epochs):
                break
    finally:
        dash.close()

    save(f"{args.ckpt_dir}/final.pt")
    print(f"\n[sft] done. steps={step} best val={best:.4f} -> {best_path}")
    for probe in PROBES:
        print(f"  {probe}\n    {respond(raw, tok, probe, device)}")


if __name__ == "__main__":
    main()
