#!/usr/bin/env python3
"""Turn Spike outputs into the midterm metrics.

Inputs per configuration CFG (B0/B1/X1/X2), in BUILD_DIR:
  <cfg>.log   program stdout (LAYER/TOTAL lines; minstret per layer)
  <cfg>.hist  Spike `-g` PC histogram (stderr)
  <cfg>.dis   objdump -d of the ELF
  bench_<cfg>.log  microbenchmark output

Outputs (RESULTS_DIR): summary.csv, per_operator.csv, per_layer.csv,
mix.csv, functions.csv, bench.csv, RESULTS.md and PNG charts.

Usage: python -I scripts/analyze.py BUILD_DIR RESULTS_DIR
"""
import csv
import os
import re
import sys
from collections import defaultdict

CFGS = ["b0", "b1", "x1", "x2"]
LABEL = {"b0": "B0 baseline RV64IMC", "b1": "B1 SW-optimized RV64IMC",
         "x1": "X1 +qmac8", "x2": "X2 +qmac8 +qrequant"}

# Functions that are not part of inference (I/O, checksums, boot)
NON_KERNEL = {"main", "bsp_printf", "put_uint", "bsp_putchar", "flush", "htif_syscall",
              "htif_exit", "trap_handler", "memcpy", "memset", "_start", "trap_entry", "fnv1a"}

LOADS = {"lb", "lbu", "lh", "lhu", "lw", "lwu", "ld"}
STORES = {"sb", "sh", "sw", "sd"}
MULS = {"mul", "mulh", "mulhu", "mulhsu", "mulw"}
DIVS = {"div", "divu", "rem", "remu", "divw", "divuw", "remw", "remuw"}
BRANCH = {"beq", "bne", "blt", "bge", "bltu", "bgeu", "beqz", "bnez", "blez", "bgez", "bltz", "bgtz",
          "bgt", "ble", "bgtu", "bleu"}
JUMPS = {"j", "jal", "jr", "jalr", "ret", "call", "tail"}


def classify(mn, raw):
    if mn == ".insn":
        word = int(raw, 16)
        if word & 0x7F == 0x0B:
            return "qmac8" if ((word >> 12) & 7) == 0 else "qrequant"
        return "other"
    if mn in LOADS:
        return "load"
    if mn in STORES:
        return "store"
    if mn in MULS:
        return "mul"
    if mn in DIVS:
        return "div"
    if mn in BRANCH or mn in JUMPS:
        return "branch"
    if mn.startswith("csr"):
        return "other"
    return "alu"


CLASSES = ["load", "store", "alu", "mul", "div", "branch", "qmac8", "qrequant", "other"]


def parse_dis(path):
    """pc -> (function, mnemonic class, size bytes); function -> size."""
    insns, fsize = {}, defaultdict(int)
    func = None
    rx_f = re.compile(r"^([0-9a-f]+) <([^>]+)>:")
    rx_i = re.compile(r"^\s+([0-9a-f]+):\s+([0-9a-f]+)\s+(\S+)")
    for line in open(path):
        m = rx_f.match(line)
        if m:
            func = m.group(2)
            continue
        m = rx_i.match(line)
        if m and func:
            pc, raw, mn = int(m.group(1), 16), m.group(2), m.group(3)
            insns[pc] = (func, classify(mn, raw))
            fsize[func] += len(raw) // 2
    return insns, fsize


def parse_hist(path):
    h = {}
    for line in open(path):
        p = line.split()
        if len(p) == 2 and re.fullmatch(r"[0-9a-f]+", p[0]) and p[1].isdigit():
            h[int(p[0], 16)] = int(p[1])
    return h


def parse_log(path):
    layers, total, result, top5 = [], None, None, None
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == "LAYER":
            idx, op, kh, st, ih, iw, ic, oh, ow, oc, macs, ins = p[1:13]
            layers.append(dict(idx=int(idx), op=op, kh=int(kh), stride=int(st), ih=int(ih), iw=int(iw),
                               ic=int(ic), oh=int(oh), ow=int(ow), oc=int(oc), macs=int(macs),
                               instret=int(ins), status=p[13]))
        elif p[0] == "TOTAL_INSTRET":
            total = int(p[1])
        elif p[0] == "RESULT":
            result = line.strip()
        elif p[0] == "TOP5":
            top5 = " ".join(p[1:])
    return layers, total, result, top5


def op_class(L):
    if L["op"] == "CONV":
        return "CONV 1x1 (pointwise)" if L["kh"] == 1 else "CONV 3x3 (stem, im2col)"
    return {"DW": "DEPTHWISE CONV", "FC": "FULLY CONNECTED", "ADD": "ADD (residual)",
            "AVGPOOL": "AVG POOL", "SOFTMAX": "SOFTMAX"}[L["op"]]


def main():
    bdir, rdir = sys.argv[1:3]
    os.makedirs(rdir, exist_ok=True)
    data = {}
    for c in CFGS:
        log = os.path.join(bdir, f"{c}.log")
        if not os.path.exists(log):
            continue
        layers, total, result, top5 = parse_log(log)
        insns, fsize = parse_dis(os.path.join(bdir, f"{c}.dis"))
        hist = parse_hist(os.path.join(bdir, f"{c}.hist")) if os.path.exists(os.path.join(bdir, f"{c}.hist")) else {}
        mix = defaultdict(int)
        funcs = defaultdict(int)
        for pc, n in hist.items():
            f, cl = insns.get(pc, ("?", "other"))
            if f in NON_KERNEL:
                continue
            mix[cl] += n
            funcs[f] += n
        kernel_code = sum(sz for f, sz in fsize.items() if f not in NON_KERNEL and f != "model_blob")
        text_code = sum(sz for f, sz in fsize.items() if f != "model_blob")
        data[c] = dict(layers=layers, total=total, result=result, top5=top5, mix=mix, funcs=funcs,
                       kernel_code=kernel_code, text_code=text_code)

    cfgs = [c for c in CFGS if c in data]
    macs = sum(L["macs"] for L in data[cfgs[0]]["layers"])
    base = data["b0"]["total"] if "b0" in data else None
    b1 = data["b1"]["total"] if "b1" in data else None

    # ---------- summary.csv
    rows = []
    for c in cfgs:
        d = data[c]
        mx = d["mix"]
        mixtot = sum(mx.values()) or 1
        rows.append(dict(
            config=c.upper(), description=LABEL[c], total_instret=d["total"],
            speedup_vs_B0=round(base / d["total"], 3) if base else "",
            speedup_vs_B1=round(b1 / d["total"], 3) if b1 else "",
            macs=macs, mac_per_instr=round(macs / d["total"], 4),
            instr_per_mac=round(d["total"] / macs, 4),
            loads=mx["load"], stores=mx["store"], alu=mx["alu"], mul=mx["mul"], div=mx["div"],
            branch=mx["branch"], qmac8=mx["qmac8"], qrequant=mx["qrequant"], other=mx["other"],
            mem_instr=mx["load"] + mx["store"],
            ldst_per_mac=round((mx["load"] + mx["store"]) / macs, 4),
            custom_frac_pct=round(100.0 * (mx["qmac8"] + mx["qrequant"]) / mixtot, 2),
            kernel_code_bytes=d["kernel_code"], text_bytes=d["text_code"],
            histogram_kernel_instr=mixtot, correctness=d["result"], top5=d["top5"]))
    write_csv(os.path.join(rdir, "summary.csv"), rows)

    # ---------- per_operator.csv
    oprows = []
    for c in cfgs:
        agg = defaultdict(lambda: [0, 0, 0, 0])
        for L in data[c]["layers"]:
            a = agg[op_class(L)]
            a[0] += L["instret"]
            a[1] += L["macs"]
            a[2] += L["oh"] * L["ow"] * L["oc"]
            a[3] += 1
        for k, (ins, m, outs, n) in agg.items():
            oprows.append(dict(config=c.upper(), operator=k, layers=n, instret=ins,
                               share_pct=round(100.0 * ins / data[c]["total"], 2), macs=m,
                               instr_per_mac=round(ins / m, 3) if m else "",
                               outputs=outs, instr_per_output=round(ins / outs, 2)))
    write_csv(os.path.join(rdir, "per_operator.csv"), oprows)

    # ---------- per_layer.csv
    lrows = []
    for i, L in enumerate(data[cfgs[0]]["layers"]):
        r = dict(layer=i, op=L["op"], k=L["kh"], stride=L["stride"], input=f"{L['ih']}x{L['iw']}x{L['ic']}",
                 output=f"{L['oh']}x{L['ow']}x{L['oc']}", macs=L["macs"])
        for c in cfgs:
            r[f"{c.upper()}_instret"] = data[c]["layers"][i]["instret"]
            r[f"{c.upper()}_status"] = data[c]["layers"][i]["status"]
        lrows.append(r)
    write_csv(os.path.join(rdir, "per_layer.csv"), lrows)

    # ---------- functions.csv (histogram attribution)
    frows = []
    for c in cfgs:
        for f, n in sorted(data[c]["funcs"].items(), key=lambda x: -x[1]):
            frows.append(dict(config=c.upper(), function=f, instr=n))
    write_csv(os.path.join(rdir, "functions.csv"), frows)

    # ---------- bench.csv
    brows = []
    for c in cfgs:
        p = os.path.join(bdir, f"bench_{c}.log")
        if not os.path.exists(p):
            continue
        for line in open(p):
            if not line.startswith("BENCH"):
                continue
            t = line.split()
            kv = dict(x.split("=") for x in t[3:] if "=" in x)
            ins = int(kv["instret"])
            if t[2] == "dot4":
                brows.append(dict(config=c.upper(), bench="dot product (4 ch x K=1152)", instret=ins,
                                  unit="instr/MAC", value=round(ins / int(kv["macs"]), 4), check=t[-1]))
            elif t[2] == "requant":
                brows.append(dict(config=c.upper(), bench="requantization (4096 outputs)", instret=ins,
                                  unit="instr/output", value=round(ins / int(kv["n"]), 3), check=t[-1]))
            elif t[2] == "pwconv":
                brows.append(dict(config=c.upper(), bench="pointwise conv 14x14x672->192", instret=ins,
                                  unit="instr/MAC", value=round(ins / int(kv["macs"]), 4),
                                  check="hash=" + kv["hash"]))
    write_csv(os.path.join(rdir, "bench.csv"), brows)

    write_md(rdir, rows, oprows, brows, data, cfgs, macs)
    try:
        plots(rdir, rows, oprows, cfgs)
    except Exception as e:  # matplotlib missing etc.
        print("plotting skipped:", e)
    print(open(os.path.join(rdir, "RESULTS.md")).read())


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(n):
    return f"{n:,}"


def write_md(rdir, rows, oprows, brows, data, cfgs, macs):
    o = []
    o.append("# Results: EfficientNet-Lite0 W8A8 on RV64IMC (Spike)\n")
    o.append(f"Total MACs per inference: **{fmt(macs)}**. Instruction counts are `minstret` deltas "
             "around each layer (inference only; checksums and printing excluded).\n")
    o.append("## Total dynamic instructions\n")
    o.append("| Config | Dynamic instructions | vs B0 | vs B1 | MAC/instr | instr/MAC | (ld+st)/MAC | custom % | kernel code (B) | Correctness |")
    o.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        o.append(f"| {r['description']} | {fmt(r['total_instret'])} | {r['speedup_vs_B0']}x | {r['speedup_vs_B1']}x | "
                 f"{r['mac_per_instr']} | {r['instr_per_mac']} | {r['ldst_per_mac']} | {r['custom_frac_pct']} | "
                 f"{fmt(r['kernel_code_bytes'])} | {r['correctness']} |")
    o.append("\n## Instruction mix (inference kernels, from Spike PC histogram)\n")
    o.append("| Config | load | store | ALU | mul | div | branch/jump | qmac8 | qrequant |")
    o.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        tot = r["histogram_kernel_instr"]
        pct = lambda k: f"{fmt(r[k])} ({100.0 * r[k] / tot:.1f}%)"
        o.append(f"| {r['config']} | {pct('loads')} | {pct('stores')} | {pct('alu')} | {pct('mul')} | {pct('div')} | "
                 f"{pct('branch')} | {pct('qmac8')} | {pct('qrequant')} |")
    o.append("\n## Per-operator contribution\n")
    ops = []
    for r in oprows:
        if r["operator"] not in ops:
            ops.append(r["operator"])
    o.append("| Operator | MACs | " + " | ".join(f"{c.upper()} instr (share)" for c in cfgs) + " | " +
             " | ".join(f"{c.upper()} instr/MAC or /out" for c in cfgs) + " |")
    o.append("|---|---:|" + "---:|" * (2 * len(cfgs)))
    for op in ops:
        sel = {r["config"]: r for r in oprows if r["operator"] == op}
        m = sel[cfgs[0].upper()]["macs"]
        cells = [f"{fmt(sel[c.upper()]['instret'])} ({sel[c.upper()]['share_pct']}%)" for c in cfgs]
        eff = [str(sel[c.upper()]["instr_per_mac"] or f"{sel[c.upper()]['instr_per_output']}/out") for c in cfgs]
        o.append(f"| {op} | {fmt(m)} | " + " | ".join(cells) + " | " + " | ".join(eff) + " |")
    if brows:
        o.append("\n## Microbenchmarks\n")
        o.append("| Benchmark | " + " | ".join(c.upper() for c in cfgs) + " | unit |")
        o.append("|---|" + "---:|" * len(cfgs) + "---|")
        for b in dict.fromkeys(r["bench"] for r in brows):
            sel = {r["config"]: r for r in brows if r["bench"] == b}
            o.append(f"| {b} | " + " | ".join(str(sel.get(c.upper(), {}).get("value", "")) for c in cfgs) +
                     f" | {next(iter(sel.values()))['unit']} |")
    o.append("\n## Hottest functions (PC histogram)\n")
    for c in cfgs:
        top = sorted(data[c]["funcs"].items(), key=lambda x: -x[1])[:6]
        tot = sum(data[c]["funcs"].values())
        o.append(f"- **{c.upper()}**: " + ", ".join(f"`{f}` {100.0 * n / tot:.1f}%" for f, n in top))
    o.append("\n## Functional check\n")
    for c in cfgs:
        o.append(f"- {c.upper()}: {data[c]['result']}; top-5 (class:uint8 prob) {data[c]['top5']}")
    open(os.path.join(rdir, "RESULTS.md"), "w").write("\n".join(o) + "\n")


def plots(rdir, rows, oprows, cfgs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["config"] for r in rows]
    tot = [r["total_instret"] / 1e9 for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(names, tot, color=["#7f7f7f", "#4c72b0", "#dd8452", "#55a868"][:len(names)])
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['speedup_vs_B0']}x",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Dynamic instructions (billions)")
    ax.set_title("EfficientNet-Lite0 inference: total instructions")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(rdir, "total_instructions.png"), dpi=150)

    ops = list(dict.fromkeys(r["operator"] for r in oprows))
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = [0.0] * len(cfgs)
    cmap = plt.get_cmap("tab10")
    for i, op in enumerate(ops):
        vals = [next(r["instret"] for r in oprows if r["operator"] == op and r["config"] == c.upper()) / 1e9
                for c in cfgs]
        ax.bar([c.upper() for c in cfgs], vals, bottom=bottom, label=op, color=cmap(i))
        bottom = [a + b for a, b in zip(bottom, vals)]
    ax.set_ylabel("Dynamic instructions (billions)")
    ax.set_title("Instructions by operator")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(rdir, "per_operator.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    keys = ["loads", "stores", "alu", "mul", "div", "branch", "qmac8", "qrequant"]
    bottom = [0.0] * len(rows)
    for i, k in enumerate(keys):
        vals = [r[k] / 1e9 for r in rows]
        ax.bar(names, vals, bottom=bottom, label=k, color=cmap(i))
        bottom = [a + b for a, b in zip(bottom, vals)]
    ax.set_ylabel("Dynamic instructions (billions)")
    ax.set_title("Instruction mix")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(rdir, "instruction_mix.png"), dpi=150)


if __name__ == "__main__":
    main()
