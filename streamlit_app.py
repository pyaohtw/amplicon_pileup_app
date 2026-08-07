"""
Amplicon Read Pileup Viewer
===========================
A Streamlit app to visually inspect FASTQ reads against a reference amplicon.

Replaces the fastq -> fasta -> "align top ones in Benchling by hand" workflow:
  * Upload a FASTQ (.fastq / .fastq.gz), reads are collapsed to unique
    sequences and RANKED BY ABUNDANCE (counts kept -- no random sampling).
  * Paste/upload a reference amplicon sequence.
  * Reads are aligned to the reference (semi-global, affine gaps, auto
    reverse-complement) and stacked into a color-coded pileup / MSA:
        - matches shown faded (or as dots)
        - mismatches highlighted
        - deletions shown as gaps
        - insertions shown in dedicated columns
  * Optional FASTA export of the collapsed, abundance-ranked reads.

Run:  pip install streamlit numpy pandas
      streamlit run amplicon_pileup_app.py

No Biopython / edlib required -- the aligner is self-contained.
"""

import gzip
import io
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Alignment (self-contained, semi-global with affine gaps)
# ----------------------------------------------------------------------------
MATCH_DEFAULT, MISMATCH_DEFAULT, GAP_OPEN_DEFAULT, GAP_EXT_DEFAULT = 2, -3, -5, -1
NEG = -1e9
_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _align(ref, read, match, mismatch, gap_open, gap_ext):
    """Semi-global (free end gaps for both sequences) affine-gap alignment.
    ref is the target (rows), read is the query (cols).
    Returns (aligned_ref, aligned_read, ref_start, score)."""
    n, m = len(ref), len(read)
    if m == 0:
        return "", "", 0, NEG
    M = np.full((n + 1, m + 1), NEG)
    Ix = np.full((n + 1, m + 1), NEG)
    Iy = np.full((n + 1, m + 1), NEG)
    M[0, 0] = 0.0
    Ix[1:, 0] = 0.0          # leading gap in read (reference overhang) is free
    Iy[0, 1:] = 0.0          # leading gap in reference (read overhang) is free
    read_bytes = np.frombuffer(read.encode(), dtype=np.uint8)
    for i in range(1, n + 1):
        a = ord(ref[i - 1])
        prev_best = np.maximum(np.maximum(M[i - 1, :-1], Ix[i - 1, :-1]), Iy[i - 1, :-1])
        sc = np.where(read_bytes == a, match, mismatch).astype(float)
        M[i, 1:] = prev_best + sc
        Ix[i, 1:] = np.maximum(M[i - 1, 1:] + gap_open, Ix[i - 1, 1:] + gap_ext)
        rowM = M[i]
        rowIy = Iy[i]
        for j in range(1, m + 1):
            v = rowM[j - 1] + gap_open
            w = rowIy[j - 1] + gap_ext
            rowIy[j] = v if v > w else w

    # traceback start: best cell on the last row or last column (free trailing gaps)
    best, bi, bj, mat = NEG, 0, 0, "M"
    last_col = np.stack([M[:, m], Ix[:, m], Iy[:, m]])
    ci = int(np.argmax(last_col.max(axis=0)))
    if last_col.max() > best:
        best = last_col.max(); bi, bj = ci, m
        mat = ["M", "Ix", "Iy"][int(np.argmax(last_col[:, ci]))]
    last_row = np.stack([M[n, :], Ix[n, :], Iy[n, :]])
    cj = int(np.argmax(last_row.max(axis=0)))
    if last_row.max() > best:
        best = last_row.max(); bi, bj = n, cj
        mat = ["M", "Ix", "Iy"][int(np.argmax(last_row[:, cj]))]

    ar, aq = [], []
    i, j = bi, bj
    while i > 0 and j > 0:
        if mat == "M":
            ar.append(ref[i - 1]); aq.append(read[j - 1])
            i -= 1; j -= 1
            sij = match if ref[i] == read[j] else mismatch
            v = M[i + 1, j + 1] - sij
            if abs(M[i, j] - v) < 1e-6:
                mat = "M"
            elif abs(Ix[i, j] - v) < 1e-6:
                mat = "Ix"
            else:
                mat = "Iy"
        elif mat == "Ix":
            ar.append(ref[i - 1]); aq.append("-")
            if abs(Ix[i, j] - (M[i - 1, j] + gap_open)) < 1e-6:
                mat = "M"
            i -= 1
        else:  # Iy
            ar.append("-"); aq.append(read[j - 1])
            if abs(Iy[i, j] - (M[i, j - 1] + gap_open)) < 1e-6:
                mat = "M"
            j -= 1
    ar.reverse(); aq.reverse()
    return "".join(ar), "".join(aq), i, float(best)


def align_oriented(ref, read, params, autorc=True):
    """Align read to ref, trying reverse complement; keep the better-scoring one."""
    fwd = _align(ref, read, *params)
    if not autorc:
        return fwd + ("+",)
    rev = _align(ref, revcomp(read), *params)
    return (rev + ("-",)) if rev[3] > fwd[3] else (fwd + ("+",))


def read_to_refframe(ref, read, params, autorc=True):
    ar, aq, ref_start, score, strand = align_oriented(ref, read, params, autorc)
    base_at = {}       # ref index -> read base ('-' means deletion)
    ins_after = {}     # ref index -> inserted read bases (after this ref pos)
    ri = ref_start
    for rc, qc in zip(ar, aq):
        if rc != "-":
            base_at[ri] = qc
            ri += 1
        else:
            ins_after[ri - 1] = ins_after.get(ri - 1, "") + qc
    cov = (min(base_at), max(base_at)) if base_at else (0, -1)
    return {"base_at": base_at, "ins_after": ins_after, "cov": cov,
            "score": score, "strand": strand}


# ----------------------------------------------------------------------------
# FASTQ parsing + abundance collapse
# ----------------------------------------------------------------------------
def _open_maybe_gz(uploaded):
    raw = uploaded.getvalue()
    if uploaded.name.endswith(".gz") or raw[:2] == b"\x1f\x8b":
        return io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(raw)), encoding="utf-8", errors="replace")
    return io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", errors="replace")


@st.cache_data(show_spinner=False)
def parse_fastq(raw_bytes, name):
    fh = _open_maybe_gz(_Named(raw_bytes, name))
    counts = Counter()
    total = 0
    for i, line in enumerate(fh):
        if i % 4 == 1:
            seq = line.strip().upper()
            if seq:
                counts[seq] += 1
                total += 1
    return counts, total


class _Named:
    """Tiny shim so cached parse can reuse the open helper with raw bytes."""
    def __init__(self, raw, name):
        self._raw = raw
        self.name = name
    def getvalue(self):
        return self._raw


def clean_reference(text):
    lines = [ln.strip() for ln in text.splitlines() if not ln.strip().startswith(">")]
    seq = "".join(lines).upper()
    return "".join(c for c in seq if c in "ACGTN")


# ----------------------------------------------------------------------------
# HTML pileup rendering
# ----------------------------------------------------------------------------
BASE_COLORS = {"A": "#3cb44b", "C": "#4363d8", "G": "#f58231", "T": "#e6194B", "N": "#999999"}


@st.cache_data(show_spinner=False)
def align_entries_cached(ref, reads_tuple, params, autorc):
    """Cached: align each read to reference. Keyed on ref/reads/params/orientation
    so changing display-only options (font, dots, ruler) does NOT re-align."""
    return [read_to_refframe(ref, r, params, autorc) for r in reads_tuple]


@st.cache_data(show_spinner=False)
def build_auto_reference(reads_tuple, counts_tuple, params, autorc, max_reads=100):
    """No-reference mode: anchor on the most abundant read, then refine it into a
    weighted-majority consensus across the top reads (best-judgment self-assembly).
    Positions where most reads (by count) carry a deletion are dropped."""
    from collections import Counter
    if not reads_tuple:
        return ""
    anchor = reads_tuple[0]
    sub = list(zip(reads_tuple, counts_tuple))[:max_reads]
    votes = [Counter() for _ in range(len(anchor))]
    for r, c in sub:
        a = read_to_refframe(anchor, r, params, autorc)
        for i, base in a["base_at"].items():
            if 0 <= i < len(anchor):
                votes[i][base] += c
    cons = []
    for i, ch in enumerate(anchor):
        if votes[i]:
            best = votes[i].most_common(1)[0][0]
            if best == "-":
                continue
            cons.append(best)
        else:
            cons.append(ch)
    return "".join(cons) or anchor


def build_pileup_html(ref, entries, params, autorc=True, dots=True, font_px=13,
                      show_ruler=True, ref_label="reference"):
    """entries: list of dicts with keys read, count, pct. Returns HTML string."""
    aligned = align_entries_cached(ref, tuple(e["read"] for e in entries), params, autorc)
    parsed = []
    for e, a in zip(entries, aligned):
        p = dict(a)
        p.update(e)
        parsed.append(p)

    max_ins = {}
    for p in parsed:
        for k, v in p["ins_after"].items():
            max_ins[k] = max(max_ins.get(k, 0), len(v))

    cell = (f"display:inline-block;width:{font_px}px;text-align:center;")
    css = (f"<style>html,body{{background:#ffffff !important;margin:0;color:#111;}}"
           f".plw{{font-family:'DejaVu Sans Mono',Menlo,Consolas,monospace;"
           f"font-size:{font_px}px;line-height:{font_px+4}px;white-space:nowrap;"
           f"background:#ffffff;color:#111;padding:8px;}}"
           ".plrow{padding:1px 0;}"
           ".lbl{display:inline-block;width:230px;white-space:nowrap;overflow:hidden;"
           "text-overflow:ellipsis;vertical-align:top;padding-right:8px;color:#111;}"
           f".c{{{cell}}}"
           ".mm{background:#ffd6d6;color:#c00;font-weight:700;}"
           ".del{background:#d9d9d9;color:#666;}"
           ".ins{background:#efd9ff;color:#7a1fa2;font-weight:700;}"
           ".unc{color:#e5e5e5;}"
           ".match{color:#c9c9c9;}"
           "</style>")

    def ref_col_iter():
        for i, b in enumerate(ref):
            yield ("ref", i, b)
            for _ in range(max_ins.get(i, 0)):
                yield ("ins", i, None)

    cols = list(ref_col_iter())

    # ruler every 10 ref bases
    ruler_html = ""
    if show_ruler:
        marks = []
        for kind, i, b in cols:
            if kind == "ref" and (i % 10 == 0):
                marks.append(f"<span class='c' style='color:#888'>|</span>")
            else:
                marks.append("<span class='c'>&nbsp;</span>")
        nums = []
        k = 0
        while k < len(cols):
            kind, i, b = cols[k]
            if kind == "ref" and i % 10 == 0:
                lab = str(i)
                for off, ch in enumerate(lab):
                    if k + off < len(cols):
                        nums.append(f"<span class='c' style='color:#888'>{ch}</span>")
                k += max(1, len(lab))
            else:
                nums.append("<span class='c'>&nbsp;</span>")
                k += 1
        ruler_html = (f"<div class='plrow'><span class='lbl'></span>{''.join(nums)}</div>"
                      f"<div class='plrow'><span class='lbl'></span>{''.join(marks)}</div>")

    # reference row
    ref_cells = []
    for kind, i, b in cols:
        if kind == "ref":
            color = BASE_COLORS.get(b, "#333")
            ref_cells.append(f"<span class='c' style='color:{color};font-weight:700'>{b}</span>")
        else:
            ref_cells.append("<span class='c del'>-</span>")
    ref_row = (f"<div class='plrow'><span class='lbl' title='{ref_label}'>"
               f"<b>{ref_label}</b> ({len(ref)} bp)</span>{''.join(ref_cells)}</div>")

    # read rows
    read_rows = []
    for p in parsed:
        base_at = p["base_at"]
        ins_after = p["ins_after"]
        cells = []
        for kind, i, b in cols:
            if kind == "ref":
                rb = base_at.get(i)
                if rb is None:
                    cells.append("<span class='c unc'>&middot;</span>")
                elif rb == "-":
                    cells.append("<span class='c del'>-</span>")
                elif rb == ref[i]:
                    ch = "." if dots else rb
                    cells.append(f"<span class='c match'>{ch}</span>")
                else:
                    cells.append(f"<span class='c mm'>{rb}</span>")
                ins_seq = ins_after.get(i, "")
                for kk in range(max_ins.get(i, 0)):
                    if kk < len(ins_seq):
                        cells.append(f"<span class='c ins'>{ins_seq[kk]}</span>")
                    else:
                        cells.append("<span class='c'>&nbsp;</span>")
        strand = p["strand"]
        label = (f"<b>{p['count']:,}</b> &nbsp;{p['pct']:.1f}% "
                 f"<span style='color:#888'>[{strand}]</span>")
        read_rows.append(f"<div class='plrow'><span class='lbl'>{label}</span>{''.join(cells)}</div>")

    html = (css + "<div class='plw'>" + ruler_html + ref_row + "".join(read_rows) + "</div>")
    return html, parsed


# ----------------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Amplicon Read Pileup Viewer", layout="wide")
    st.title("🧬 Amplicon Read Pileup Viewer")
    st.caption("Collapse FASTQ reads by abundance and view them aligned to a reference amplicon — "
               "no manual Benchling alignment.")

    with st.sidebar:
        st.header("1. Reference amplicon")
        no_ref = st.checkbox(
            "No reference — auto-assemble from reads", value=False,
            help="Anchor on the most abundant read and refine it into a weighted-majority "
                 "consensus across the top reads, then align all reads to that.")
        if no_ref:
            st.caption("A consensus reference will be built automatically from the "
                       "most abundant reads.")
            ref_text = ""
            ref = ""
        else:
            ref_text = st.text_area("Paste reference (FASTA or plain sequence)", height=120,
                                    placeholder="ACGT... or >amplicon\\nACGT...")
            ref_file = st.file_uploader("…or upload reference (.fa/.txt)",
                                        type=["fa", "fasta", "txt"])
            if ref_file is not None and not ref_text.strip():
                ref_text = ref_file.getvalue().decode("utf-8", "replace")
            ref = clean_reference(ref_text)

        st.header("2. Reads (FASTQ)")
        fq = st.file_uploader("Upload FASTQ (.fastq / .fastq.gz)", type=["fastq", "gz", "fq"])

        st.header("3. Display options")
        top_n = st.slider("Reads to display (top by abundance)", 5, 300, 40, step=5)
        min_count = st.number_input("Minimum read count", 1, 100000, 100)
        dots = st.checkbox("Show matches as dots (·)", value=True)
        autorc = st.checkbox("Auto reverse-complement", value=True)
        font_px = st.slider("Font size (px)", 8, 20, 13)
        show_ruler = st.checkbox("Show position ruler", value=True)

        with st.expander("Advanced: alignment scoring"):
            match = st.number_input("Match", 1, 10, MATCH_DEFAULT)
            mismatch = st.number_input("Mismatch", -20, -1, MISMATCH_DEFAULT)
            gap_open = st.number_input("Gap open", -30, -1, GAP_OPEN_DEFAULT)
            gap_ext = st.number_input("Gap extend", -10, 0, GAP_EXT_DEFAULT)
    params = (match, mismatch, gap_open, gap_ext) if ref_text is not None else \
             (MATCH_DEFAULT, MISMATCH_DEFAULT, GAP_OPEN_DEFAULT, GAP_EXT_DEFAULT)

    if not no_ref and not ref:
        st.info("⬅️ Paste or upload a reference amplicon sequence, or enable “No reference”.")
        return
    if fq is None:
        st.info("⬅️ Upload a FASTQ file to view reads.")
        if ref:
            st.write(f"Reference loaded: **{len(ref)} bp**")
        return

    counts, total = parse_fastq(fq.getvalue(), fq.name)
    uniq = len(counts)
    ranked = counts.most_common()
    ranked = [(s, c) for s, c in ranked if c >= min_count]
    if not ranked:
        st.warning("No reads pass the minimum-count filter.")
        return

    if no_ref:
        with st.spinner("Auto-assembling consensus reference from most abundant reads…"):
            ref = build_auto_reference(tuple(s for s, _ in ranked),
                                       tuple(c for _, c in ranked), params, autorc)
        ref_label = "consensus (auto)"
        if not ref:
            st.warning("Could not assemble a reference from the reads.")
            return
        st.info(f"Auto-assembled a **{len(ref)} bp** consensus reference from the top reads "
                "(anchored on the most abundant read, majority-polished). "
                "Provide a reference in the sidebar to override.")
    else:
        ref_label = "reference"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total reads", f"{total:,}")
    c2.metric("Unique reads", f"{uniq:,}")
    top_share = (sum(c for _, c in ranked[:top_n]) / total * 100) if total else 0
    c3.metric(f"Top {top_n} share", f"{top_share:.1f}%")
    c4.metric("Consensus" if no_ref else "Reference", f"{len(ref)} bp")

    entries = [{"read": s, "count": c, "pct": c / total * 100} for s, c in ranked[:top_n]]

    with st.spinner(f"Aligning {len(entries)} reads to reference…"):
        html, parsed = build_pileup_html(ref, entries, params, autorc=autorc, dots=dots,
                                          font_px=font_px, show_ruler=show_ruler,
                                          ref_label=ref_label)

    st.subheader("Pileup")
    st.markdown(
        "<div style='background:#ffffff;color:#111;padding:6px 10px;"
        "border-radius:6px;display:inline-block'>"
        "Legend: reference bases colored by nucleotide · "
        "<span style='background:#ffd6d6;color:#c00;font-weight:700'>&nbsp;mismatch&nbsp;</span> · "
        "<span style='background:#d9d9d9;color:#666'>&nbsp;-&nbsp;deletion&nbsp;</span> · "
        "<span style='background:#efd9ff;color:#7a1fa2;font-weight:700'>&nbsp;insertion&nbsp;</span> · "
        "<span style='color:#c9c9c9'>· match</span></div>",
        unsafe_allow_html=True)
    approx_h = min(1200, 90 + (len(entries) + 3) * (font_px + 6))
    st.components.v1.html(
        f"<div style='overflow-x:auto;background:#ffffff;color:#111;"
        f"border-radius:6px'>{html}</div>",
        height=approx_h, scrolling=True)

    # summary table + FASTA export
    st.subheader("Ranked reads")
    df = pd.DataFrame([
        {"rank": i + 1, "count": p["count"], "pct": round(p["pct"], 2),
         "strand": p["strand"], "len": len(p["read"]),
         "aln_score": round(p["score"], 1), "sequence": p["read"]}
        for i, p in enumerate(parsed)])
    st.dataframe(df, use_container_width=True, hide_index=True)

    prefix = fq.name.split("_S")[0].split(".")[0]
    fasta = "".join(f">{prefix}_{i+1}_count{p['count']}_pct{p['pct']:.2f}\n{p['read']}\n"
                    for i, p in enumerate(parsed))
    st.download_button("⬇️ Download collapsed reads as FASTA", fasta,
                       file_name=f"{prefix}_collapsed.fasta", mime="text/plain")


if __name__ == "__main__":
    main()
