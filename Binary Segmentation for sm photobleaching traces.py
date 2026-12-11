import io
import math
import numpy as np
import pandas as pd
import streamlit as st
from scipy.io import loadmat
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, AutoMinorLocator


def extract_aoifits_matrix_from_source(source, intensity_col=7):
    """
    Load `aoifits.data` from a `.mat` or MATLAB-5.0 `.bin.dat` path or file-like
    object and pivot into a 2D `(n_aois, n_frames)` float array ordered by AOI
    and frame number. Default `intensity_col=7` (0-based) reads column 8
    (`integrated_aoi`). Missing `(aoi, frame)` pairs default to `0.0` so
    downstream cumulative sums and step detection never turn into NaNs.
    """
    raw = loadmat(source, squeeze_me=True, struct_as_record=False)
    aoifits = raw.get("aoifits")
    if aoifits is None:
        raise KeyError("Expected 'aoifits' struct in MAT file.")

    data = np.asarray(getattr(aoifits, "data", []), dtype=float)
    if data.ndim != 2 or data.shape[1] <= intensity_col:
        raise ValueError(
            f"Unexpected aoifits.data shape {data.shape} for column {intensity_col}."
        )

    aoi_nums = np.asarray(data[:, 0], dtype=int)
    frame_nums = np.asarray(data[:, 1], dtype=int)
    intensities = np.asarray(data[:, int(intensity_col)], dtype=float)

    unique_aois = np.unique(aoi_nums)
    unique_frames = np.unique(frame_nums)

    aoi_to_row = {int(a): r for r, a in enumerate(unique_aois)}
    frame_to_col = {int(f): c for c, f in enumerate(unique_frames)}

    mat = np.zeros((len(unique_aois), len(unique_frames)), dtype=float)
    for a, f, val in zip(aoi_nums, frame_nums, intensities):
        if np.isfinite(val):
            mat[aoi_to_row[int(a)], frame_to_col[int(f)]] = float(val)

    return mat, unique_aois, unique_frames


def is_matlab_bytes(file_name: str, file_bytes: bytes) -> bool:
    """Return True if filename ends with .mat or header starts with MATLAB."""
    if str(file_name).lower().endswith(".mat"):
        return True
    return file_bytes[:16].startswith(b"MATLAB")


def load_uploaded_dataset(uploaded_file, intensity_col=7) -> np.ndarray:
    """Load a 2D `(n_traces, n_frames)` float array from an uploaded CSV or MAT/AOI file."""
    raw_bytes = uploaded_file.getvalue()
    if is_matlab_bytes(uploaded_file.name, raw_bytes):
        mat, _, _ = extract_aoifits_matrix_from_source(
            io.BytesIO(raw_bytes), intensity_col=intensity_col
        )
        return np.asarray(mat, dtype=float)

    df = pd.read_csv(io.BytesIO(raw_bytes))
    arr = df.to_numpy(dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def estimate_trace_noise(y):
    """Estimate per-trace frame-to-frame noise sigma via MAD of first differences."""
    arr = np.asarray(y, dtype=float)
    if arr.size < 2:
        return 1.0
    diffs = np.diff(arr)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    sigma = mad / (0.6744897501960817 * math.sqrt(2.0))
    if sigma <= 1e-9:
        sigma = float(np.std(arr)) * 0.25
    return max(sigma, 1.0)


def estimate_init_intensity(y):
    """Estimate initial active trace intensity above background/noise."""
    arr = np.asarray(y, dtype=float)
    if arr.size == 0:
        return 1.0
    head = arr[: min(5, arr.size)]
    peak_est = float(np.percentile(head, 80)) if head.size else float(np.max(arr))
    floor_est = float(np.percentile(arr, 10))
    span = max(
        peak_est - floor_est,
        float(np.max(arr) - np.min(arr)) * 0.25,
        abs(peak_est),
        1.0,
    )
    return max(span, 1.0)


def resolve_effective_threshold(trace, threshold, thresh_mode="raw", noise_mult=2.5):
    """
    Resolve per-trace effective raw-intensity threshold:
    - thresh_mode == "raw": uses `threshold` directly in intensity units.
    - thresh_mode == "rel_init": scales as `(threshold / 100) * i0` and clamps against
      a per-trace noise floor (`noise_mult * sigma`).
    Returns (eff_thresh, i0, sigma).
    """
    i0 = estimate_init_intensity(trace)
    sigma = estimate_trace_noise(trace)
    noise_floor = max(1.0, float(noise_mult) * sigma)
    if thresh_mode == "rel_init":
        frac = max(0.001, float(threshold) / 100.0)
        eff = max(noise_floor, frac * i0)
        return eff, i0, sigma
    return max(1.0, float(threshold)), i0, sigma


def consolidate_step_states(y, changepoints, raw_levels, eff_thresh):
    """
    Build final step-counted states from raw changepoints/levels so that every
    boundary between consecutive final states corresponds to a downward step
    (`next_level - cur_level < -0.5 * eff_thresh`).
    """
    n = len(y)
    if n == 0 or len(raw_levels) <= 1:
        cps = np.array([0, n], dtype=int)
        lvls = np.array([float(np.mean(y)) if n else 0.0], dtype=float)
        dwells = np.diff(cps).astype(int)
        return cps, lvls, dwells, 0

    step_cutoff = -0.5 * float(eff_thresh)
    raw_segs = [
        (int(changepoints[i]), int(changepoints[i + 1]))
        for i in range(len(raw_levels))
    ]

    merged_segs = [raw_segs[0]]
    merged_lvls = [float(np.mean(y[raw_segs[0][0] : raw_segs[0][1]]))]

    for seg_a, seg_b in raw_segs[1:]:
        cand_lvl = float(np.mean(y[seg_a:seg_b]))
        cur_lvl = merged_lvls[-1]
        if (cand_lvl - cur_lvl) < step_cutoff:
            merged_segs.append((seg_a, seg_b))
            merged_lvls.append(cand_lvl)
        else:
            prev_a, _ = merged_segs[-1]
            comb_seg = (prev_a, seg_b)
            merged_segs[-1] = comb_seg
            merged_lvls[-1] = float(np.mean(y[comb_seg[0] : comb_seg[1]]))

    final_cps = np.array([merged_segs[0][0]] + [b for _, b in merged_segs], dtype=int)
    final_levels = np.array(merged_lvls, dtype=float)
    dwell_frames = np.diff(final_cps).astype(int)
    down_steps = max(0, len(final_levels) - 1)
    return final_cps, final_levels, dwell_frames, down_steps


def _consolidate_with_custom_cps(y, custom_cps, eff_thresh):
    """Recompute segment means, dwells, and downward steps from a changepoint array."""
    n = len(y)
    if n == 0:
        return (
            np.array([0, 0], dtype=int),
            np.array([0.0], dtype=float),
            np.array([0], dtype=int),
            0,
        )
    cps = np.unique(np.clip(np.asarray(custom_cps, dtype=int), 0, n))
    if len(cps) == 0 or cps[0] != 0:
        cps = np.concatenate([[0], cps])
    if cps[-1] != n:
        cps = np.concatenate([cps, [n]])

    valid_cps = [int(cps[0])]
    for val in cps[1:]:
        if int(val) > valid_cps[-1]:
            valid_cps.append(int(val))
    cps = np.array(valid_cps, dtype=int)

    if len(cps) <= 2:
        lvl = np.array([float(np.mean(y))], dtype=float)
        dwells = np.array([n], dtype=int)
        return cps, lvl, dwells, 0

    raw_levels = np.array(
        [float(np.mean(y[cps[i] : cps[i + 1]])) for i in range(len(cps) - 1)],
        dtype=float,
    )
    return consolidate_step_states(y, cps, raw_levels, eff_thresh)


def detect_steps_trace(
    trace,
    threshold=40000.0,
    min_len=4,
    drift_win=0,
    allow_leading_1frame=True,
    thresh_mode="raw",
    noise_mult=2.5,
    snr_mult=1.5,
    custom_cps=None,
):
    """
    Binary-segmentation step detector with local segment noise/SNR gating and
    final step-state consolidation (or manual changepoint override when provided).
    """
    y = np.nan_to_num(np.asarray(trace, dtype=float), nan=0.0, posinf=0.0, neginf=0.0).copy()
    n = len(y)
    if n < 2:
        lvl = np.array([float(np.mean(y)) if n else 0.0], dtype=float)
        cps = np.array([0, n], dtype=int)
        dwell_frames = np.array([n], dtype=int)
        eff, i0, sig = resolve_effective_threshold(
            y, threshold, thresh_mode=thresh_mode, noise_mult=noise_mult
        )
        return cps, lvl, 0, y, dwell_frames, eff, i0, sig

    if drift_win and int(drift_win) > 1:
        s = (
            pd.Series(y)
            .rolling(int(drift_win), center=True, min_periods=1)
            .median()
            .to_numpy()
        )
        y = y - (s - s[-1])

    eff_thresh, i0, sig = resolve_effective_threshold(
        y, threshold, thresh_mode=thresh_mode, noise_mult=noise_mult
    )

    if custom_cps is not None:
        changepoints, levels, dwell_frames, down_steps = _consolidate_with_custom_cps(
            y, custom_cps, eff_thresh
        )
        return changepoints, levels, down_steps, y, dwell_frames, eff_thresh, i0, sig

    csum = np.concatenate([[0.0], np.cumsum(y)])
    csum2 = np.concatenate([[0.0], np.cumsum(y ** 2)])

    def seg_sse(a, b):
        length = b - a
        if length <= 0:
            return 0.0
        mean = (csum[b] - csum[a]) / length
        return max(0.0, float((csum2[b] - csum2[a]) - length * (mean ** 2)))

    penalty = max(1.0, float(eff_thresh)) ** 2
    min_len = max(1, int(min_len))
    snr_req = max(0.0, float(snr_mult))
    segments = [(0, n)]

    while True:
        best_gain = 0.0
        best_split = None
        best_idx = None

        for idx, (a, b) in enumerate(segments):
            if b - a < 2:
                continue
            parent_sse = seg_sse(a, b)
            seg_len = b - a
            local_std = math.sqrt(parent_sse / max(1, seg_len - 1)) if seg_len > 1 else sig
            noise_scale = max(sig, local_std, 1.0)

            cand_splits = []
            if b - a >= 2 * min_len:
                cand_splits.append(np.arange(a + min_len, b - min_len + 1))
            if allow_leading_1frame and a == 0 and (b - 1) >= min_len:
                cand_splits.append(np.array([1], dtype=int))

            if not cand_splits:
                continue

            splits = np.unique(np.concatenate(cand_splits))
            len1 = splits - a
            len2 = b - splits
            mean1 = (csum[splits] - csum[a]) / len1
            mean2 = (csum[b] - csum[splits]) / len2
            sse1 = (csum2[splits] - csum2[a]) - len1 * (mean1 ** 2)
            sse2 = (csum2[b] - csum2[splits]) - len2 * (mean2 ** 2)
            gains = parent_sse - (sse1 + sse2)

            if snr_req > 0.0:
                se_diff = noise_scale * np.sqrt((1.0 / len1) + (1.0 / len2))
                snr_vals = np.abs(mean2 - mean1) / np.maximum(se_diff, 1e-9)
                valid_mask = (gains >= penalty) & (snr_vals >= snr_req)
            else:
                valid_mask = gains >= penalty

            if not np.any(valid_mask):
                continue

            masked_gains = np.where(valid_mask, gains, -1.0)
            max_i = int(np.argmax(masked_gains))
            if masked_gains[max_i] > best_gain:
                best_gain = float(masked_gains[max_i])
                best_split = int(splits[max_i])
                best_idx = idx

        if best_split is not None:
            a, b = segments[best_idx]
            segments[best_idx : best_idx + 1] = [(a, best_split), (best_split, b)]
        else:
            break

    raw_cps = np.array([0] + [b for _, b in segments], dtype=int)
    raw_levels = np.array([float(np.mean(y[a:b])) for a, b in segments], dtype=float)
    changepoints, levels, dwell_frames, down_steps = consolidate_step_states(
        y, raw_cps, raw_levels, eff_thresh
    )
    return changepoints, levels, down_steps, y, dwell_frames, eff_thresh, i0, sig


def analyze_matrix(
    vals,
    file_label,
    threshold,
    min_len,
    drift_win,
    dt_sec,
    lead1,
    trim,
    start_frame,
    thresh_mode="raw",
    noise_mult=2.5,
    snr_mult=1.5,
    checked_indices=None,
    ignore_checked=False,
    omit_final_cum_in_excel=False,
    wide_state_columns=False,
    custom_cps_map=None,
):
    """Run step & dwell-time analysis across traces in a 2D `(n_traces, n_frames)` array."""
    trace_rows = []
    dwell_rows = []
    n_traces, n_frames = vals.shape
    sf = max(0, min(max(0, n_frames - 2), int(start_frame))) if trim else 0
    checked_set = set(int(x) for x in checked_indices) if checked_indices is not None else set()
    cps_overrides = custom_cps_map or {}

    for i in range(n_traces):
        is_checked = i in checked_set
        if ignore_checked and is_checked:
            continue
        tr = vals[i, sf:] if trim else vals[i]
        cps, lvls, down_steps, _, dwells, eff_th, i0, sig = detect_steps_trace(
            tr,
            threshold=threshold,
            min_len=min_len,
            drift_win=drift_win,
            allow_leading_1frame=lead1,
            thresh_mode=thresh_mode,
            noise_mult=noise_mult,
            snr_mult=snr_mult,
            custom_cps=cps_overrides.get(i),
        )
        dwell_f_list = [int(d) for d in dwells]
        dwell_s_list = [round(int(d) * dt_sec, 6) for d in dwells]
        n_states = len(lvls)
        last_idx = n_states - 1

        cum_f_list = []
        cum_s_list = []
        running_f = 0
        for s_i, d_f in enumerate(dwell_f_list):
            running_f += d_f
            if omit_final_cum_in_excel and s_i == last_idx:
                cum_f_list.append(None)
                cum_s_list.append(None)
            else:
                cum_f_list.append(running_f)
                cum_s_list.append(round(running_f * dt_sec, 6))

        base_row = {
            "file": file_label,
            "trace_idx": i,
            "ignored_checked": is_checked,
            "manual_edit": i in cps_overrides,
            "thresh_mode": thresh_mode,
            "threshold_input": threshold,
            "effective_threshold": eff_th,
            "est_init_intensity": i0,
            "est_noise_sigma": sig,
            "snr_mult": snr_mult,
            "n_step_states": n_states,
            "downward_steps": down_steps,
            "init_level": lvls[0],
            "final_level": lvls[-1],
            "total_drop": lvls[0] - lvls[-1],
            "mean_dwell_frames": float(np.mean(dwell_f_list)) if dwell_f_list else 0.0,
            "mean_dwell_sec": float(np.mean(dwell_s_list)) if dwell_s_list else 0.0,
        }

        if wide_state_columns:
            for s_i, (lvl, d_f, d_s, c_f, c_s) in enumerate(
                zip(lvls, dwell_f_list, dwell_s_list, cum_f_list, cum_s_list)
            ):
                base_row[f"state_intensity_S{s_i}"] = float(lvl)
                base_row[f"dwell_frames_S{s_i}"] = d_f
                base_row[f"dwell_sec_S{s_i}"] = d_s
                if not (omit_final_cum_in_excel and s_i == last_idx):
                    base_row[f"sm_cum_dwell_frames_S{s_i}"] = c_f
                    base_row[f"sm_cum_dwell_sec_S{s_i}"] = c_s
        else:
            base_row["dwell_frames_list"] = ";".join(str(x) for x in dwell_f_list)
            base_row["dwell_sec_list"] = ";".join(f"{x:.4f}" for x in dwell_s_list)
            base_row["sm_cum_dwell_frames_list"] = ";".join(
                "" if x is None else str(x) for x in cum_f_list
            )
            base_row["sm_cum_dwell_sec_list"] = ";".join(
                "" if x is None else f"{x:.4f}" for x in cum_s_list
            )

        trace_rows.append(base_row)

        for s_i, (lvl, d_f, c_f, c_s) in enumerate(
            zip(lvls, dwell_f_list, cum_f_list, cum_s_list)
        ):
            start_f = int(cps[s_i]) + sf
            end_f = int(cps[s_i + 1]) + sf
            dwell_rows.append(
                {
                    "file": file_label,
                    "trace_idx": i,
                    "ignored_checked": is_checked,
                    "state_idx": s_i,
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "dwell_frames": d_f,
                    "dwell_sec": round(d_f * dt_sec, 6),
                    "sm_cum_dwell_frames": c_f,
                    "sm_cum_dwell_sec": c_s,
                    "mean_intensity": float(lvl),
                }
            )
    return trace_rows, dwell_rows


def plot_single_on_ax(
    ax,
    arr,
    idx,
    thresh,
    min_len,
    drift_win,
    dt_sec,
    lead1,
    thresh_mode,
    snr_mult,
    trim,
    start_frame,
    disp_start_frame=0,
    disp_end_frame=None,
    show_overlay=True,
    is_ignored=False,
    show_legend=True,
    custom_cps=None,
):
    row = arr[idx]
    if trim:
        offset = max(0, min(len(row) - 2, int(start_frame)))
        tr = row[offset:]
    else:
        offset = 0
        tr = row

    cps, lvls, down_steps, corr, dwell_frames, eff_th, i0, sig = detect_steps_trace(
        tr,
        threshold=thresh,
        min_len=min_len,
        drift_win=drift_win,
        allow_leading_1frame=lead1,
        thresh_mode=thresh_mode,
        snr_mult=snr_mult,
        custom_cps=custom_cps,
    )
    x = np.arange(len(corr)) + offset

    ax.plot(x, corr, lw=0.9, alpha=0.85, label="Trace")

    if show_overlay:
        for s_i in range(len(lvls)):
            a, b = cps[s_i], cps[s_i + 1]
            if b > a:
                if (b - a) == 1:
                    x_start = x[a] - 0.45
                    x_end = x[a] + 0.45
                else:
                    x_start = x[a]
                    x_end = x[b - 1]
                ax.hlines(
                    lvls[s_i],
                    x_start,
                    x_end,
                    colors="crimson",
                    lw=2.0,
                    label="Step State" if s_i == 0 else "",
                )
            if s_i > 0 and a < len(x):
                ax.axvline(x[a], color="darkorange", ls="--", lw=0.9, alpha=0.85)

    max_frame_val = int(x[-1]) if len(x) else 0
    win_start = int(disp_start_frame)
    win_end = (
        max_frame_val
        if disp_end_frame is None
        else max(win_start + 1, int(disp_end_frame))
    )
    ax.set_xlim(win_start, win_end)

    span = max(1, win_end - win_start)
    if span <= 60:
        major_step = 5
        minor_n = 5
    elif span <= 250:
        major_step = 10
        minor_n = 5
    elif span <= 1000:
        major_step = 50
        minor_n = 5
    else:
        major_step = max(100, int(round((span / 10) / 50.0) * 50))
        minor_n = 5

    ax.xaxis.set_major_locator(MultipleLocator(major_step))
    ax.xaxis.set_minor_locator(AutoMinorLocator(minor_n))
    ax.grid(axis="x", which="major", linestyle=":", linewidth=0.6, alpha=0.55)
    ax.grid(axis="x", which="minor", linestyle=":", linewidth=0.4, alpha=0.28)

    ign_tag = " [IGNORED]" if is_ignored else ""
    man_tag = " [MANUAL]" if custom_cps is not None else ""
    ax.set_title(
        f"Trace {idx}{ign_tag}{man_tag} | States: {len(lvls)} | Down: {down_steps}",
        fontsize=8.5,
        pad=3,
    )
    ax.set_xlabel("Frame", fontsize=7.5, labelpad=1)
    ax.set_ylabel("Intensity", fontsize=7.5, labelpad=1)
    ax.tick_params(axis="x", which="both", labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    if show_legend:
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper right", fontsize=7)

    return len(lvls), down_steps, corr, cps, lvls, dwell_frames, eff_th, i0, sig


def build_figure(
    datasets,
    group_info,
    view_mode,
    active_trace_idx,
    params,
    ignored_map,
    disp_start_frame=0,
    disp_end_frame=None,
    show_overlay=True,
    custom_cps_map=None,
):
    thresh, min_len, drift_win, dt_sec, lead1, trim, sf, thresh_mode, snr_mult = params
    cps_overrides = custom_cps_map or {}

    if view_mode == "Multi-Trace Grid":
        f_idx = group_info["file_idx"]
        indices = group_info["trace_indices"]
        _, arr = datasets[f_idx]
        n_panels = len(indices)
        ncols = 2 if n_panels <= 4 else (3 if n_panels <= 6 else 4)
        nrows = int(math.ceil(n_panels / ncols))
        fig = Figure(figsize=(12.0, max(5.2, 2.35 * nrows)), dpi=110)
        axes = fig.subplots(nrows, ncols, squeeze=False)
        ignored_set = ignored_map.get(f_idx, set())

        for p_i, t_idx in enumerate(indices):
            r, c = divmod(p_i, ncols)
            plot_single_on_ax(
                axes[r][c],
                arr,
                t_idx,
                thresh,
                min_len,
                drift_win,
                dt_sec,
                lead1,
                thresh_mode,
                snr_mult,
                trim,
                sf,
                disp_start_frame=disp_start_frame,
                disp_end_frame=disp_end_frame,
                show_overlay=show_overlay,
                is_ignored=(t_idx in ignored_set),
                show_legend=(p_i == 0),
                custom_cps=cps_overrides.get((f_idx, t_idx)),
            )
        for p_i in range(n_panels, nrows * ncols):
            r, c = divmod(p_i, ncols)
            axes[r][c].axis("off")
    else:
        f_idx = group_info["file_idx"]
        _, arr = datasets[f_idx]
        ignored_set = ignored_map.get(f_idx, set())
        fig = Figure(figsize=(12.0, 4.8), dpi=110)
        ax = fig.add_subplot(111)
        plot_single_on_ax(
            ax,
            arr,
            active_trace_idx,
            thresh,
            min_len,
            drift_win,
            dt_sec,
            lead1,
            thresh_mode,
            snr_mult,
            trim,
            sf,
            disp_start_frame=disp_start_frame,
            disp_end_frame=disp_end_frame,
            show_overlay=show_overlay,
            is_ignored=(active_trace_idx in ignored_set),
            show_legend=True,
            custom_cps=cps_overrides.get((f_idx, active_trace_idx)),
        )

    fig.tight_layout(pad=0.5, h_pad=0.8, w_pad=0.8)
    return fig


def build_excel_bytes(datasets, params, ignored_map, ignore_checked, custom_cps_map=None):
    thresh, min_len, drift_win, dt_sec, lead1, trim, sf, thresh_mode, snr_mult = params
    cps_overrides = custom_cps_map or {}
    all_traces = []
    all_dwells = []
    file_summaries = []

    for f_idx, (file_name, arr) in enumerate(datasets):
        checked_set = ignored_map.get(f_idx, set())
        file_cps_map = {k[1]: v for k, v in cps_overrides.items() if k[0] == f_idx}
        t_rows, d_rows = analyze_matrix(
            arr,
            file_name,
            thresh,
            min_len,
            drift_win,
            dt_sec,
            lead1,
            trim,
            sf,
            thresh_mode=thresh_mode,
            snr_mult=snr_mult,
            checked_indices=checked_set,
            ignore_checked=ignore_checked,
            omit_final_cum_in_excel=True,
            wide_state_columns=False,
            custom_cps_map=file_cps_map,
        )
        all_traces.extend(t_rows)
        all_dwells.extend(d_rows)

        t_df = pd.DataFrame(t_rows)
        d_df = pd.DataFrame(d_rows)
        file_summaries.append(
            {
                "file": file_name,
                "n_exported_traces": len(t_df),
                "n_ignored_checked_traces": len(checked_set) if ignore_checked else 0,
                "n_manual_edited_traces": len(file_cps_map),
                "ignore_checked_mode": ignore_checked,
                "mean_downward_steps": float(t_df["downward_steps"].mean()) if len(t_df) else 0.0,
                "mean_step_states": float(t_df["n_step_states"].mean()) if len(t_df) else 0.0,
                "mean_dwell_frames": float(d_df["dwell_frames"].mean()) if len(d_df) else 0.0,
                "mean_dwell_sec": float(d_df["dwell_sec"].mean()) if len(d_df) else 0.0,
                "thresh_mode": thresh_mode,
                "threshold_input": thresh,
                "snr_mult": snr_mult,
                "min_step_len": min_len,
                "drift_win": drift_win,
                "frame_time_sec": dt_sec,
                "allow_leading_1frame": lead1,
            }
        )

    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        pd.DataFrame(file_summaries).to_excel(writer, sheet_name="File_Summary", index=False)
        pd.DataFrame(all_traces).to_excel(writer, sheet_name="All_Traces", index=False)
        pd.DataFrame(all_dwells).to_excel(writer, sheet_name="All_Dwells", index=False)
    out.seek(0)
    return out.getvalue(), all_traces


def main():
    st.set_page_config(page_title="PBSA Step & AOIFITS Trace Explorer", layout="wide")

    st.markdown(
        """
        <style>
        .block-container { padding-top: 3.5rem; padding-bottom: 0.85rem; }
        h1 { font-size: 1.5rem !important; line-height: 1.25 !important; margin-bottom: 0.25rem !important; padding-top: 0 !important; }
        div[data-testid="stMetric"] { padding: 0.15rem 0.4rem; }
        div[data-testid="stMetric"] label { font-size: 0.72rem; }
        div[data-testid="stMetricValue"] { font-size: 1.05rem; }
        div[data-testid="stVerticalBlock"] > div { gap: 0.45rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "ignored_map" not in st.session_state:
        st.session_state.ignored_map = {}
    if "group_idx" not in st.session_state:
        st.session_state.group_idx = 0
    if "custom_cps_map" not in st.session_state:
        st.session_state.custom_cps_map = {}
    if "single_trace_idx" not in st.session_state:
        st.session_state.single_trace_idx = 0
    if "last_selected_file_label" not in st.session_state:
        st.session_state.last_selected_file_label = None

    with st.sidebar:
        st.header("1. Upload Trace Files")
        uploaded_files = st.file_uploader(
            "Select .csv, .mat, or .bin.dat files",
            type=["csv", "mat", "dat"],
            accept_multiple_files=True,
        )
        intensity_col = st.number_input(
            "AOIFITS Data Column (0-based; 7 = col 8 integrated_aoi)",
            min_value=0,
            max_value=20,
            value=7,
            step=1,
        )

        st.header("2. View & Frame Window")
        view_mode = st.radio(
            "Display Mode",
            options=["Multi-Trace Grid", "Single Trace"],
            horizontal=True,
        )
        plots_per_group = st.number_input(
            "Plots per Grid Group",
            min_value=1,
            max_value=24,
            value=6,
            step=1,
        )
        show_overlay = st.checkbox("Show step overlay (red & orange lines)", value=True)
        use_frame_window = st.checkbox("Limit displayed frame range", value=False)
        disp_start_frame = st.number_input(
            "Display start frame", min_value=-500, max_value=100000, value=0, step=1
        )
        disp_end_frame = st.number_input(
            "Display end frame", min_value=1, max_value=100000, value=150, step=1
        )

        st.header("3. Step Detection Parameters")
        trim = st.checkbox("Trim pre-laser frames", value=True)
        start_frame = st.number_input("Start frame", min_value=0, max_value=2000, value=4, step=1)
        dt_sec = st.number_input(
            "Frame time (s)",
            min_value=0.0001,
            max_value=60.0,
            value=0.1,
            step=0.05,
            format="%.4f",
        )
        lead1 = st.checkbox("Allow 1-frame initial state", value=True)

        thresh_mode_label = st.radio(
            "Threshold Mode",
            options=["Raw Intensity", "% of Initial Spot"],
            horizontal=True,
        )
        thresh_mode = "raw" if thresh_mode_label == "Raw Intensity" else "rel_init"
        if thresh_mode == "raw":
            threshold = st.number_input(
                "Step Threshold (intensity units)",
                min_value=1.0,
                max_value=5000000.0,
                value=40000.0,
                step=1000.0,
            )
        else:
            threshold = st.slider(
                "Step Threshold (% of Initial Spot)",
                min_value=5.0,
                max_value=100.0,
                value=25.0,
                step=1.0,
            )

        snr_mult = st.slider("Min Step SNR (0 = off)", min_value=0.0, max_value=25.0, value=1.5, step=0.5)
        min_len = st.slider("Min Step Length (frames)", min_value=1, max_value=50, value=4, step=1)
        drift_win = st.slider("Drift Removal Window (0 = off)", min_value=0, max_value=301, value=0, step=1)

        st.header("4. Export & Manual Edits")
        ignore_checked = st.checkbox("Ignore checkmarked traces on export", value=False)
        if st.session_state.custom_cps_map:
            if st.button("Clear All Manual Step Edits", use_container_width=True):
                st.session_state.custom_cps_map = {}
                st.rerun()

    if "prev_plots_per_group" not in st.session_state:
        st.session_state.prev_plots_per_group = int(plots_per_group)
    if int(plots_per_group) != st.session_state.prev_plots_per_group:
        st.session_state.prev_plots_per_group = int(plots_per_group)
        st.session_state.group_idx = 0

    if not uploaded_files:
        st.info(
            "Upload one or more `.csv`, `.mat`, or MATLAB-header `.bin.dat` files in the sidebar to begin."
        )
        return

    datasets = []
    for up in uploaded_files:
        try:
            arr = load_uploaded_dataset(up, intensity_col=int(intensity_col))
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
                st.error(f"{up.name} produced an invalid 2D array with shape {arr.shape}.")
                return
            datasets.append((up.name, arr))
        except Exception as exc:
            st.error(f"Failed to load {up.name}: {exc}")
            return

    groups = []
    for f_idx, (fname, arr) in enumerate(datasets):
        n_traces = arr.shape[0]
        n_pages = max(1, math.ceil(n_traces / int(plots_per_group)))
        for p in range(n_pages):
            s = p * int(plots_per_group)
            e = min(n_traces, s + int(plots_per_group))
            groups.append(
                {
                    "file_idx": f_idx,
                    "file_name": fname,
                    "page_in_file": p,
                    "pages_in_file": n_pages,
                    "trace_indices": list(range(s, e)),
                }
            )

    st.session_state.group_idx = max(0, min(len(groups) - 1, int(st.session_state.group_idx)))
    active_group = groups[st.session_state.group_idx]

    hdr_cols = st.columns([5, 2], vertical_alignment="center")
    with hdr_cols[0]:
        st.title("Single-Molecule Bleaching Step & AOIFITS Trace Explorer")
    with hdr_cols[1]:
        preview_fname, preview_arr = datasets[
            active_group["file_idx"] if view_mode == "Multi-Trace Grid" else 0
        ]
        st.metric("Active Shape", f"{preview_arr.shape[0]} traces × {preview_arr.shape[1]} frames")

    nav_cols = st.columns([1, 1, 3.2, 2.8], vertical_alignment="center")
    with nav_cols[0]:
        if st.button(
            "◀ Prev",
            disabled=(st.session_state.group_idx <= 0),
            use_container_width=True,
            key="btn_prev_group",
        ):
            st.session_state.group_idx = max(0, st.session_state.group_idx - 1)
            st.rerun()
    with nav_cols[1]:
        if st.button(
            "Next ▶",
            disabled=(st.session_state.group_idx >= len(groups) - 1),
            use_container_width=True,
            key="btn_next_group",
        ):
            st.session_state.group_idx = min(len(groups) - 1, st.session_state.group_idx + 1)
            st.rerun()
    with nav_cols[2]:
        file_options = [
            f"{i + 1}: {name} ({arr.shape[0]}x{arr.shape[1]})"
            for i, (name, arr) in enumerate(datasets)
        ]
        default_f_idx = active_group["file_idx"] if view_mode == "Multi-Trace Grid" else 0
        selected_file_label = st.selectbox(
            "Active File",
            options=file_options,
            index=default_f_idx,
            label_visibility="collapsed",
            key="active_file_select",
        )
        active_file_idx = file_options.index(selected_file_label)
        if selected_file_label != st.session_state.last_selected_file_label:
            st.session_state.last_selected_file_label = selected_file_label
            if view_mode == "Multi-Trace Grid":
                matching = [i for i, g in enumerate(groups) if g["file_idx"] == active_file_idx]
                if matching:
                    st.session_state.group_idx = matching[0]
                    active_group = groups[st.session_state.group_idx]
    with nav_cols[3]:
        active_fname, active_arr = datasets[active_file_idx]
        if view_mode == "Multi-Trace Grid":
            st.caption(
                f"Group {st.session_state.group_idx + 1}/{len(groups)} "
                f"(T{active_group['trace_indices'][0]}–T{active_group['trace_indices'][-1]})"
            )
        else:
            st.caption(f"File: {active_fname}")

    ignored_set = set(st.session_state.ignored_map.get(active_file_idx, set()))
    max_t = max(0, active_arr.shape[0] - 1)
    slider_key = f"trace_slider_f{active_file_idx}"
    if slider_key not in st.session_state:
        st.session_state[slider_key] = int(st.session_state.single_trace_idx)
    st.session_state[slider_key] = max(0, min(max_t, int(st.session_state[slider_key])))
    st.session_state.single_trace_idx = int(st.session_state[slider_key])

    if view_mode == "Single Trace":
        t_nav_cols = st.columns([1, 1, 4, 2], vertical_alignment="center")
        with t_nav_cols[0]:
            if st.button(
                "◀ Prev Trace",
                disabled=(st.session_state.single_trace_idx <= 0),
                use_container_width=True,
                key=f"btn_prev_trace_f{active_file_idx}",
            ):
                nxt = max(0, st.session_state.single_trace_idx - 1)
                st.session_state.single_trace_idx = nxt
                st.session_state[slider_key] = nxt
                st.rerun()
        with t_nav_cols[1]:
            if st.button(
                "Next Trace ▶",
                disabled=(st.session_state.single_trace_idx >= max_t),
                use_container_width=True,
                key=f"btn_next_trace_f{active_file_idx}",
            ):
                nxt = min(max_t, st.session_state.single_trace_idx + 1)
                st.session_state.single_trace_idx = nxt
                st.session_state[slider_key] = nxt
                st.rerun()
        with t_nav_cols[2]:
            active_trace_idx = int(
                st.slider(
                    "Trace Index",
                    min_value=0,
                    max_value=max_t,
                    step=1,
                    key=slider_key,
                )
            )
        st.session_state.single_trace_idx = active_trace_idx
        with t_nav_cols[3]:
            is_ign = st.checkbox(
                "Ignore this trace on export",
                value=(active_trace_idx in ignored_set),
                key=f"ign_single_f{active_file_idx}_t{active_trace_idx}",
            )
        if is_ign:
            ignored_set.add(active_trace_idx)
        else:
            ignored_set.discard(active_trace_idx)
        st.session_state.ignored_map[active_file_idx] = ignored_set

        sf_offset = max(0, min(max(0, active_arr.shape[1] - 2), int(start_frame))) if trim else 0
        tr_curr = active_arr[active_trace_idx, sf_offset:] if trim else active_arr[active_trace_idx]
        tr_len = len(tr_curr)
        trace_key = (active_file_idx, int(active_trace_idx))

        auto_cps, _, _, _, _, _, _, _ = detect_steps_trace(
            tr_curr,
            threshold=float(threshold),
            min_len=int(min_len),
            drift_win=int(drift_win),
            allow_leading_1frame=bool(lead1),
            thresh_mode=thresh_mode,
            snr_mult=float(snr_mult),
            custom_cps=None,
        )
        curr_cps = list(st.session_state.custom_cps_map.get(trace_key, auto_cps.tolist()))
        interior_cps = [int(c) for c in curr_cps if 0 < int(c) < tr_len]

        edit_cols = st.columns([2, 1.5, 2, 1.5, 1.5], vertical_alignment="center")
        with edit_cols[0]:
            new_cp_rel = st.number_input(
                "Add split (trimmed frame)",
                min_value=1,
                max_value=max(1, tr_len - 1),
                value=min(max(1, tr_len // 2), max(1, tr_len - 1)),
                step=1,
                key=f"add_cp_f{active_file_idx}_t{active_trace_idx}",
            )
        with edit_cols[1]:
            if st.button(
                "Add Changepoint",
                use_container_width=True,
                key=f"btn_add_f{active_file_idx}_t{active_trace_idx}",
            ):
                updated = sorted(set([0, tr_len] + interior_cps + [int(new_cp_rel)]))
                st.session_state.custom_cps_map[trace_key] = updated
                st.session_state.single_trace_idx = active_trace_idx
                st.rerun()
        with edit_cols[2]:
            rem_cp_rel = st.selectbox(
                "Remove split",
                options=interior_cps if interior_cps else [None],
                format_func=lambda v: "No interior splits" if v is None else f"Frame {v + sf_offset} (rel {v})",
                disabled=not bool(interior_cps),
                key=f"rem_cp_f{active_file_idx}_t{active_trace_idx}",
            )
        with edit_cols[3]:
            if st.button(
                "Remove Changepoint",
                disabled=not bool(interior_cps),
                use_container_width=True,
                key=f"btn_rem_f{active_file_idx}_t{active_trace_idx}",
            ):
                updated = [0] + [c for c in interior_cps if c != rem_cp_rel] + [tr_len]
                st.session_state.custom_cps_map[trace_key] = updated
                st.session_state.single_trace_idx = active_trace_idx
                st.rerun()
        with edit_cols[4]:
            if st.button(
                "Reset Trace",
                disabled=(trace_key not in st.session_state.custom_cps_map),
                use_container_width=True,
                key=f"btn_rst_f{active_file_idx}_t{active_trace_idx}",
            ):
                st.session_state.custom_cps_map.pop(trace_key, None)
                st.session_state.single_trace_idx = active_trace_idx
                st.rerun()
    else:
        active_trace_idx = active_group["trace_indices"][0]
        n_chk = len(active_group["trace_indices"])
        chk_cols = st.columns(min(6, max(1, n_chk)))
        for i_pos, t_idx in enumerate(active_group["trace_indices"]):
            col = chk_cols[i_pos % len(chk_cols)]
            checked_now = col.checkbox(
                f"Ign T{t_idx}",
                value=(t_idx in ignored_set),
                key=f"ign_f{active_file_idx}_t{t_idx}",
            )
            if checked_now:
                ignored_set.add(t_idx)
            else:
                ignored_set.discard(t_idx)
        st.session_state.ignored_map[active_file_idx] = ignored_set

    params = (
        float(threshold),
        int(min_len),
        int(drift_win),
        float(dt_sec),
        bool(lead1),
        bool(trim),
        int(start_frame),
        thresh_mode,
        float(snr_mult),
    )

    eff_start = int(disp_start_frame) if use_frame_window else 0
    eff_end = (
        max(eff_start + 1, int(disp_end_frame))
        if use_frame_window
        else max(1, active_arr.shape[1] - 1)
    )

    fig = build_figure(
        datasets,
        active_group,
        view_mode,
        active_trace_idx,
        params,
        st.session_state.ignored_map,
        disp_start_frame=eff_start,
        disp_end_frame=eff_end,
        show_overlay=bool(show_overlay),
        custom_cps_map=st.session_state.custom_cps_map,
    )
    st.pyplot(fig, use_container_width=True, clear_figure=True)

    file_cps_map = {
        k[1]: v for k, v in st.session_state.custom_cps_map.items() if k[0] == active_file_idx
    }
    trace_rows, _ = analyze_matrix(
        active_arr,
        active_fname,
        *params,
        checked_indices=ignored_set,
        ignore_checked=ignore_checked,
        omit_final_cum_in_excel=False,
        wide_state_columns=True,
        custom_cps_map=file_cps_map,
    )
    df_active_traces = pd.DataFrame(trace_rows)

    st.subheader("Active File Step Summary")
    st.caption(
        f"Ignored traces in {active_fname}: {len(ignored_set)} | "
        f"Manual edits: {len(file_cps_map)} | "
        f"Export filter: {'Ignoring checkmarked traces' if ignore_checked else 'Including all traces'}"
    )
    st.dataframe(df_active_traces, use_container_width=True, height=240)

    excel_bytes, all_export_traces = build_excel_bytes(
        datasets,
        params,
        st.session_state.ignored_map,
        ignore_checked,
        custom_cps_map=st.session_state.custom_cps_map,
    )
    csv_bytes = pd.DataFrame(all_export_traces).to_csv(index=False).encode("utf-8")

    dl_cols = st.columns(2)
    with dl_cols[0]:
        st.download_button(
            label="Download All Traces Summary (CSV)",
            data=csv_bytes,
            file_name=f"pbsa_traces_{thresh_mode}_{float(threshold):g}.csv",
            mime="text/csv",
        )
    with dl_cols[1]:
        st.download_button(
            label="Download Multi-File Workbook (Excel .xlsx)",
            data=excel_bytes,
            file_name=f"pbsa_multi_analysis_{thresh_mode}_{float(threshold):g}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


if __name__ == "__main__":
    main()