import argparse
import pandas as pd
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
from adtk.data import validate_series
from adtk.detector import PersistAD, LevelShiftAD
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import shared_memory
from typing import Tuple, List, Dict

# Suppress all the FutureWarning
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)



def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess time series data")
    parser.add_argument('--data_path', type=Path, required=True, help='Path to directory / file with input data')
    parser.add_argument('--output_dirpath', type=Path, required=True, help='Path to output directory')
    parser.add_argument('--hangs', action='store_true', help='Enable hang detection')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--n_jobs', type=int, default=None, help='Number of parallel jobs')
    return parser.parse_args()


def _infer_step(index: pd.DatetimeIndex) -> pd.Timedelta:
    """
    Infer uniform step (sampling period) from a datetime index.
    Uses median difference for robustness.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Series index must be a pandas DatetimeIndex.")
    if len(index) < 2:
        raise ValueError("Need at least two timestamps to infer a step.")
    diffs = pd.Series(index[1:] - index[:-1])
    step = diffs.median()
    if step <= pd.Timedelta(0):
        raise ValueError("Non-positive inferred step; index must be strictly increasing.")
    return step


def detect_hangs(
    s: pd.Series,
    critical_steps: int = 3,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    min_duration: pd.Timedelta | None = None,
    dropna: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Detect 'hang' (flatline) anomalies in a uniformly sampled pandas Series with a DatetimeIndex.

    A hang is flagged when consecutive step-to-step changes stay within tolerance for
    at least `critical_steps` (or enough steps to cover `min_duration`, if provided).
    Tolerance per step is: abs(diff) <= atol + rtol * max(|x_t|, |x_{t-1}|).

    Parameters
    ----------
    s : pd.Series
        Time series with DatetimeIndex; assumed uniform steps (small irregularities tolerated).
    critical_steps : int, default=3
        Minimum number of *consecutive steps* with no significant change.
        Note: a run of k "no-change" diffs corresponds to k+1 flat samples.
    atol : float, default=0.0
        Absolute tolerance for detecting 'no change'.
    rtol : float, default=0.0
        Relative tolerance (scaled by max of |x_t| and |x_{t-1}|).
    min_duration : pd.Timedelta, optional
        If given, require the hang to last at least this long (in addition to critical_steps).
    dropna : bool, default=True
        If True, NaNs break runs; if False, they propagate and will likely break anyway.

    Returns
    -------
    events : pd.DataFrame
        One row per detected hang with columns:
        ['start','end','n_steps','duration','value_min','value_max','value_range','stable_value'].
    is_hang : pd.Series (bool)
        Boolean mask aligned to s.index; True for timestamps inside any detected hang segment.
    """
    if dropna:
        # Work on a copy that keeps index but treats NaN as change-breakers later
        v = s.copy()
    else:
        v = s

    if not isinstance(v.index, pd.DatetimeIndex):
        raise TypeError("Series index must be a pandas DatetimeIndex.")

    if len(v) < 2:
        # Nothing to detect
        empty_events = pd.DataFrame(columns=[
            "start","end","n_steps","duration","value_min","value_max","value_range","stable_value"
        ])
        return empty_events, pd.Series(False, index=v.index)

    step = _infer_step(v.index)

    # Diff and tolerance
    delta = v.diff().abs()
    mag = pd.concat([v.abs(), v.abs().shift(1)], axis=1).max(axis=1)
    tol_series = (atol + rtol * mag).astype(float)

    # A True indicates the current step did NOT change significantly from previous
    no_change = (delta <= tol_series)
    no_change.iloc[0] = False  # first diff is undefined; start new runs only from index 1

    # Convert an optional min_duration to steps and combine with critical_steps
    required_steps = int(critical_steps)
    if min_duration is not None:
        steps_from_duration = int(np.ceil(min_duration / step))
        required_steps = max(required_steps, steps_from_duration)

    x = no_change.to_numpy(dtype=bool)
    n = x.shape[0]
    if n == 0:
        empty_events = pd.DataFrame(columns=[
            "start","end","n_steps","duration","value_min","value_max","value_range","stable_value"
        ])
        return empty_events, pd.Series(False, index=v.index)

    # ---- Robust run detection (no shape mismatches) ----
    # Pad with False on both sides, then look at transitions in int space
    if x.size == 0:
        empty_events = pd.DataFrame(columns=[
            "start","end","n_steps","duration","value_min","value_max","value_range","stable_value"
        ])
        return empty_events, pd.Series(False, index=v.index)

    pad = np.concatenate(([False], x, [False]))          # length n+2
    d = np.diff(pad.astype(np.int8))                     # length n+1
    starts = np.flatnonzero(d == 1)                      # False->True transitions
    ends   = np.flatnonzero(d == -1) - 1                 # True->False transitions (inclusive)
    # lengths are number of consecutive True entries in x
    lengths = ends - starts + 1
    # ----------------------------------------------------

    # Build outputs
    mask = pd.Series(False, index=v.index)
    rows = []

    for st, en, L in zip(starts, ends, lengths):
        if L >= required_steps:
            # This True-run is on diffs; the flat segment on the original series spans [st-1, en] inclusive
            seg_lo = st - 1
            if seg_lo < 0:  # safety, though no_change[0] is False
                seg_lo = 0
            seg_hi = en    # inclusive
            seg_slice = slice(seg_lo, seg_hi + 1)  # include last
            seg_values = v.iloc[seg_slice]

            seg_start = v.index[seg_lo]
            seg_end   = v.index[seg_hi]
            n_steps_segment = seg_hi - seg_lo  # number of steps = samples - 1
            duration = seg_end - seg_start

            mask.iloc[seg_slice] = True

            rows.append({
                "start": seg_start,
                "end": seg_end,
                "n_steps": int(n_steps_segment),
                "duration": duration,
                "value_min": float(np.nanmin(seg_values.values)),
                "value_max": float(np.nanmax(seg_values.values)),
                "value_range": float(np.nanmax(seg_values.values) - np.nanmin(seg_values.values)),
                "stable_value": float(np.nanmedian(seg_values.values)),
            })

    events = pd.DataFrame(rows, columns=[
        "start","end","n_steps","duration","value_min","value_max","value_range","stable_value"
    ]).sort_values("start").reset_index(drop=True)

    return events, mask


def _process_one_column(
    col_i: int,
    shm_name_data: str,
    shape: Tuple[int, int],
    dtype_str: str,
    shm_name_index: str,
    hangs: bool,
    critical_steps: int,
    result_shm_name: str,
) -> Tuple[int, List[Dict[str, str]]]:
    """
    Worker: computes anomaly mask for a single column and writes it into result shared array.
    Returns (column_index, errors_for_this_column).
    """
    errors: List[Dict[str, str]] = []

    # Reconnect to shared input matrix
    data_shm = shared_memory.SharedMemory(name=shm_name_data)
    data = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=data_shm.buf)

    # Reconnect to shared datetime index (int64 ns)
    idx_shm = shared_memory.SharedMemory(name=shm_name_index)
    idx_i8 = np.ndarray((shape[0],), dtype=np.int64, buffer=idx_shm.buf)
    dt_index = pd.to_datetime(idx_i8)

    # Reconnect to shared output matrix
    res_shm = shared_memory.SharedMemory(name=result_shm_name)
    res = np.ndarray(shape, dtype=bool, buffer=res_shm.buf)

    try:
        # Build Series for this column; create a working copy we can mask step-by-step
        col_vals = data[:, col_i]
        s = pd.Series(col_vals, index=dt_index, copy=True)
        anom = np.zeros(len(s), dtype=bool)

        # 1) PersistAD (forward)
        try:
            model = PersistAD(c=3.0, side='both')
            m = model.fit_detect(s).fillna(False).to_numpy()
            anom |= m
            s = s.mask(anom)  # knock out found anomalies before next detector
        except Exception as e:
            errors.append({'error': str(e), 'model': 'PersistAD (forward)'})
            # mirror your "continue" semantics: skip rest for this column
            res[:, col_i] = anom
            return col_i, errors

        # 2) PersistAD (reverse)
        try:
            model = PersistAD(c=3.0, side='both')
            m_rev = model.fit_detect(s.iloc[::-1]).fillna(False).iloc[::-1].to_numpy()
            anom |= m_rev
            s = s.mask(anom)
        except Exception as e:
            errors.append({'error': str(e), 'model': 'PersistAD (reverse)'})
            res[:, col_i] = anom
            return col_i, errors

        # 3) LevelShiftAD
        try:
            model = LevelShiftAD(c=3.0, side='both', window=5)
            m = model.fit_detect(s).fillna(False).to_numpy()
            anom |= m
            s = s.mask(anom)
        except Exception as e:
            errors.append({'error': str(e), 'model': 'LevelShiftAD'})
            res[:, col_i] = anom
            return col_i, errors

        # 4) Long constant periods (hangs)
        if hangs:
            try:
                _, is_hang = detect_hangs(s, critical_steps=critical_steps, atol=0.0, rtol=0.0)
                anom |= is_hang.fillna(False).to_numpy()
                s = s.mask(anom)
            except Exception as e:
                errors.append({'error': str(e), 'model': 'detect_hangs'})

        # Write this column’s mask into the shared result
        res[:, col_i] = anom
        return col_i, errors

    finally:
        # Always close shared memory handles
        for shm in (data_shm, idx_shm, res_shm):
            try:
                shm.close()
            except Exception:
                pass


def detect_anomalies_parallel(
    df: pd.DataFrame,
    hangs: bool = False,
    n_jobs: int | None = None,
    critical_steps: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, List[Dict[str, str]]]]:
    """
    Parallel version of your detect_anomalies that:
      - Shares the whole (N x D) numeric matrix and datetime index across processes
      - Processes each column in its own worker
      - Writes a shared (N x D) boolean anomaly matrix
    Returns: (anomalies_df[bool], errors_dict)
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df.index must be a DatetimeIndex.")
    if not np.issubdtype(df.to_numpy(copy=False).dtype, np.number):
        raise TypeError("df must be purely numeric (float/int).")

    # Make one contiguous numeric matrix (float64) — one copy we’ll share
    data = np.ascontiguousarray(df.to_numpy(dtype=np.float64, copy=True))
    n_rows, n_cols = data.shape

    # Serialize datetime index as int64 nanoseconds to shared memory
    idx_i8 = df.index.view("i8")  # int64 ns
    idx_bytes = idx_i8.nbytes

    # Allocate shared memory blocks
    shm_data = shared_memory.SharedMemory(create=True, size=data.nbytes)
    shm_idx = shared_memory.SharedMemory(create=True, size=idx_bytes)
    shm_res = shared_memory.SharedMemory(create=True, size=n_rows * n_cols)  # bool = 1 byte

    try:
        # Attach and fill input arrays in shared memory
        shm_data_arr = np.ndarray((n_rows, n_cols), dtype=np.float64, buffer=shm_data.buf)
        shm_data_arr[:] = data

        shm_idx_arr = np.ndarray((n_rows,), dtype=np.int64, buffer=shm_idx.buf)
        shm_idx_arr[:] = idx_i8

        # Initialize result array (all False)
        shm_res_arr = np.ndarray((n_rows, n_cols), dtype=bool, buffer=shm_res.buf)
        shm_res_arr[:] = False

        # Launch workers
        max_workers = n_jobs or os.cpu_count() or 1
        futures = []
        errors: Dict[str, List[Dict[str, str]]] = {}

        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for col_i in range(n_cols):
                fut = ex.submit(
                    _process_one_column,
                    col_i,
                    shm_data.name,
                    (n_rows, n_cols),
                    str(np.float64().dtype),
                    shm_idx.name,
                    hangs,
                    critical_steps,
                    shm_res.name,
                )
                futures.append(fut)

            for fut in tqdm(as_completed(futures), total=len(futures), desc="Detecting anomalies (parallel)"):
                col_i, errs = fut.result()
                if errs:
                    errors[df.columns[col_i]] = errs

        # Build result DataFrame from shared result array
        anomalies = pd.DataFrame(np.array(shm_res_arr, copy=True), index=df.index, columns=df.columns)
        return anomalies, errors

    finally:
        # Close + unlink shared memory blocks from parent
        try:
            shm_data.close(); shm_data.unlink()
        except Exception:
            pass
        try:
            shm_idx.close(); shm_idx.unlink()
        except Exception:
            pass
        try:
            shm_res.close(); shm_res.unlink()
        except Exception:
            pass


def main(args):
    if args.data_path.is_dir():
        # Read TI list
        df_ti = pd.read_csv(args.data_path / 'ti_inputs.csv')
        df_ti['LOGTI'] = df_ti['LOGTI'].astype(int)

        # Read TI values
        ti_numbers = df_ti['LOGTI'].unique()
        if args.debug:
            ti_numbers = ti_numbers[:10]  # Limit to first 10 for debugging

        dfs = []
        for ti_number in tqdm(ti_numbers):
            filepath = Path(args.data_path / f'ti_parquet/ТИ_{ti_number}.parquet')
            if not filepath.exists():
                continue
            df = pd.read_parquet(filepath)
            df = df[['value']].rename(columns={'value': ti_number})
            df = df.map(lambda x: np.nan if x is None else x)
            if df[ti_number].isna().all():
                continue
            dfs.append(df)
        df = pd.concat(dfs, axis=1)

        # Save the raw DataFrame
        df.to_parquet(args.output_dirpath / 'raw_ti.parquet')
    else:
        assert args.data_path.is_file(), "Data path must be a directory or a file."
        assert args.data_path.suffix == '.parquet', "Input file must be a Parquet file."
        df = pd.read_parquet(args.data_path)

    # Validate data for ADTK
    df = validate_series(df)

    # Detect anomalies
    anomalies, _ = detect_anomalies_parallel(df, hangs=args.hangs, n_jobs=args.n_jobs)

    # Save the anomalies DataFrame
    df_anomalies = pd.DataFrame(anomalies, columns=df.columns, index=df.index)
    df_anomalies.to_parquet(args.output_dirpath / 'anomalies_ti.parquet')
    
    # Clean up the DataFrame
    df[:] = np.where(
        anomalies, np.nan, df.values
    )

    # Save the cleaned DataFrame
    df.to_parquet(args.output_dirpath / 'cleaned_ti.parquet')


if __name__ == "__main__":
    args = parse_args()
    main(args)
