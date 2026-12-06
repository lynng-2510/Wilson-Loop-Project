from pathlib import Path
import numpy as np
import pandas as pd
import io

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

INPUT_WO_E = RESULTS / "spatial_wo_E_insertion_avg_RT_R1-4_T1-8_n1-100.csv"
INPUT_W_E_INSERT = RESULTS / "spatial_avg_RT_R1-4_T1-8_n1-100.csv"

OUT_L_WO_E = RESULTS / "spatial_wo_E_insertion_avg_RT_R1-4_T1-8_n1-100_jackknife.csv"
OUT_L_W_E_INSERT = RESULTS / "spatial_with_E_insertion_avg_RT_R1-4_T1-8_n1-100_jackknife.csv"
OUT_V0 = RESULTS / "V0_eff_RT_R1-4_T1-7_n1-100_jackknife.csv"
OUT_F0 = RESULTS / "F0_diff_RT_R2-4_T1-7_n1-100_jackknife.csv"
OUT_FE = RESULTS / "FE_direct_RT_R1-4_T1-8_n1-100_jackknife.csv"
OUT_COMPARE = RESULTS / "F0_vs_FE_compare_RT_R2-4_T1-7_n1-100.csv"

EXPECTED_CFGS = list(range(1, 101))
EXPECTED_T = list(range(1, 9))
EXPECTED_R = list(range(1, 5))
EXPECTED_NSRC = 24 ** 3


def load_raw_log(filepath):
    data_lines = []
    with open(filepath, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 6 and not parts[0].startswith(("#", "[", "R", "E", "A", "M", "T", "c")):
                try:
                    int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                    data_lines.append(",".join(parts))
                except ValueError:
                    continue
    csv_data = "cfg,T,R,Nsrc,Re,Im\n" + "\n".join(data_lines)
    df = pd.read_csv(io.StringIO(csv_data))
    df = df.drop_duplicates(subset=["cfg", "T", "R"]).reset_index(drop=True)
    return df


def validate_input(df):
    required = {"cfg", "T", "R", "Nsrc", "Re", "Im"}
    missing_column = required - set(df.columns)
    if missing_column:
        raise RuntimeError(f"Missing columns: {sorted(missing_column)}")

    cfgs = sorted(df["cfg"].unique().tolist())
    t_values = sorted(df["T"].unique().tolist())
    r_values = sorted(df["R"].unique().tolist())

    if cfgs != EXPECTED_CFGS:
        raise RuntimeError(f"Configuration IDs differ: {cfgs}")
    if t_values != EXPECTED_T:
        raise RuntimeError(f"Unexpected T values: {t_values}")
    if r_values != EXPECTED_R:
        raise RuntimeError(f"Unexpected R values: {r_values}")
    if len(df) != 3200:
        raise RuntimeError(f"Expected 3200 rows, found {len(df)}")

    bad_nsrc = df[df["Nsrc"] != EXPECTED_NSRC]
    if not bad_nsrc.empty:
        raise RuntimeError("Unexpected Nsrc values:\n" + bad_nsrc.to_string(index=False))

    expected_grid = {(T, R) for T in EXPECTED_T for R in EXPECTED_R}
    for cfg, group in df.groupby("cfg"):
        grid = set(zip(group["T"], group["R"]))
        if grid != expected_grid:
            raise RuntimeError(
                f"Grid mismatch for cfg={cfg}: "
                f"missing={sorted(expected_grid - grid)}, "
                f"extra={sorted(grid - expected_grid)}"
            )
    return cfgs


def jackknife_error(samples):
    samples = np.asarray(samples, dtype=float)
    n = len(samples)
    if n < 2:
        return np.nan
    center = samples.mean()
    return np.sqrt((n - 1) / n * np.sum((samples - center) ** 2))


def main():
    df_w_E_insert = load_raw_log(INPUT_W_E_INSERT)
    df_w_E_insert = df_w_E_insert.sort_values(["cfg", "T", "R"]).reset_index(drop=True)

    df_wo_E = load_raw_log(INPUT_WO_E)
    df_wo_E = df_wo_E.sort_values(["cfg", "T", "R"]).reset_index(drop=True)

    cfgs = validate_input(df_wo_E)
    ncfg = len(cfgs)

    if cfgs != validate_input(df_w_E_insert):
        raise RuntimeError(
            "Number of configurations for computation before and after E insertion doesn't align."
        )

    array_LE_re = {}
    array_LE_im = {}
    array_L0_re = {}
    array_L0_im = {}

    for T in EXPECTED_T:
        for R in EXPECTED_R:
            group_w_E_insertion = (
                df_w_E_insert[(df_w_E_insert["T"] == T) & (df_w_E_insert["R"] == R)]
                .sort_values("cfg")
            )
            group_wo_E = (
                df_wo_E[(df_wo_E["T"] == T) & (df_wo_E["R"] == R)]
                .sort_values("cfg")
            )

            if group_w_E_insertion["cfg"].tolist() != cfgs or group_wo_E["cfg"].tolist() != cfgs:
                raise RuntimeError(f"Configuration mismatch at T={T}, R={R}")

            array_LE_re[(T, R)] = group_w_E_insertion["Re"].to_numpy(dtype=float)
            array_LE_im[(T, R)] = group_w_E_insertion["Im"].to_numpy(dtype=float)
            array_L0_re[(T, R)] = group_wo_E["Re"].to_numpy(dtype=float)
            array_L0_im[(T, R)] = group_wo_E["Im"].to_numpy(dtype=float)

    rows_LE = []
    rows_L0 = []

    for T in EXPECTED_T:
        for R in EXPECTED_R:
            LE_re_values = array_LE_re[(T, R)]
            LE_im_values = array_LE_im[(T, R)]
            L0_re_values = array_L0_re[(T, R)]
            L0_im_values = array_L0_im[(T, R)]

            sum_LE_re = LE_re_values.sum()
            sum_LE_im = LE_im_values.sum()
            sum_L0_re = L0_re_values.sum()
            sum_L0_im = L0_im_values.sum()

            jk_LE_re = (sum_LE_re - LE_re_values) / (ncfg - 1)
            jk_LE_im = (sum_LE_im - LE_im_values) / (ncfg - 1)
            jk_L0_re = (sum_L0_re - L0_re_values) / (ncfg - 1)
            jk_L0_im = (sum_L0_im - L0_im_values) / (ncfg - 1)

            err_LE_re = jackknife_error(jk_LE_re)
            err_LE_im = jackknife_error(jk_LE_im)
            err_L0_re = jackknife_error(jk_L0_re)
            err_L0_im = jackknife_error(jk_L0_im)

            mean_LE_re = LE_re_values.mean()
            mean_LE_im = LE_im_values.mean()
            mean_L0_re = L0_re_values.mean()
            mean_L0_im = L0_im_values.mean()

            relative_LE_error = (
                100.0 * err_LE_re / abs(mean_LE_re) if mean_LE_re != 0.0 else np.nan
            )
            relative_L0_error = (
                100.0 * err_L0_re / abs(mean_L0_re) if mean_L0_re != 0.0 else np.nan
            )

            snr_LE = abs(mean_LE_re) / err_LE_re if err_LE_re > 0 else np.inf
            snr_L0 = abs(mean_L0_re) / err_L0_re if err_L0_re > 0 else np.inf

            rows_LE.append({
                "T": T,
                "R": R,
                "Ncfg": ncfg,
                "mean_LE_Re": mean_LE_re,
                "err_LE_Re_jackknife": err_LE_re,
                "relative_LE_err_Re_percent": relative_LE_error,
                "snr_LE_Re": snr_LE,
                "n_nonpositive_Re": int(np.count_nonzero(LE_re_values <= 0.0)),
                "mean_LE_Im": mean_LE_im,
                "err_LE_Im_jackknife": err_LE_im,
            })

            rows_L0.append({
                "T": T,
                "R": R,
                "Ncfg": ncfg,
                "mean_L0_Re": mean_L0_re,
                "err_L0_Re_jackknife": err_L0_re,
                "relative_L0_err_Re_percent": relative_L0_error,
                "snr_L0_Re": snr_L0,
                "n_nonpositive_Re": int(np.count_nonzero(L0_re_values <= 0.0)),
                "mean_L0_Im": mean_L0_im,
                "err_L0_Im_jackknife": err_L0_im,
            })

    # 1. Compute V0(R, T) = ln(L0(R, T) / L0(R, T+1)) (1-step finite difference, T = 1..7)
    rows_V0 = []
    jk_V0_dict = {}

    for T in EXPECTED_T[:-1]:
        for R in EXPECTED_R:
            values_L0_T = array_L0_re[(T, R)]
            values_L0_Tp1 = array_L0_re[(T + 1, R)]

            mean_T = values_L0_T.mean()
            mean_Tp1 = values_L0_Tp1.mean()

            jk_L0_mean_T = (values_L0_T.sum() - values_L0_T) / (ncfg - 1)
            jk_L0_mean_Tp1 = (values_L0_Tp1.sum() - values_L0_Tp1) / (ncfg - 1)

            valid_L0_jk = (jk_L0_mean_T > 0.0) & (jk_L0_mean_Tp1 > 0.0)
            n_valid = int(valid_L0_jk.sum())

            if mean_T <= 0.0 or mean_Tp1 <= 0.0:
                v0_eff = np.nan
                err_v0_eff = np.nan
                relative_error = np.nan
                jk_v0_eff = np.full(ncfg, np.nan)
                status = "nonpositive_central_mean"
            elif n_valid != ncfg:
                v0_eff = np.log(mean_T / mean_Tp1)
                err_v0_eff = np.nan
                relative_error = np.nan
                jk_v0_eff = np.full(ncfg, np.nan)
                status = "nonpositive_leave_one_out_mean"
            else:
                v0_eff = np.log(mean_T / mean_Tp1)
                jk_v0_eff = np.log(jk_L0_mean_T / jk_L0_mean_Tp1)
                err_v0_eff = jackknife_error(jk_v0_eff)
                relative_error = (
                    100.0 * err_v0_eff / abs(v0_eff) if v0_eff != 0.0 else np.nan
                )
                status = "ok"

            jk_V0_dict[(T, R)] = (v0_eff, jk_v0_eff, status)

            rows_V0.append({
                "T": T,
                "R": R,
                "Ncfg": ncfg,
                "mean_Re_T": mean_T,
                "mean_Re_Tp1": mean_Tp1,
                "V0_eff_log_ratio_of_means": v0_eff,
                "err_V0_eff_jackknife": err_v0_eff,
                "relative_err_V0_eff_percent": relative_error,
                "n_valid_jackknife": n_valid,
                "status": status,
            })

    # 2. Compute F0(R, T) = V0(R, T) - V0(R - 1, T) (for R >= 2, T = 1..7)
    rows_F0 = []

    for T in EXPECTED_T[:-1]:
        for R in EXPECTED_R[1:]:
            v0_R, jk_v0_R, status_R = jk_V0_dict[(T, R)]
            v0_Rm1, jk_v0_Rm1, status_Rm1 = jk_V0_dict[(T, R - 1)]

            if status_R != "ok" or status_Rm1 != "ok":
                f0 = v0_R - v0_Rm1 if (np.isfinite(v0_R) and np.isfinite(v0_Rm1)) else np.nan
                err_f0 = np.nan
                rel_err_f0 = np.nan
                status_f0 = f"{status_R}|{status_Rm1}"
            else:
                f0 = v0_R - v0_Rm1
                jk_f0 = jk_v0_R - jk_v0_Rm1
                err_f0 = jackknife_error(jk_f0)
                rel_err_f0 = 100.0 * err_f0 / abs(f0) if f0 != 0.0 else np.nan
                status_f0 = "ok"

            rows_F0.append({
                "T": T,
                "R": R,
                "R_mid": R - 0.5,
                "Ncfg": ncfg,
                "V0_R": v0_R,
                "V0_Rm1": v0_Rm1,
                "F0_diff": f0,
                "err_F0_jackknife": err_f0,
                "relative_err_F0_percent": rel_err_f0,
                "status": status_f0,
            })

    # 3. Compute FE(R, T) = Re(-i * (LE_avr / L0_avr))
    # E_proj already includes the -i factor (Hermitian E field), so physical bare force FE(R, T) = Re(LE_avr) / Re(L0_avr)
    rows_FE = []

    for T in EXPECTED_T:
        for R in EXPECTED_R:
            values_LE_re = array_LE_re[(T, R)]
            values_LE_im = array_LE_im[(T, R)]
            values_L0_re = array_L0_re[(T, R)]

            mean_LE_re = values_LE_re.mean()
            mean_LE_im = values_LE_im.mean()
            mean_L0_re = values_L0_re.mean()

            jk_LE_re = (values_LE_re.sum() - values_LE_re) / (ncfg - 1)
            jk_LE_im = (values_LE_im.sum() - values_LE_im) / (ncfg - 1)
            jk_L0_re = (values_L0_re.sum() - values_L0_re) / (ncfg - 1)

            valid_L0_jk = jk_L0_re > 0.0
            n_valid_fe = int(valid_L0_jk.sum())

            if mean_L0_re <= 0.0:
                fe_re = np.nan
                fe_im = np.nan
                err_fe = np.nan
                rel_err_fe = np.nan
                status_fe = "nonpositive_L0_central_mean"
            elif n_valid_fe != ncfg:
                fe_re = mean_LE_re / mean_L0_re
                fe_im = mean_LE_im / mean_L0_re
                err_fe = np.nan
                rel_err_fe = np.nan
                status_fe = "nonpositive_L0_leave_one_out_mean"
            else:
                fe_re = mean_LE_re / mean_L0_re
                fe_im = mean_LE_im / mean_L0_re
                jk_fe_re = jk_LE_re / jk_L0_re
                err_fe = jackknife_error(jk_fe_re)
                rel_err_fe = 100.0 * err_fe / abs(fe_re) if fe_re != 0.0 else np.nan
                status_fe = "ok"

            rows_FE.append({
                "T": T,
                "R": R,
                "Ncfg": ncfg,
                "mean_LE_Im": mean_LE_im,
                "mean_L0_Re": mean_L0_re,
                "FE_Re_ratio": fe_re,
                "FE_Im_ratio": fe_im,
                "err_FE_jackknife": err_fe,
                "relative_err_FE_percent": rel_err_fe,
                "n_valid_jackknife": n_valid_fe,
                "status": status_fe,
            })

    out_LE = pd.DataFrame(rows_LE)
    out_L0 = pd.DataFrame(rows_L0)
    out_V0 = pd.DataFrame(rows_V0)
    out_F0 = pd.DataFrame(rows_F0)
    out_FE = pd.DataFrame(rows_FE)

    out_L0.to_csv(OUT_L_WO_E, index=False)
    out_LE.to_csv(OUT_L_W_E_INSERT, index=False)
    out_V0.to_csv(OUT_V0, index=False)
    out_F0.to_csv(OUT_F0, index=False)
    out_FE.to_csv(OUT_FE, index=False)

    print(f"Configurations: {ncfg}")
    print(f"L0(R,T) rows: {len(out_L0)}")
    print(f"LE(R,T) rows: {len(out_LE)}")
    print(f"V0_eff rows:  {len(out_V0)}")
    print(f"F0_diff rows: {len(out_F0)}")
    print(f"FE rows:      {len(out_FE)}")

    print("\nV0_eff status counts:")
    print(out_V0["status"].value_counts(dropna=False).to_string())

    print("\nFE status counts:")
    print(out_FE["status"].value_counts(dropna=False).to_string())

    invalid_v0 = out_V0[out_V0["status"] != "ok"]
    if not invalid_v0.empty:
        print("\nNon-standard V0_eff rows:")
        print(
            invalid_v0[[
                "T",
                "R",
                "mean_Re_T",
                "mean_Re_Tp1",
                "n_valid_jackknife",
                "status",
            ]].to_string(index=False)
        )

    print()
    # Merge on shared (T, R) points: T = 1..7, R = 2..4 (21 rows)
    out_compare = pd.merge(
        # Fdiff = V0(T,R) - V0(T,R-1)
        out_F0[["T", "R", "F0_diff", "err_F0_jackknife"]],
        out_FE[["T", "R", "FE_Re_ratio", "err_FE_jackknife"]],
        on=["T", "R"],
        how="inner",
    )

    out_compare["ZE_ratio"] = out_compare["F0_diff"] / out_compare["FE_Re_ratio"]
    out_compare["diff_F0_minus_FE"] = out_compare["F0_diff"] - out_compare["FE_Re_ratio"]

    out_compare.to_csv(OUT_COMPARE, index=False)

    print("Comparison at shared (T, R):")
    print(out_compare.to_string(index=False))

    print("\nWrote:")
    print(OUT_L_WO_E)
    print(OUT_L_W_E_INSERT)
    print(OUT_V0)
    print(OUT_F0)
    print(OUT_FE)
    print(OUT_COMPARE)


if __name__ == "__main__":
    main()