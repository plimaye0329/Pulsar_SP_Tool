import os
from scipy.ndimage import gaussian_filter1d
import sys
from scipy.interpolate import interp1d
import psrchive
import numpy as np
from scipy.stats import kurtosis
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from skimage.measure import block_reduce
import argparse
import subprocess
from matplotlib.backends.backend_pdf import PdfPages


def gaussian(x, amp, mean, stddev):
    return amp * np.exp(-((x - mean) ** 2) / (2 * stddev ** 2))


def multi_gaussian(x, *params):
    n = len(params) // 3
    result = np.zeros_like(x, dtype=np.float64)
    for i in range(n):
        amp    = params[i * 3]
        mean   = params[i * 3 + 1]
        stddev = params[i * 3 + 2]
        result += gaussian(x, amp, mean, stddev)
    return result


def calculate_fwhm(amp, mean, stddev):
    stddev = abs(stddev)
    left_intercept  = mean - stddev * np.sqrt(2 * np.log(2))
    right_intercept = mean + stddev * np.sqrt(2 * np.log(2))
    fwhm = right_intercept - left_intercept
    return fwhm, left_intercept, right_intercept


def iterative_gaussian_fitting(time_series, x, phase_range_bins,
                                chi_square_threshold=0.01,
                                min_stddev=0.5, sn_threshold=7):
    fitted_params = []
    start_bin, end_bin = phase_range_bins
    roi_time_series = time_series[start_bin:end_bin]
    roi_x           = x[start_bin:end_bin]

    if len(roi_time_series) == 0:
        return {"fitted_params": [], "fwhm_values": [], "overall_width": None,
                "leftmost_intercept": None, "rightmost_intercept": None,
                "uncertainties": None, "gaussian_phases": []}

    current_residual = roi_time_series
    chi_square       = float('inf')

    noise_region = time_series[0:100]
    if len(noise_region) < 50:
        noise_region = time_series[:len(time_series) // 10]

    while chi_square > chi_square_threshold:
        smoothed_residual = gaussian_filter1d(current_residual, sigma=1)
        peaks, _          = find_peaks(smoothed_residual, height=sn_threshold)
        if len(peaks) == 0:
            break

        peak_idx        = peaks[np.argmax(smoothed_residual[peaks])]
        guess_amplitude = smoothed_residual[peak_idx]
        guess_mean      = roi_x[peak_idx]
        guess_stddev    = 1.0

        initial_guess = fitted_params + [guess_amplitude, guess_mean,
                                         max(guess_stddev, min_stddev)]
        try:
            popt, pcov = curve_fit(multi_gaussian, roi_x, roi_time_series,
                                   p0=initial_guess)
        except RuntimeError:
            break

        fitted_signal    = multi_gaussian(roi_x, *popt)
        residual         = roi_time_series - fitted_signal
        chi_square       = np.sum((residual / roi_time_series) ** 2)
        fitted_params    = popt.tolist()
        fitted_cov       = pcov
        current_residual = residual

    fwhm_values = []
    intercepts  = []
    if fitted_params and len(fitted_params) % 3 == 0:
        for i in range(len(fitted_params) // 3):
            amp    = fitted_params[i * 3]
            mean   = fitted_params[i * 3 + 1]
            stddev = fitted_params[i * 3 + 2]
            fwhm, left, right = calculate_fwhm(amp, mean, stddev)
            fwhm_values.append((fwhm, left, right))
            intercepts.append((left, right))

    leftmost_intercept  = min([ic[0] for ic in intercepts], default=None)
    rightmost_intercept = max([ic[1] for ic in intercepts], default=None)
    overall_width = (rightmost_intercept - leftmost_intercept
                     if leftmost_intercept is not None and rightmost_intercept is not None
                     else None)

    uncertainties = None
    if 'fitted_cov' in locals() and fitted_cov is not None:
        uncertainties = np.sqrt(np.diag(fitted_cov))

    gaussian_phases = [fitted_params[i * 3 + 1]
                       for i in range(len(fitted_params) // 3)]

    return {"fitted_params": fitted_params, "fwhm_values": fwhm_values,
            "overall_width": overall_width, "leftmost_intercept": leftmost_intercept,
            "rightmost_intercept": rightmost_intercept, "uncertainties": uncertainties,
            "gaussian_phases": gaussian_phases}


def extract_mjd_from_header(filename):
    cmd    = ["psredit", "-c", "ext:stt_imjd,ext:stt_smjd,ext:stt_offs", filename]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"psredit failed:\n{result.stderr}")

    stt_imjd = stt_smjd = stt_offs = None
    for tok in result.stdout.split():
        if "ext:stt_imjd=" in tok:
            stt_imjd = float(tok.split("=")[1])
        elif "ext:stt_smjd=" in tok:
            stt_smjd = float(tok.split("=")[1])
        elif "ext:stt_offs=" in tok:
            stt_offs = float(tok.split("=")[1])

    if None in (stt_imjd, stt_smjd, stt_offs):
        raise ValueError("Could not extract MJD components from psredit output")

    return stt_imjd + (stt_smjd + stt_offs) / 86400.0


def load_psrchive(fname, nchan, dm):
    archive = psrchive.Archive_load(fname)
    archive.fscrunch_to_nchan(nchan)
    archive.bscrunch_to_nbin(1024)
    archive.pscrunch()
    archive.remove_baseline()
    archive.set_dispersion_measure(dm)
    archive.dedisperse()
    weights = archive.get_weights().squeeze()

    waterfall = np.ma.masked_array(archive.get_data().squeeze())
    waterfall[weights == 0] = np.ma.masked

    f_channels = np.array([
        archive.get_first_Integration().get_centre_frequency(i)
        for i in range(archive.get_nchan())
    ])
    t_res = (archive.get_first_Integration().get_duration()
             / archive.get_nbin())

    if archive.get_bandwidth() < 0:
        waterfall  = np.flipud(waterfall)
        f_channels = f_channels[::-1]

    return waterfall, f_channels, t_res, weights


def group_non_overlapping_gaussians(params, threshold=57):
    if not params:
        return []

    groups        = []
    current_group = [0]
    prev_mu       = params[1]
    prev_sigma    = params[2]

    for i in range(3, len(params), 3):
        curr_mu    = params[i + 1]
        curr_sigma = params[i + 2]
        if abs(curr_mu - prev_mu) < threshold * (prev_sigma + curr_sigma) / 2:
            current_group.append(i)
        else:
            groups.append(current_group)
            current_group = [i]
        prev_mu    = curr_mu
        prev_sigma = curr_sigma

    groups.append(current_group)
    return groups


def partition_gaussians_by_component(fitted_params, component_ranges, nbins):
    from scipy.special import erf

    def gaussian_integral(amp, mu, sigma, a, b):
        if sigma <= 0:
            return 0.0
        c = sigma * np.sqrt(2)
        return amp * sigma * np.sqrt(np.pi / 2) * (erf((b - mu) / c) - erf((a - mu) / c))

    n_gaussians     = len(fitted_params) // 3
    comp_bin_ranges = [(ps * nbins, pe * nbins) for ps, pe in component_ranges]
    comp_params     = [[] for _ in range(3)]

    for i in range(n_gaussians):
        amp   = fitted_params[i * 3]
        mu    = fitted_params[i * 3 + 1]
        sigma = abs(fitted_params[i * 3 + 2])

        integrals = [gaussian_integral(abs(amp), mu, sigma, b_start, b_end)
                     for b_start, b_end in comp_bin_ranges]

        if max(integrals) > 0:
            assigned = int(np.argmax(integrals))
            method   = "integral"
        else:
            distances = []
            for b_start, b_end in comp_bin_ranges:
                if b_start <= mu <= b_end:
                    distances.append(0.0)
                else:
                    distances.append(min(abs(mu - b_start), abs(mu - b_end)))
            assigned = int(np.argmin(distances))
            method   = "nearest-window"

        comp_params[assigned].extend([amp, mu, sigma])
        print(f"  G{i}: mu={mu:.1f} (phase {mu/nbins:.4f})  sigma={sigma:.2f}  "
              f"integrals=[{', '.join(f'{v:.3f}' for v in integrals)}]  "
              f"-> C{assigned+1} ({method})")

    return comp_params


def compute_component_properties(comp_fitted_params, time_series,
                                  t_res_reduced, SEFD, DELV,
                                  comp_phase_range, nbins):
    dt = t_res_reduced

    if not comp_fitted_params:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    ph_start, ph_end = comp_phase_range
    window_left_bin  = int(ph_start * nbins)
    window_right_bin = int(ph_end   * nbins)

    intercepts = []
    for i in range(0, len(comp_fitted_params), 3):
        mu    = comp_fitted_params[i + 1]
        sigma = abs(comp_fitted_params[i + 2])
        fwhm  = 2.35482 * sigma
        intercepts.append((mu - fwhm / 2, mu + fwhm / 2))

    fwhm_left  = int(np.min([ic[0] for ic in intercepts]))
    fwhm_right = int(np.max([ic[1] for ic in intercepts]))

    left_bin  = max(window_left_bin,  fwhm_left)
    right_bin = min(window_right_bin, fwhm_right)
    left_bin  = max(0,                    left_bin)
    right_bin = min(len(time_series) - 1, right_bin)

    if left_bin >= right_bin:
        print(f"    Warning: FWHM [{fwhm_left},{fwhm_right}] does not overlap "
              f"window [{window_left_bin},{window_right_bin}] — "
              f"falling back to full window for integration.")
        left_bin  = window_left_bin
        right_bin = window_right_bin

    if left_bin >= right_bin:
        return np.nan, np.nan, np.nan, left_bin, right_bin

    burst_width   = (right_bin - left_bin) * t_res_reduced * 1e3
    width_seconds = burst_width / 1e3
    segment       = time_series[left_bin:right_bin]
    peak_sn       = np.max(segment)

    if width_seconds > 0 and not np.isnan(width_seconds) and not np.isnan(peak_sn):
        fluence   = (SEFD * np.sum(segment) * np.sqrt(width_seconds * 1e3)) / np.sqrt(2 * DELV)
        peak_flux = (SEFD * peak_sn) / np.sqrt(2 * DELV * dt)
    else:
        fluence   = np.nan
        peak_flux = np.nan

    return peak_flux, fluence, burst_width, left_bin, right_bin


def compute_envelope_properties(time_series, t_res_reduced, SEFD, DELV,
                                 env_results, envelope_range, nbins):
    """
    Compute peak flux and fluence over the full pulse envelope.

    Integration window = intersection of the user-specified envelope phase
    range and the combined FWHM span of all fitted Gaussians.
    Falls back to the full envelope phase range if the window is degenerate.

    Returns
    -------
    env_peak_flux (Jy), env_fluence (Jy·ms)
    """
    dt = t_res_reduced

    env_start_ph, env_end_ph = envelope_range
    env_left_bin  = int(env_start_ph * nbins)
    env_right_bin = int(env_end_ph   * nbins)

    fitted_params = env_results.get("fitted_params", [])

    if fitted_params and len(fitted_params) >= 3:
        intercepts = []
        for i in range(0, len(fitted_params), 3):
            mu    = fitted_params[i + 1]
            sigma = abs(fitted_params[i + 2])
            fwhm  = 2.35482 * sigma
            intercepts.append((mu - fwhm / 2, mu + fwhm / 2))
        fwhm_left  = int(np.min([ic[0] for ic in intercepts]))
        fwhm_right = int(np.max([ic[1] for ic in intercepts]))

        left_bin  = max(env_left_bin,  fwhm_left)
        right_bin = min(env_right_bin, fwhm_right)
    else:
        left_bin  = env_left_bin
        right_bin = env_right_bin

    left_bin  = max(0,                    left_bin)
    right_bin = min(len(time_series) - 1, right_bin)

    if left_bin >= right_bin:
        print("    Warning: Envelope FWHM window invalid — "
              "falling back to full envelope phase range.")
        left_bin  = max(0,                    env_left_bin)
        right_bin = min(len(time_series) - 1, env_right_bin)

    if left_bin >= right_bin:
        return np.nan, np.nan

    burst_width   = (right_bin - left_bin) * dt * 1e3
    width_seconds = burst_width / 1e3
    segment       = time_series[left_bin:right_bin]
    peak_sn       = np.max(segment)

    if width_seconds > 0 and not np.isnan(width_seconds) and not np.isnan(peak_sn):
        env_fluence   = (SEFD * np.sum(segment) * np.sqrt(width_seconds * 1e3)) / np.sqrt(2 * DELV)
        env_peak_flux = (SEFD * peak_sn) / np.sqrt(2 * DELV * dt)
    else:
        env_fluence   = np.nan
        env_peak_flux = np.nan

    return env_peak_flux, env_fluence


def process_files(files, nchan, dm, output_prefix,
                  component_ranges,
                  envelope_range=(0.1, 0.3),
                  envelope_only=False):          # ← new flag
    assert len(component_ranges) == 3, "Exactly three component phase ranges required."

    results_summary     = []
    gaussian_mjd_list   = []
    gaussian_width_list = []

    SEFD = 15.0
    DELV = 250e6

    pdf_pages = PdfPages(f"{output_prefix}_plots.pdf")
    error_log = open(f"{output_prefix}_error.log", "w")

    for filename in files:
        burst_code        = filename.split('_')[-1].split('.')[0]
        processing_failed = False
        failure_reason    = ""

        # ── MJD ──────────────────────────────────────────────────────────────
        try:
            mjd_value = extract_mjd_from_header(filename)
        except Exception as e:
            print(f"MJD extraction failed for {filename}: {e}")
            error_log.write(f"{filename}: MJD extraction failed - {e}\n")
            mjd_value         = np.nan
            processing_failed = True
            failure_reason    = "MJD extraction failed"

        # ── Load data ─────────────────────────────────────────────────────────
        if not processing_failed:
            try:
                waterfall, f_channels, t_res, weights = load_psrchive(filename, nchan, dm)
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                error_log.write(f"{filename}: Data loading failed - {e}\n")
                processing_failed = True
                failure_reason    = "Data loading failed"

        # ── Reduce and normalise ──────────────────────────────────────────────
        if not processing_failed:
            try:
                block_size         = (1, 1)
                waterfall_reduced  = block_reduce(waterfall, block_size=block_size, func=np.mean)
                t_res_reduced      = t_res * block_size[1]
                f_channels_reduced = f_channels[::block_size[0]]

                time_series_raw = np.average(
                    waterfall_reduced[~np.isnan(waterfall_reduced[:, 0])], axis=0)

                baseline_mean = np.mean(time_series_raw[0:50])
                baseline_std  = np.std(time_series_raw[0:50])
                time_series   = (time_series_raw - baseline_mean) / baseline_std

                nbins = len(time_series)
                time  = np.arange(nbins)

                sn_thresh = np.std(time_series[0:100]) * 5

                peak_bin   = int(np.argmax(time_series))
                peak_phase = peak_bin / nbins
                print(f"  [{burst_code}]  nbins={nbins}  "
                      f"peak at bin {peak_bin} = phase {peak_phase:.4f}  "
                      f"t_res={t_res_reduced*1e3:.4f} ms/bin  "
                      f"time[-1]*t_res={time[-1]*t_res_reduced:.4f} s")

            except Exception as e:
                print(f"Error processing {filename}: {e}")
                error_log.write(f"{filename}: Data processing failed - {e}\n")
                processing_failed = True
                failure_reason    = "Data processing failed"

        # ── Handle complete failure ───────────────────────────────────────────
        if processing_failed:
            if envelope_only:
                # envelope_width + envelope_peak_flux + envelope_fluence
                nan_cols = [np.nan] * 3
            else:
                # 9 component cols + envelope_width + envelope_peak_flux + envelope_fluence
                nan_cols = [np.nan] * 12

            results_summary.append(
                [mjd_value if not np.isnan(mjd_value) else np.nan]
                + nan_cols
                + [f"{burst_code}_failed"]
            )
            gaussian_mjd_list.append([np.nan])
            gaussian_width_list.append([np.nan])
            continue

        # ── Gaussian fit over the full envelope ───────────────────────────────
        env_start, env_end = envelope_range
        env_start_bin      = int(env_start * nbins)
        env_end_bin        = int(env_end   * nbins)

        try:
            env_results = iterative_gaussian_fitting(
                time_series, time,
                phase_range_bins=(env_start_bin, env_end_bin),
                sn_threshold=sn_thresh
            )
        except Exception as e:
            print(f"Envelope fitting failed for {filename}: {e}")
            error_log.write(f"{filename}: Envelope fitting failed - {e}\n")
            nan_cols = [np.nan] * (3 if envelope_only else 12)
            results_summary.append([mjd_value] + nan_cols + [f"{burst_code}_failed"])
            gaussian_mjd_list.append([np.nan])
            gaussian_width_list.append([np.nan])
            continue

        if not env_results["fitted_params"]:
            print(f"No Gaussians found in envelope for {filename}")
            error_log.write(f"{filename}: No Gaussians fitted in envelope\n")
            nan_cols = [np.nan] * (3 if envelope_only else 12)
            results_summary.append([mjd_value] + nan_cols + [f"{burst_code}_failed"])
            gaussian_mjd_list.append([np.nan])
            gaussian_width_list.append([np.nan])
            continue

        # ── Diagnostics ───────────────────────────────────────────────────────
        n_g = len(env_results["fitted_params"]) // 3
        all_mu_phases = []
        for gi in range(n_g):
            mu       = env_results["fitted_params"][gi * 3 + 1]
            mu_phase = mu / nbins
            all_mu_phases.append(mu_phase)
            in_window = "OUTSIDE ALL WINDOWS"
            for ci, (ps, pe) in enumerate(component_ranges):
                if ps <= mu_phase <= pe:
                    in_window = f"inside C{ci+1}"
                    break

        comp_all_phases        = [p for r in component_ranges for p in r]
        comp_min, comp_max     = min(comp_all_phases), max(comp_all_phases)
        signal_min, signal_max = min(all_mu_phases),   max(all_mu_phases)

        # Only warn about component windows when not in envelope_only mode
        if not envelope_only:
            if signal_min > comp_max or signal_max < comp_min:
                print(f"\n  *** WARNING: Signal (phase {signal_min:.4f}-{signal_max:.4f}) is "
                      f"ENTIRELY OUTSIDE component windows "
                      f"(phase {comp_min:.4f}-{comp_max:.4f}). ***")
                print(f"  *** All components will be NaN. "
                      f"Update --comp1/2/3 to cover phase {signal_min:.4f}-{signal_max:.4f} ***\n")
            elif signal_min < comp_min or signal_max > comp_max:
                print(f"\n  *** WARNING: Some Gaussians (phase {signal_min:.4f}-{signal_max:.4f}) "
                      f"fall outside component windows. Check your ranges. ***\n")
        print(f"{'─'*60}")

        # ── Overall envelope width ────────────────────────────────────────────
        if env_results["overall_width"] is not None:
            envelope_width_ms = env_results["overall_width"] * t_res_reduced * 1e3
        else:
            envelope_width_ms = np.nan

        # ── Full-envelope peak flux and fluence ───────────────────────────────
        env_peak_flux, env_fluence = compute_envelope_properties(
            time_series, t_res_reduced, SEFD, DELV,
            env_results, envelope_range, nbins
        )
        print(f"  Envelope: peak_flux={env_peak_flux:.4f} Jy  "
              f"fluence={env_fluence:.4f} Jy*ms")

        # ── Partition Gaussians into component windows ────────────────────────
        all_fitted_params = env_results["fitted_params"]

        if not envelope_only:
            comp_params_list = partition_gaussians_by_component(
                all_fitted_params, component_ranges, nbins)

            comp_props = []
            comp_lb    = []
            comp_rb    = []

            for c_idx, cp in enumerate(comp_params_list):
                pf, fl, bw, lb, rb = compute_component_properties(
                    cp, time_series, t_res_reduced, SEFD, DELV,
                    comp_phase_range=component_ranges[c_idx],
                    nbins=nbins)
                comp_props.append((pf, fl, bw))
                comp_lb.append(lb)
                comp_rb.append(rb)
        else:
            # Skip component fitting entirely
            comp_params_list = [[], [], []]
            comp_props       = [(np.nan, np.nan, np.nan)] * 3
            comp_lb          = [np.nan] * 3
            comp_rb          = [np.nan] * 3

        # ── Gaussian MJDs and widths ──────────────────────────────────────────
        gaussian_mjds_for_burst   = []
        gaussian_widths_for_burst = []
        for i in range(0, len(all_fitted_params), 3):
            mean_bin  = all_fitted_params[i + 1]
            sigma_bin = abs(all_fitted_params[i + 2])
            gaussian_mjds_for_burst.append(
                (mean_bin * t_res_reduced / 86400.0) + mjd_value)
            gaussian_widths_for_burst.append(
                2.35482 * sigma_bin * t_res_reduced * 1e3)

        gaussian_mjd_list.append(
            gaussian_mjds_for_burst if gaussian_mjds_for_burst else [np.nan])
        gaussian_width_list.append(
            gaussian_widths_for_burst if gaussian_widths_for_burst else [np.nan])

        # ── Build summary row ─────────────────────────────────────────────────
        burst_mjd_val = mjd_value + (0.5 / 86400)
        row = [burst_mjd_val]

        if not envelope_only:
            for pf, fl, bw in comp_props:
                row.extend([pf, fl, bw])

        row.extend([envelope_width_ms, env_peak_flux, env_fluence, f"{burst_code}"])
        results_summary.append(row)

        # ── Plot ──────────────────────────────────────────────────────────────
        try:
            num_ticks   = 3
            yticks      = np.linspace(f_channels_reduced.min(),
                                      f_channels_reduced.max(), num=num_ticks)
            comp_colors = ['red', 'darkorange', 'magenta']

            fig, (ax1, ax2) = plt.subplots(
                2, 1, sharex=True, figsize=(17, 20),
                gridspec_kw={'height_ratios': [1, 3]})

            phase_axis = time / nbins

            ax1.plot(phase_axis, time_series, color='black', label='Time Series')

            if all_fitted_params:
                ax1.plot(phase_axis,
                         multi_gaussian(time, *all_fitted_params),
                         color='blue', lw=1.8, ls='-',
                         label='Envelope fit (all Gaussians)')

            if not envelope_only:
                for c_idx, cp in enumerate(comp_params_list):
                    if cp:
                        ax1.plot(phase_axis,
                                 multi_gaussian(time, *cp),
                                 color=comp_colors[c_idx], lw=1.4, ls='--',
                                 label=f'Comp {c_idx+1} Gaussians')

                for c_idx, (ph_start, ph_end) in enumerate(component_ranges):
                    ax1.axvspan(ph_start, ph_end, alpha=0.10, color=comp_colors[c_idx])
                    ax1.axvline(ph_start, color=comp_colors[c_idx],
                                linestyle='--', linewidth=1.2)
                    ax1.axvline(ph_end,   color=comp_colors[c_idx],
                                linestyle='--', linewidth=1.2)

                for c_idx, (lb, rb) in enumerate(zip(comp_lb, comp_rb)):
                    if lb is not np.nan and rb is not np.nan:
                        for edge_bin in (lb, rb):
                            ax1.axvline(edge_bin / nbins,
                                        color=comp_colors[c_idx],
                                        linestyle='-', linewidth=0.8, alpha=0.5)

            ax1.axvline(env_start, color='green', linestyle=':', linewidth=2,
                        alpha=0.7, label='Envelope range')
            ax1.axvline(env_end,   color='green', linestyle=':', linewidth=2,
                        alpha=0.7)

            ax1.legend(loc='upper left', fontsize=22)
            ax1.tick_params(axis='both', which='major', labelsize=32)

            ax2.imshow(
                waterfall_reduced, aspect='auto', cmap='plasma',
                origin='lower',
                extent=[time[0]  / nbins, time[-1] / nbins,
                        f_channels_reduced.min(), f_channels_reduced.max()],
                vmin=np.nanpercentile(waterfall_reduced, 5),
                vmax=np.nanpercentile(waterfall_reduced, 95))

            if not envelope_only:
                for ph_start, ph_end in component_ranges:
                    ax2.axvline(ph_start, color='white', linestyle='--',
                                linewidth=1.2, alpha=0.7)
                    ax2.axvline(ph_end,   color='white', linestyle='--',
                                linewidth=1.2, alpha=0.7)

            ax2.axvline(env_start, color='lime', linestyle=':', linewidth=2, alpha=0.7)
            ax2.axvline(env_end,   color='lime', linestyle=':', linewidth=2, alpha=0.7)

            ax2.set_xlabel('Pulse Phase (0-1)', fontsize=45)
            ax2.set_yticks(yticks)
            ax2.tick_params(axis='both', which='major', labelsize=32)
            ax1.set_xlim(env_start, env_end)
            ax2.set_xlim(env_start, env_end)

            fig.suptitle(f"{burst_code}", fontsize=22)
            plt.tight_layout()
            pdf_pages.savefig(fig)
            plt.close(fig)

        except Exception as e:
            print(f"  Plot error for {filename}: {e}")
            error_log.write(f"{filename}: Plot failed - {e}\n")

    pdf_pages.close()
    error_log.close()

    # ── Save Gaussian MJDs and widths ─────────────────────────────────────────
    if gaussian_mjd_list:
        max_g        = max(len(m) for m in gaussian_mjd_list)
        padded_mjds  = [m + [np.nan] * (max_g - len(m)) for m in gaussian_mjd_list]
        np.savetxt(f"{output_prefix}_gaussian_mjds.txt",
                   np.array(padded_mjds, dtype=float),
                   fmt='%.8f', delimiter='\t')

        max_w          = max(len(w) for w in gaussian_width_list)
        padded_widths  = [w + [np.nan] * (max_w - len(w)) for w in gaussian_width_list]
        np.savetxt(f"{output_prefix}_gaussian_widths.txt",
                   np.array(padded_widths, dtype=float),
                   fmt='%.4f', delimiter='\t')

    # ── Save burst properties ─────────────────────────────────────────────────
    if results_summary:
        if envelope_only:
            header = (
                '# Burst_MJD\t'
                'Envelope_Width(ms)\t'
                'Envelope_PeakFlux(Jy)\tEnvelope_Fluence(Jy-ms)\t'
                'Burst_Code'
            )
            col_fmt = ['%.8f',
                       '%.4f',
                       '%.6f', '%.6f',
                       '%s']
        else:
            header = (
                '# Burst_MJD\t'
                'C1_PeakFlux(Jy)\tC1_Fluence(Jy-ms)\tC1_Width(ms)\t'
                'C2_PeakFlux(Jy)\tC2_Fluence(Jy-ms)\tC2_Width(ms)\t'
                'C3_PeakFlux(Jy)\tC3_Fluence(Jy-ms)\tC3_Width(ms)\t'
                'Envelope_Width(ms)\t'
                'Envelope_PeakFlux(Jy)\tEnvelope_Fluence(Jy-ms)\t'
                'Burst_Code'
            )
            col_fmt = ['%.8f',
                       '%.6f', '%.6f', '%.4f',
                       '%.6f', '%.6f', '%.4f',
                       '%.6f', '%.6f', '%.4f',
                       '%.4f',
                       '%.6f', '%.6f',
                       '%s']

        with open(f"{output_prefix}_burst_properties.txt", 'w') as fout:
            fout.write(header + '\n')
            for row in results_summary:
                formatted = []
                for val, fmt_str in zip(row, col_fmt):
                    try:
                        formatted.append(fmt_str % val)
                    except (TypeError, ValueError):
                        formatted.append(str(val))
                fout.write('\t'.join(formatted) + '\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Pulsar burst analysis: single envelope fit, per-component properties.')

    parser.add_argument('-f', '--files', type=str, nargs='+', required=True,
                        help='List of PSRCHIVE files')
    parser.add_argument('-n', '--nchan', type=int, required=True,
                        help='Number of frequency channels to scrunch to')
    parser.add_argument('-d', '--dm', type=float, required=True,
                        help='Dispersion measure to set')
    parser.add_argument('-o', '--output_prefix', type=str, required=True,
                        help='Output prefix for results')
    parser.add_argument('--comp1', type=float, nargs=2, required=True,
                        metavar=('START', 'END'),
                        help='Phase range for component 1, e.g. --comp1 0.10 0.18')
    parser.add_argument('--comp2', type=float, nargs=2, required=True,
                        metavar=('START', 'END'),
                        help='Phase range for component 2, e.g. --comp2 0.19 0.26')
    parser.add_argument('--comp3', type=float, nargs=2, required=True,
                        metavar=('START', 'END'),
                        help='Phase range for component 3, e.g. --comp3 0.27 0.35')
    parser.add_argument('--envelope_start', type=float, default=None,
                        help='Start phase of fitting envelope (default: min of comp starts)')
    parser.add_argument('--envelope_end', type=float, default=None,
                        help='End phase of fitting envelope (default: max of comp ends)')
    parser.add_argument('--envelope_only', action='store_true', default=False,
                        help='Only compute envelope flux/fluence; skip per-component fitting '
                             'and omit component columns from output file')

    args = parser.parse_args()

    component_ranges = [
        tuple(args.comp1),
        tuple(args.comp2),
        tuple(args.comp3),
    ]

    env_start = args.envelope_start if args.envelope_start is not None \
        else min(r[0] for r in component_ranges)
    env_end   = args.envelope_end   if args.envelope_end   is not None \
        else max(r[1] for r in component_ranges)

    process_files(
        args.files,
        args.nchan,
        args.dm,
        args.output_prefix,
        component_ranges=component_ranges,
        envelope_range=(env_start, env_end),
        envelope_only=args.envelope_only,
    )
