import os
from scipy.ndimage import gaussian_filter1d
#from kneed import KneeLocator
import sys
from scipy.interpolate import interp1d
import psrchive
import numpy as np
from scipy.stats import kurtosis
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
from skimage.measure import block_reduce
import argparse
import subprocess
from matplotlib.backends.backend_pdf import PdfPages

# Define a Gaussian function
def gaussian(x, amp, mean, stddev):
    return amp * np.exp(-((x - mean) ** 2) / (2 * stddev ** 2))

# Define a function to fit multiple Gaussians
def multi_gaussian(x, *params):
    n = len(params) // 3
    result = np.zeros_like(x, dtype=np.float64)
    for i in range(n):
        amp = params[i * 3]
        mean = params[i * 3 + 1]
        stddev = params[i * 3 + 2]
        result += gaussian(x, amp, mean, stddev)
    return result

# Function to calculate FWHM (Full Width at Half Maximum) and intercepts
def calculate_fwhm(amp, mean, stddev):
    left_intercept = mean - stddev * np.sqrt(2 * np.log(2))
    right_intercept = mean + stddev * np.sqrt(2 * np.log(2))
    fwhm = right_intercept - left_intercept
    return fwhm, left_intercept, right_intercept

# Function to perform iterative Gaussian fitting ONLY in specified phase range
def iterative_gaussian_fitting(time_series, x, phase_range_bins, chi_square_threshold=0.01, min_stddev=0.5, sn_threshold=7):
    """
    Perform Gaussian fitting only within the specified phase range.
    
    Parameters:
    -----------
    time_series : array
        Full time series data (in S/N units)
    x : array
        Full phase axis (in bins)
    phase_range_bins : tuple
        (start_bin, end_bin) defining the region to fit
    """
    fitted_params = []
    
    # Extract only the region of interest for fitting
    start_bin, end_bin = phase_range_bins
    roi_time_series = time_series[start_bin:end_bin]
    roi_x = x[start_bin:end_bin]
    
    if len(roi_time_series) == 0:
        return {
            "fitted_params": [],
            "fwhm_values": [],
            "overall_width": None,
            "leftmost_intercept": None,
            "rightmost_intercept": None,
            "uncertainties": None,
            "gaussian_mjds": []
        }
    
    current_residual = roi_time_series
    num_gaussians = 0
    chi_square = float('inf')

    # Calculate noise from full time series (already in S/N units, so noise std ~ 1)
    noise_region = time_series[0:100]
    if len(noise_region) < 50:  # fallback if too small
        noise_region = time_series[:len(time_series)//10]
    noise_level = np.std(noise_region)

    while chi_square > chi_square_threshold:
        num_gaussians += 1

        smoothed_residual = gaussian_filter1d(current_residual, sigma=1)
        peaks, properties = find_peaks(smoothed_residual, height=sn_threshold)
        if len(peaks) == 0:
            break

        peak_idx = peaks[np.argmax(smoothed_residual[peaks])]
        guess_amplitude = smoothed_residual[peak_idx]
        guess_mean = roi_x[peak_idx]  # This is in the global coordinate system
        guess_stddev = 1.0

        initial_guess = fitted_params + [guess_amplitude, guess_mean, max(guess_stddev, min_stddev)]
        try:
            # Fit using ROI data only, but parameters are in global coordinates
            popt, pcov = curve_fit(multi_gaussian, roi_x, roi_time_series, p0=initial_guess)
        except RuntimeError:
            break

        fitted_signal = multi_gaussian(roi_x, *popt)
        residual = roi_time_series - fitted_signal
        chi_square = np.sum((residual / roi_time_series) ** 2)

        fitted_params = popt.tolist()
        fitted_cov = pcov
        current_residual = residual

    fwhm_values = []
    intercepts = []
    if len(fitted_params) % 3 == 0:
        for i in range(len(fitted_params) // 3):
            amp = fitted_params[i * 3]
            mean = fitted_params[i * 3 + 1]
            stddev = fitted_params[i * 3 + 2]
            fwhm, left, right = calculate_fwhm(amp, mean, stddev)
            fwhm_values.append((fwhm, left, right))
            intercepts.append((left, right))

    leftmost_intercept = min([intercept[0] for intercept in intercepts], default=None)
    rightmost_intercept = max([intercept[1] for intercept in intercepts], default=None)
    overall_width = rightmost_intercept - leftmost_intercept if leftmost_intercept and rightmost_intercept else None

    uncertainties = None
    if 'fitted_cov' in locals() and fitted_cov is not None:
        uncertainties = np.sqrt(np.diag(fitted_cov))

    # Extract the phase of each Gaussian component
    gaussian_phases = [fitted_params[i * 3 + 1] for i in range(len(fitted_params) // 3)]

    return {
        "fitted_params": fitted_params,
        "fwhm_values": fwhm_values,
        "overall_width": overall_width,
        "leftmost_intercept": leftmost_intercept,
        "rightmost_intercept": rightmost_intercept,
        "uncertainties": uncertainties,
        "gaussian_mjds": gaussian_phases  # Actually phases in bins
    }

# Function to extract MJD value from header command output


def extract_mjd_from_header(filename):
    import subprocess

    cmd = ["psredit", "-c", "ext:stt_imjd,ext:stt_smjd,ext:stt_offs", filename]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"psredit failed:\n{result.stderr}")

    stt_imjd = stt_smjd = stt_offs = None

    # Split the line into tokens
    tokens = result.stdout.split()
    for tok in tokens:
        if "ext:stt_imjd=" in tok:
            stt_imjd = float(tok.split("=")[1])
        elif "ext:stt_smjd=" in tok:
            stt_smjd = float(tok.split("=")[1])
        elif "ext:stt_offs=" in tok:
            stt_offs = float(tok.split("=")[1])

    if None in (stt_imjd, stt_smjd, stt_offs):
        raise ValueError("Could not extract MJD components from psredit output")

    # Combine to full MJD
    mjd = stt_imjd + (stt_smjd + stt_offs) / 86400.0
    return mjd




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
        archive.get_first_Integration().get_centre_frequency(i) \
        for i in range(archive.get_nchan())])
    t_res = archive.get_first_Integration().get_duration() \
        / archive.get_nbin()

    if archive.get_bandwidth() < 0:
        waterfall = np.flipud(waterfall)
        f_channels = f_channels[::-1]

    return waterfall, f_channels, t_res, weights


def group_non_overlapping_gaussians(params, threshold=57):
    """
    Group Gaussian components into non-overlapping bursts based on their means and sigmas.
    :param params: Flattened list of Gaussian parameters [A1, mu1, sigma1, A2, mu2, sigma2, ...]
    :param threshold: Minimum separation in sigma units to consider components as non-overlapping
    :return: List of lists, where each inner list contains indices of one group
    """
    if not params:
        return []

    groups = []
    current_group = [0]
    prev_mu = params[1]
    prev_sigma = params[2]

    for i in range(3, len(params), 3):
        curr_mu = params[i + 1]
        curr_sigma = params[i + 2]

        # If current mean is within threshold * sigma of previous, consider it overlapping
        if abs(curr_mu - prev_mu) < threshold * (prev_sigma + curr_sigma) / 2:
            current_group.append(i)
        else:
            groups.append(current_group)
            current_group = [i]

        prev_mu = curr_mu
        prev_sigma = curr_sigma

    groups.append(current_group)
    return groups





def process_files(files, nchan, dm, output_prefix, phase_range=(0.1, 0.3)):
    results_summary = []
    gaussian_mjd_list = []
    gaussian_width_list = []  # New list to store widths of subcomponents

    # Constants for flux and fluence calculations
    SEFD = 15.0  # Jy
    DELV = 250e6  # Hz (bandwidth)

    pdf_pages = PdfPages(f"{output_prefix}_plots.pdf")
    error_log = open(f"{output_prefix}_error.log", "w")

    for filename in files:
        burst_code = filename.split('_')[-1].split('.')[0]
        
        # Initialize failure flag
        processing_failed = False
        failure_reason = ""
        
        try:
            mjd_value = extract_mjd_from_header(filename)
        except Exception as e:
            print(f"MJD value could not be extracted for {filename}: {e}")
            error_log.write(f"{filename}: MJD extraction failed - {e}\n")
            mjd_value = np.nan
            processing_failed = True
            failure_reason = "MJD extraction failed"

        if not processing_failed:
            try:
                waterfall, f_channels, t_res, weights = load_psrchive(filename, nchan, dm)
            except Exception as e:
                print(f"Error loading data for {filename}: {e}")
                error_log.write(f"{filename}: Data loading failed - {e}\n")
                processing_failed = True
                failure_reason = "Data loading failed"

        if not processing_failed:
            try:
                block_size = (1, 1)
                waterfall_reduced = block_reduce(waterfall, block_size=block_size, func=np.mean)
                t_res_reduced = t_res * block_size[1]
                f_channels_reduced = f_channels[::block_size[0]]

                time_series_raw = np.average(waterfall_reduced[~np.isnan(waterfall_reduced[:, 0])], axis=0)
                
                # Convert to S/N units
                baseline_mean = np.mean(time_series_raw[0:50])
                baseline_std = np.std(time_series_raw[0:50])
                time_series = (time_series_raw - baseline_mean) / baseline_std
                
                time = np.arange(waterfall_reduced.shape[1])
                
                # The data is already in phase - time array represents bins across one full rotation (0-1 phase)
                # Total number of bins
                nbins = len(time_series)
                
                # Define phase range for burst analysis
                phase_start, phase_end = phase_range
                
                # Find bin indices corresponding to the phase range for fitting
                fit_start_bin = int(phase_start * nbins)
                fit_end_bin = int(phase_end * nbins)
                
                if fit_start_bin >= fit_end_bin or fit_end_bin > nbins:
                    print(f"Invalid phase range {phase_range} for {filename}")
                    error_log.write(f"{filename}: Invalid phase range\n")
                    processing_failed = True
                    failure_reason = "Invalid phase range"
            except Exception as e:
                print(f"Error processing data for {filename}: {e}")
                error_log.write(f"{filename}: Data processing failed - {e}\n")
                processing_failed = True
                failure_reason = "Data processing failed"

        if not processing_failed:
            try:
                # Pass the phase range bins for restricted fitting
                results = iterative_gaussian_fitting(
                    time_series, 
                    time,  # Use bin indices as is
                    phase_range_bins=(fit_start_bin, fit_end_bin),
                    sn_threshold=np.std(time_series[0:100]) * 5
                )
            except Exception as e:
                print(f"Error fitting Gaussian model for {filename}: {e}")
                error_log.write(f"{filename}: Gaussian fitting failed - {e}\n")
                processing_failed = True
                failure_reason = "Gaussian fitting failed"

        if not processing_failed:
            # Skip if no Gaussians were fitted
            if not results["fitted_params"] or len(results["fitted_params"]) == 0:
                print(f"No Gaussians fitted in phase range for {filename}")
                error_log.write(f"{filename}: No Gaussians fitted in specified phase range\n")
                processing_failed = True
                failure_reason = "No Gaussians fitted"

        if not processing_failed:
            try:
                leftmost_intercept = int(results["leftmost_intercept"])
                rightmost_intercept = int(results["rightmost_intercept"])
            except (TypeError, ValueError) as e:
                print(f"Warning: Unable to extract valid intercepts for {filename}: {e}")
                error_log.write(f"{filename}: Intercept extraction failed - {e}\n")
                processing_failed = True
                failure_reason = "Intercept extraction failed"

        # If processing failed at any stage, record NaN values
        if processing_failed:
            results_summary.append([mjd_value if not np.isnan(mjd_value) else np.nan, 
                                   np.nan, np.nan, np.nan, f"{burst_code}_failed"])
            gaussian_mjd_list.append([np.nan])
            gaussian_width_list.append([np.nan])
            continue

        # If we get here, processing succeeded - extract parameters
        try:
            grouped_indices = group_non_overlapping_gaussians(results["fitted_params"])

            for group_id, indices in enumerate(grouped_indices):
                sub_params = []
                for idx in indices:
                    sub_params.extend(results["fitted_params"][idx:idx + 3])

                
                intercepts = []
                for i in range(0, len(sub_params), 3):
                    mu = sub_params[i + 1]
                    sigma = sub_params[i + 2]
                    fwhm=2.35482*sigma
                    left = mu - fwhm/2
                    right = mu + fwhm/2
                    intercepts.append((left, right))

                leftmost_intercept = int(np.min([i[0] for i in intercepts]))
                rightmost_intercept = int(np.max([i[1] for i in intercepts]))
                
                # ✅ Compute burst width using sub-burst intercepts (in milliseconds)
                burst_width = (rightmost_intercept - leftmost_intercept) * t_res_reduced * 1e3  # in ms
                burst_width_uncertainty = burst_width * 0.1 if not np.isnan(burst_width) else np.nan

                # ✅ Compute peak S/N from the time series (already in S/N units)
                if 0 <= leftmost_intercept < rightmost_intercept <= len(time_series):
                    peak_sn = np.max(time_series[leftmost_intercept:rightmost_intercept])
                else:
                    peak_sn = np.nan
                
                # ✅ Calculate fluence and flux with validation
                # width in seconds for formulas
                width_seconds = burst_width / 1e3  # Convert ms to seconds
                
                # Check if width is valid (positive and not NaN)
                if width_seconds > 0 and not np.isnan(width_seconds) and not np.isnan(peak_sn):
                    # Calculate fluence using: fluence = (sefd * S/N * sqrt(width)) / sqrt(2 * delv)
                    fluence = (SEFD * np.sum(time_series[leftmost_intercept:rightmost_intercept]) * np.sqrt(width_seconds * 1e3)) / np.sqrt(2 * DELV)  # Jy-ms
                    
                    # Calculate peak flux using: flux = (sefd * S/N) / sqrt(2 * delv * width)
                    dt = 0.715/1024 # Pulse period divided by number of phase bins, this is the time resolution of the data
                    peak_flux = (SEFD * peak_sn) / np.sqrt(2 * DELV * dt)  # Jy
                else:
                    fluence = np.nan
                    peak_flux = np.nan
                
                # Store MJD and width for each subcomponent
                gaussian_mjds_for_burst = []
                gaussian_widths_for_burst = []
                for i in range(0, len(sub_params), 3):
                    mean_bin = sub_params[i + 1]
                    sigma_bin = sub_params[i + 2]
                    # Convert bin position to MJD
                    gaussian_mjd = (mean_bin * t_res_reduced / 86400) + mjd_value
                    # Width in milliseconds
                    gaussian_width = 2.35482 * sigma_bin * t_res_reduced * 1e3  # FWHM in ms
                    gaussian_mjds_for_burst.append(gaussian_mjd)
                    gaussian_widths_for_burst.append(gaussian_width)

                gaussian_mjd_list.append(gaussian_mjds_for_burst)
                gaussian_width_list.append(gaussian_widths_for_burst)

                BW = f_channels_reduced.max() - f_channels_reduced.min()
                l = 1.882e27  # cm
                z = 0.13

                
                burst_width_uncertainty = burst_width * 0.1 if not np.isnan(burst_width) else np.nan
                burst_mjd_val = mjd_value + (0.5 / 86400)

                # Only record g0 (first group) in burst_properties
                if group_id == 0:
                    results_summary.append([burst_mjd_val, peak_flux, fluence, burst_width, f"{burst_code}_g{group_id}"])

                #np.savez(f"{output_prefix}_{burst_code}_g{group_id}.npz", dynamic_spectrum=waterfall_reduced,
                #         f_channels=f_channels_reduced, t_res=t_res_reduced)

                left_idx = max(0, int(leftmost_intercept))
                right_idx = min(len(time), int(rightmost_intercept))
                freq_response = np.nanmean(waterfall_reduced[:, left_idx:right_idx], axis=1)
                freq_response[weights == 0] = np.nan
                valid_idx = ~np.isnan(freq_response)
                filtered_freqs = f_channels_reduced[valid_idx]
                filtered_response = freq_response[valid_idx]

                num_ticks = 3
                yticks = np.linspace(f_channels_reduced.min(), f_channels_reduced.max(), num=num_ticks)

                fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(17, 20), gridspec_kw={'height_ratios': [1, 3]})
                
                # Plot full profile - time*t_res_reduced already gives phase (0-1)
                ax1.plot(time*t_res_reduced, time_series, color='black', label='Time Series')
                
                # Plot Gaussian fit
                if results["fitted_params"]:
                    ax1.plot(time*t_res_reduced, multi_gaussian(time, *results["fitted_params"]), color='red', label='Gaussian Fit')

                # Mark burst width intercepts
                ax1.axvline(x=leftmost_intercept*t_res_reduced, color='blue', linestyle='--', linewidth=1.5)
                ax1.axvline(x=rightmost_intercept*t_res_reduced, color='blue', linestyle='--', linewidth=1.5)
                
                # Add vertical lines to mark the analysis phase range
                ax1.axvline(x=phase_start, color='green', linestyle=':', linewidth=2, alpha=0.7, label='Analysis Range')
                ax1.axvline(x=phase_end, color='green', linestyle=':', linewidth=2, alpha=0.7)

                # Waterfall plot - full phase range
                im = ax2.imshow(waterfall_reduced, aspect='auto', cmap='plasma', origin='lower',
                                extent=[time[0]*t_res_reduced, time[-1]*t_res_reduced, f_channels_reduced.min(), f_channels_reduced.max()],
                                vmin=np.nanpercentile(waterfall_reduced, 5), vmax=np.nanpercentile(waterfall_reduced, 95))
                
                # Add vertical lines to waterfall plot as well
                ax2.axvline(x=phase_start, color='green', linestyle=':', linewidth=2, alpha=0.7)
                ax2.axvline(x=phase_end, color='green', linestyle=':', linewidth=2, alpha=0.7)
                
                #ax1.set_ylabel('Flux (mJy)',fontsize=45)
                ax1.legend(loc = 'upper right',fontsize=42)
                ax2.set_xlabel('Phase',fontsize=45)
                #ax2.set_ylabel('Frequency (MHz)',fontsize=45)
                ax2.set_yticks(yticks)
                ax1.tick_params(axis='both', which='major', labelsize=42)
                ax2.tick_params(axis='both', which='major', labelsize=42)
                #fig.suptitle(f"{output_prefix}_{burst_code}_g{group_id}.npz", fontsize=14)
                plt.tight_layout()

                pdf_pages.savefig(fig)
                plt.close(fig)
        except Exception as e:
            print(f"Error extracting parameters for {filename}: {e}")
            error_log.write(f"{filename}: Parameter extraction failed - {e}\n")
            results_summary.append([mjd_value if not np.isnan(mjd_value) else np.nan, 
                                   np.nan, np.nan, np.nan, f"{burst_code}_failed"])
            gaussian_mjd_list.append([np.nan])
            gaussian_width_list.append([np.nan])
            

    pdf_pages.close()
    error_log.close()

    # Save Gaussian MJDs
    if gaussian_mjd_list:
        max_gaussian_components = max(len(mjds) for mjds in gaussian_mjd_list)
        padded_gaussian_mjds = [mjds + [np.nan] * (max_gaussian_components - len(mjds)) for mjds in gaussian_mjd_list]
        gaussian_mjd_array = np.array(padded_gaussian_mjds, dtype=float)
        np.savetxt(f"{output_prefix}_gaussian_mjds.txt", gaussian_mjd_array, fmt='%.8f', delimiter='\t')
        
        # Save Gaussian widths
        padded_gaussian_widths = [widths + [np.nan] * (max_gaussian_components - len(widths)) for widths in gaussian_width_list]
        gaussian_width_array = np.array(padded_gaussian_widths, dtype=float)
        np.savetxt(f"{output_prefix}_gaussian_widths.txt", gaussian_width_array, fmt='%.4f', delimiter='\t')

    # Save burst properties
    if results_summary:
        burst_properties = np.array(results_summary, dtype=object)
        header = 'Burst_MJD\tPeak_Flux(Jy)\tFluence(Jy-ms)\tWidth(ms)\tBurst_Code'
        np.savetxt(f"{output_prefix}_burst_properties.txt", burst_properties, fmt=['%.8f', '%.6f', '%.6f', '%.4f', '%s'], header=header, delimiter='\t')




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process multiple PSRCHIVE files for burst analysis.')
    parser.add_argument('-f', '--files', type=str, nargs='+', required=True, help='List of PSRCHIVE files')
    parser.add_argument('-n', '--nchan', type=int, required=True, help='Number of frequency channels to scrunch to')
    parser.add_argument('-d', '--dm', type=float, required=True, help='Dispersion measure to set')
    parser.add_argument('-o', '--output_prefix', type=str, required=True, help='Output prefix for results')
    parser.add_argument('--phase_start', type=float, default=0.1, help='Start phase for burst analysis (default: 0.1)')
    parser.add_argument('--phase_end', type=float, default=0.3, help='End phase for burst analysis (default: 0.3)')

    args = parser.parse_args()
    process_files(args.files, args.nchan, args.dm, args.output_prefix, phase_range=(args.phase_start, args.phase_end))
