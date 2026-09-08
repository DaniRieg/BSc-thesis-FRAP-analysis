from processing_normalising_nd2 import create_normalised_ROIintensities, create_timearray_woprebleach, find_ROI_radius
import numpy as np
from scipy.optimize import curve_fit
import mpmath
import nd2

#this function accepts the model parameter tau_D as well as the time series (x-values) for which the
#model values should be generated. It returns these model values (y-values) as an array
def Diff_2D_FRAP(t: np.ndarray, tau_D: float) -> np.ndarray:
    function_results = np.zeros(len(t))
    for val in range(0,len(t)):
        function_results[val] = (mpmath.exp(-tau_D/(2*t[val])))*(mpmath.besseli(0, (float(tau_D) / (2 *float(t[val])))) + mpmath.besseli(1,(float(tau_D) / (2 * float(t[val])))))
    return function_results

#this function accepts the three model parameters for a double-term fit (two tauD's and the component fraction)
#as well as the time series (x-values) for which the model values should be generated.
# It returns these model values (y-values) as an array
def Diff_2D_FRAP_double_exp(t: np.ndarray, tau_D: float, tau_D_2: float, A: float) -> np.ndarray:
    function_results = np.zeros(len(t))
    for val in range(0,len(t)):
        function_results[val] = A * mpmath.exp(-tau_D/(2*t[val])) * (mpmath.besseli(0, (float(tau_D) / (2 *float(t[val])))) + mpmath.besseli(1,(float(tau_D) / (2 * float(t[val]))))) + (1-A) * mpmath.exp(-tau_D_2/(2*t[val])) * (mpmath.besseli(0, (float(tau_D_2) / (2 *float(t[val])))) + mpmath.besseli(1,(float(tau_D_2) / (2 * float(t[val])))))
    return function_results

#this function accepts a nd2 file, creates the normalised intensity series and the corresponding time values,
#and returns the model fit values, the covariance of the fit, and the model parameter
def create_fit_singleexp(nd2file_fit: nd2.nd2file.ND2File) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    norm_intensities_pertimestep = create_normalised_ROIintensities(nd2file_fit)
    time0_after_bleach_fit = nd2file_fit.experiment[0].parameters.periods[0].count
    # array of timepoints ONLY in the recovery phase, spaced at intervals of timestep
    times_fit = create_timearray_woprebleach(nd2file_fit)
    # curve_fit fits a function (Diff_2D_FRAP(_double_exp)) to a set of datapoints
    # tau_D_fit is, very simply put, the x in ax+b=c
    #still avoiding the 0 at the start of the normalised intensities here
    tau_D_fit, covariance = curve_fit(Diff_2D_FRAP, times_fit, norm_intensities_pertimestep[time0_after_bleach_fit:],check_finite=True)
    y_fit = Diff_2D_FRAP(times_fit[1:], tau_D_fit[0])
    return y_fit, covariance, tau_D_fit

#this function essentially doles the same as create_fit_singleexp except for a double-term model.
#so it returns, alongside the model fit values and the covariance, the three parameters
def create_fit_doubleexp(nd2file_fit: nd2.nd2file.ND2File) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    norm_intensities_pertimestep = create_normalised_ROIintensities(nd2file_fit)
    time0_after_bleach_fit = nd2file_fit.experiment[0].parameters.periods[0].count
    # array of timepoints in the recovery phase, spaced at intervals of timestep
    times_fit = create_timearray_woprebleach(nd2file_fit)
    # curve_fit fits a function (Diff_2D_FRAP(_double_exp)) to a set of datapoints
    # tau_D_fit is, very simply put, the x in ax+b=c
    #boundaries and initial guesses need to be adjusted accordingly.
    FRAP_parameters, covariance = curve_fit(Diff_2D_FRAP_double_exp, times_fit, norm_intensities_pertimestep[time0_after_bleach_fit:], check_finite=True, bounds=(0, [1e09, 1e09, 1]), p0=[200, 1e06, 0.5])
    y_fit = Diff_2D_FRAP_double_exp(times_fit[1:], FRAP_parameters[0], FRAP_parameters[1], FRAP_parameters[2])
    # You would compare these predictions (y_fit) to the actual observed values
    # (Norm_ROI_Int) to validate your model.
    # You don’t pass Norm_ROI_Int because it is the observed data used to fit the model, not an input to it.
    return y_fit, covariance, FRAP_parameters

# Determine the apparent diffusion constant, and convert it from micron^2/s to cm^2/s (*10^-8)
# while making sure the format is scientific when added as string later
def calc_Dcoeff(nd2file_calcD: nd2.nd2file.ND2File, indicator_calcD: str, tau_Ds: np.ndarray)-> str | tuple[str, str]:
    radius = find_ROI_radius(nd2file_calcD)
    pixel_size = nd2file_calcD.voxel_size()[0] #in µm
    # convert radius from pixels to micron
    radius_um = round(radius * pixel_size)
    if indicator_calcD == 'single':
        app_D = "{:.2e}".format(float((radius_um ** 2) / tau_Ds) * (10 ** (-8)))
    elif indicator_calcD == 'double':
        app_D_1 = "{:.2e}".format(float((radius_um ** 2) / tau_Ds[0]) * (10 ** (-8)))
        app_D_2= "{:.2e}".format(float((radius_um ** 2) / tau_Ds[1]) * (10 ** (-8)))
        app_D=(app_D_1, app_D_2)
    return app_D
