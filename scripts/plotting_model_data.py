from processing_normalising_nd2 import create_normalised_ROIintensities, create_timearray_woprebleach
from modeling import create_fit_singleexp, create_fit_doubleexp, calc_Dcoeff
from plotting_multiple_runs import filelooper
import matplotlib.pyplot as plt
import nd2
import numpy as np
from pathlib import Path
import re


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def safe_filename(value: str) -> str:
    """Return a version of user-provided text that is safe in a filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "untitled"

# This script can be run directly. The user selects input files through a file
# dialogue, while generated figures and parameter files are stored in the
# repository's outputs directory.

#this function creates a scatter plot with the normalised intensity series obtained from a FRAP experiment
#as well as a model fit to it, and, optionally, a text file with the model covariance, its parameters, and diffusion coefficient(s).
#the user may choose how many and which files to select, each of which will generate a separate output
#e.g. if the user chooses 5 files, there will be 5 graphs and optionally 5 textfiles generated
#the user is also asked to input a title for each graph (which is also incorporated into the filepath/file name)
def plot_rawdata_andfit(indicator_fittype: str, indicator_textfile: str):
    if indicator_fittype not in {"single", "double"}:
        raise ValueError("The fit type should be 'single' or 'double'.")
    if indicator_textfile not in {"yes", "no"}:
        raise ValueError("The parameter-file choice should be 'yes' or 'no'.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    filepaths = filelooper()
    for filename in filepaths:
        nd2file_plot = nd2.ND2File(filename)
        time0_after_bleach_plot = nd2file_plot.experiment[0].parameters.periods[0].count
        norm_int_plot = create_normalised_ROIintensities(nd2file_plot)
        times_fit = create_timearray_woprebleach(nd2file_plot)

        if indicator_fittype == 'single':
            fit_data, covariance, FRAP_parameters = create_fit_singleexp(nd2file_plot)
        elif indicator_fittype == 'double':
            fit_data, covariance, FRAP_parameters = create_fit_doubleexp(nd2file_plot)

        fig, ax = plt.subplots()

        # Plot the normalized fluorescence intensity inside the bleached spot for all times, for a single z
        ax.plot(times_fit[1:], norm_int_plot[time0_after_bleach_plot + 1:], ls='none', marker='o', markersize=2, c="black")

        # Plot the fit using the 2D diffusion model after the bleaching occured, shifted by the time spent taking a baseline
        ax.plot((times_fit[1:]), fit_data, linestyle="--", color="darkgreen")


        # Add labels, further formatting
        ax.set(xlabel="time (s)", ylabel="relative intensity")
        title_plot = input('What is the title for this plot?')
        plt.title(title_plot)
        plt.suptitle(f"{indicator_fittype} exponent")
        fig.tight_layout()

        # Save it in the repository's output folder
        safe_title = safe_filename(title_plot)
        fig_path = OUTPUT_DIR / f"graph_{safe_title}_{indicator_fittype}_exponent.png"
        fig.savefig(fig_path)
        print(f"Saved figure to {fig_path}")

        # Close active figures
        plt.close(fig)

        #same potential for error as above - if user does not input 'yes', the textfile will not be generated
        if indicator_textfile == 'yes':
            generate_textfile_withparameters(nd2file_plot, indicator_fittype, covariance, title_plot, FRAP_parameters)

        nd2file_plot.close()

#this function is now really only callable in the plot_rawdata_andfit function, where it gets all the parameters from.
#the upside is then that the modeling functions do not get run twice.
#the downside is that this function is difficult to run independently (e.g. with just a nd2 file as its parameter)
def generate_textfile_withparameters(nd2file_txt: nd2.ND2File, indicator_fittype_text: str, covariance_txt: np.ndarray, title_txtfile: str, FRAP_parameters_ortauD: np.ndarray):
    if indicator_fittype_text == 'single':
        apparent_Dcoeff = calc_Dcoeff(nd2file_txt, 'single', FRAP_parameters_ortauD)
    elif indicator_fittype_text == 'double':
        apparent_Dcoeff = calc_Dcoeff(nd2file_txt, 'double', FRAP_parameters_ortauD)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_title = safe_filename(title_txtfile)
    text_path = OUTPUT_DIR / f"parameters_{indicator_fittype_text}_exponent_{safe_title}.txt"
    if indicator_fittype_text == 'double':
        with text_path.open('w', encoding='utf-8') as file:
            file.write("\n".join((
                f"Model covariance: {covariance_txt}", #the rounding is arbitrary
                # f"Fractional recovery: {fractional_recovery_txt}",
                f"Component fractions: {FRAP_parameters_ortauD[2]} and {1-FRAP_parameters_ortauD[2]}",
                f"TauD: {FRAP_parameters_ortauD[0]} and {FRAP_parameters_ortauD[1]}",
                f"Diffusion coefficients, in (cm^2)/s: {apparent_Dcoeff[0]} and {apparent_Dcoeff[1]}"
        )))
    elif indicator_fittype_text == 'single':
        with text_path.open('w', encoding='utf-8') as file:
            file.write("\n".join((
                f"Model covariance: {covariance_txt}",
                # f"Fractional recovery: {fractional_recovery_txt}",
                f"TauD: {FRAP_parameters_ortauD}",
                f"Diffusion coefficient, in (cm^2)/s: {apparent_Dcoeff}"
        )))
    print(f"Saved parameters to {text_path}")


def main() -> None:
    fit_type = input("Fit a single- or double-term model? ").strip().lower()
    write_parameters = input("Generate a parameter text file? (yes/no) ").strip().lower()
    plot_rawdata_andfit(fit_type, write_parameters)


if __name__ == "__main__":
    main()
