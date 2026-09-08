import nd2
import matplotlib.pyplot as plt
from tkinter import filedialog as fd
from processing_normalising_nd2 import create_normalised_ROIintensities, create_timearray_woprebleach
import matplotlib.colors as colors
import re
from pathlib import Path
from adjustText import adjust_text


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def safe_filename(value: str) -> str:
    """Return a version of user-provided text that is safe in a filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "untitled"

# Run this file directly to create a graph, or import plot_multipleruns().
# Input files are selected interactively. Generated figures are stored in the
# repository's outputs directory.

#this function allows the user to input how many FRAP experiments they would like to plot
#in the graph and allows for the selection of a corresponding amount of files from a chosen directory,
#then returns a list of the filepaths (as strings)
def filelooper() -> list:
    #would be nice if all the files can be selected at once instead of having to clik on each on separately
    fileno = input('How many files would you like to plot? (please enter a number)')
    filepaths = []

    for _ in range(int(fileno)):
        file_path = fd.askopenfilename(
            title="Select a FRAP measurement",
            initialdir=str(Path.home()),
            filetypes=[("Nikon ND2 files", "*.nd2")],
        )
        if not file_path:
            raise SystemExit("No ND2 file was selected.")
        filepaths.append(file_path)
    return filepaths

#this function uses filelooper() to let the user select which FRAP experiments to plot together in a graph.
#it creates, for each file, a normalised intensity series (y-values) as well as the corresponding times (x-values)
#for each file, the user is asked to input the sample name and humidity
#then a scatter plot is generated where each intensity series is coloured on a gradient according to the humidity it was
#recorded at, where orange is a low humidity and blue is a high humidity.
#each intensity series also has a label with its sample name, so that users can still identify individual samples
#even if they are coloured the same because they were measured at the same humidity.
#a legend with the humidity and corresponding colours is also included
def plot_multipleruns():
    Normalised_intensities = {}
    timeseries = {}
    filepaths = filelooper()
    texts=[]

    #any code involving the colour mapping according to humidity
    #is derived from the AI LLM Claude
    cmap = colors.LinearSegmentedColormap.from_list('humidity_cmap', ['#ff4500', '#ffa500', '#00bfff', '#008000'], N=256)

    for nd2_name in filepaths:
        nd2_format = nd2.ND2File(nd2_name)
        time0_after_bleach = nd2_format.experiment[0].parameters.periods[0].count
        new_key = input('Please give the sample name and humidity')

        norm_int = create_normalised_ROIintensities(nd2_format)
        Normalised_intensities[new_key] = norm_int[time0_after_bleach:]

        timesfit = create_timearray_woprebleach(nd2_format)
        #this doesn't work if you have the same sample name & humidity, it gets overridden
        #so should include 'run2' or something
        timeseries[new_key]= timesfit

        nd2_format.close()
        # print(nd2_format.closed)

    plt.figure(figsize=(10, 6))
    for key, y_values in Normalised_intensities.items():
        # the following regular expression pattern was created by Claude
        pattern_findhumidity = r'\b\d+(?:\.\d+)?(?=\.|\?|!|$|%)'
        humidity_match = re.search(pattern_findhumidity, key)
        if humidity_match is None:
            raise ValueError(
                f"No humidity percentage could be read from the label: {key!r}"
            )
        humidity = humidity_match.group(0)
        #print(humidity)
        color_value = cmap(float(humidity) / 100.0)
        plt.scatter(timeseries[key], y_values, color=color_value, s=3, alpha=0.7, marker='o', label = str(humidity)+r'%')
        samplename = key[:key.index(humidity)]
        if r"," in samplename:
            samplename = samplename.replace(',', '')
        #labels only the last data point, this is not ideal in some cases
        #(would be better to label the average of the last few points or something)
        texts.append(plt.text(timeseries[key][-1], y_values[-1], samplename))
    #keep in mind this title should be changed manually
    title_H = input('What is the title of this graph?')
    plt.title(title_H, fontsize = 20)

    plt.xlabel("Time (s)", fontsize = 15)
    plt.ylabel("Relative intensity", fontsize = 15)

    plt.legend()

    adjust_text(texts)
    # plt.legend()
    plt.grid(True)
    plt.xticks(fontsize = 12)
    plt.yticks(fontsize = 12)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUTPUT_DIR / f"graph_{safe_filename(title_H)}.png"
    plt.savefig(fig_path)
    print(f"Saved figure to {fig_path}")

    plt.close()


if __name__ == "__main__":
    plot_multipleruns()
