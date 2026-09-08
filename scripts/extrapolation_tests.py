from modeling import Diff_2D_FRAP_double_exp
from tkinter import filedialog as fd
import numpy as np
from pathlib import Path

#TO RUN THIS CODE:
#the user will be asked to choose a text file to analyse.
#this text file should be an output from 'plotting_model_data.py', which contains the parameters for the model.
#then the user can input a time point at which to calculate the model's intensity value for.
#this input should be in the format: [number] seconds/days, where the number can also be
#in scientific format (e.g. 1e07)

#ideas for improvements of this code:
#also being able to calculate the time at which the intensity would
#return ot (or become close to) 1
#this code only works for double-term model
#would be nice to get a reminder/see which file you are working with

def daystoseconds_converter(days:int) -> int:
    seconds = days * 24 * 60 * 60
    return seconds

def main() -> None:
    file_path = fd.askopenfilename(
        title="Select a model-parameter file",
        initialdir=str(Path.home()),
        filetypes=[("Text files", "*.txt")],
    )
    if not file_path:
        raise SystemExit("No parameter file was selected.")

    print(file_path)  # allows the user to check which file is being used

    with open(file_path, encoding="utf-8") as f:
        information = f.read()

    cf = float(information[information.index('fractions') + 11:information.index('and')])
    tauDs = information[information.index('TauD')+6:information.index('Diffusion')]
    tauD1 = float(tauDs[:tauDs.index('and')])
    tauD2 = float(tauDs[tauDs.index('and')+4:])

    x_value = input('at what timepoint would you like to calculate the fractional'
                    'intensity recovery? please indicate'
                    'time unit.'
                    'input "stop" to stop the process')

    # This currently handles days or seconds only.
    while x_value != 'stop':
        if 'seconds' in x_value:
            x_valuesec = float((x_value[:x_value.index('seconds')]))
        elif 'days' in x_value:
            x_valuedays = float(x_value[:x_value.index('days')])
            x_valuesec = daystoseconds_converter(x_valuedays)
        else:
            print('Please enter a time in days or seconds.')
            x_value = input('Enter another timepoint, or "stop": ')
            continue

        y_fit = Diff_2D_FRAP_double_exp(np.array([x_valuesec]), tauD1, tauD2, cf)
        print(y_fit)
        x_value = input('Enter another timepoint, or "stop": ')


if __name__ == "__main__":
    main()
