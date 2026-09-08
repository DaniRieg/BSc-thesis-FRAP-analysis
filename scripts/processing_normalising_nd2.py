import nd2
import numpy as np
import cv2

#this function takes a nd2-format file as input
#and returns the fluorescence channel index as an integer
# this is only viable if there are two channels
# (with one fluorescence channel and one transmission)
def detect_channels(nd2file_cd: nd2.nd2file.ND2File) -> int:
    if nd2file_cd.metadata.channels[0].channel.name == 'TD':
        fluorescence_channel = 1
    else:
        fluorescence_channel = 0
    return fluorescence_channel

#this function takes a nd-2 format file and returns the radius of
#all areas to be monitored (both ROIs and background areas)
#the returned radius is in PIXELS.
# if you have different ROI sizes, and if they are not circular, this will not be reliable
# (as you are using a parameter from the first roi to determine the radii for all ROIs)
# In the measurements for which this script was developed, the ROIs were
# copied and therefore had the same size.
def find_ROI_radius(nd2r: nd2.nd2file.ND2File) -> int:
    ROIsize_frac = nd2r.rois[1].animParams[0].boxShape.sizeX
    FRAP_diameter = (nd2r.attributes.heightPx * ROIsize_frac) / 2  # in pixels
    radius = round(FRAP_diameter / 2)
    return radius

#accepts an ROI as defined in the metadata, returns a tuple with the
#x, y coordinates of that ROI as described in the metadata
def find_ROIcoordinates(ROI: nd2.structures.ROI) -> tuple:
    coordinates = (ROI.animParams[0].centerX, ROI.animParams[0].centerY)
    return coordinates

#accepts a nd2 file, returns a list of tuples where each tuple has x, y
#coordinates as described in the nd2 file metadata.
#only for 'stimulation ROIs' aka the ones that are bleached
#this is filtered using interpType ('4' indicates a bleach happened on that spot)
def find_bleachedspotcoordinates(nd2file_forbleach: nd2.nd2file.ND2File) -> list:
    bleach_coords = []
    for roi in nd2file_forbleach.rois.values():
        if str(roi.info.interpType) == '4':
            bleach_coords.append(find_ROIcoordinates(roi))
    return bleach_coords

#accepts a nd2 file, returns a dictionary with all ROIs (including background)
#where the values are lists of tuples with each tuple containing an x, y coordinates
#as described in the nd2 file metadata.
#there are two ROIs on bleached spot coordinates: stimulation and standard ones.
#the stimulation one is used to bleach, the standard one to collect intensity data.
#whether the standard ROIs are background or not is filtered by interpType and the function
#find_bleachedspotcoordinates
def create_dictionary_ROIcoords(nd2file_definite: nd2.nd2file.ND2File) -> dict:
    tROIs = {'bleach_ROIs': [], 'background_ROIs': []}
    for roi in nd2file_definite.rois.values():
        if str(roi.info.interpType) == '1':
            if find_ROIcoordinates(roi) in find_bleachedspotcoordinates(nd2file_definite):
                tROIs['bleach_ROIs'].append(find_ROIcoordinates(roi))
            else:
                tROIs['background_ROIs'].append(find_ROIcoordinates(roi))
    return tROIs

#accepts a frame in the timeseries, as an array
#as well as an indicator for background or 'normal' ROIs
#returns an 'image' (as a numpy array) with the same size as the input array,
#where all pixels (values in the array) are zero (black) outside the ROIs
#and all pixels (values) inside the ROIs are white
def create_ROI_frame(nd2file_ROIframe: nd2.nd2file.ND2File, img: np.ndarray, indicator: str) -> np.ndarray:
    radius = find_ROI_radius(nd2file_ROIframe)  # in pixels
    FOVsize = nd2file_ROIframe.attributes.heightPx #only works if  your FOV is square
    if indicator == 'ref':
        dict_key = 'background_ROIs'
    elif indicator == 'normal':
        dict_key = 'bleach_ROIs'
    # array of arrays of zeroes (with the same size as FOV in pixels), which the computer shows as black
    tcircle_mask = np.zeros_like(img)
    #looping over each coordinate tuple of the bleach ROIs
    #and converting the units of the coordinates to pixels instead of x & y coordinates
    #and creating circles inside the mask with sizes equal to the ROIs and max color
    #(white for the computer)
    for centre in create_dictionary_ROIcoords(nd2file_ROIframe)[dict_key]:
        xpos, ypos = centre
        xpos_pixels = int(round((FOVsize / 2) + ((FOVsize / 2) * xpos)))
        ypos_pixels = int(round((FOVsize / 2) + ((FOVsize / 2) * ypos)))
        centre_pixels = (xpos_pixels, ypos_pixels)
        cv2.circle(tcircle_mask, centre_pixels, radius, 255, thickness=cv2.FILLED)
    return tcircle_mask

#accepts the 'raw' array intensity values of a single frame
#as well as a variable which indicates whether one is looking at the background or 'normal' ROIs
#then uses create_ROI_frame to make the frame where everything is black except the considered ROIs
#outputs the average intensity for those ROIs in that frame as a float
def finding_average_intensity(nd2file_avgint: nd2.nd2file.ND2File, img: np.ndarray, indicator_avint: str) -> float:
    img_with_ROIs = create_ROI_frame(nd2file_avgint, img, indicator_avint)
    # counting the number of pixels in ALL the ROIs
    numpixels_inROIs = np.sum(img_with_ROIs > 0)
    # what bitwise_and does: if both corresponding values are non-zero (or "on" in binary terms),
    # the resulting value will be the same as the first operand (the pixel intensity from test_img_8bit).
    # If either value is zero, the result will be zero
    #so ROI_coloured is now completely black (zero) except the ROIs, which have the same values
    #as they did in the original intensity array.
    ROI_coloured = cv2.bitwise_and(img, img_with_ROIs)
    # taking the average intensity over ALL ROIs considered
    intensity = np.sum(ROI_coloured) / numpixels_inROIs
    return intensity

def create_normalised_ROIintensities(nd2file_norm: nd2.nd2file.ND2File) -> np.ndarray:
    fluorescence_channel = detect_channels(nd2file_norm)
    # for experiments where the pre-bleach scanning time was set at e.g. 20 seconds, this is 20
    #HOWEVER if there was any delay here, the 'count' will not corresponds to the actual time in seconds.
    time0_after_bleach = nd2file_norm.experiment[0].parameters.periods[0].count  # in steps
    frameCount = nd2file_norm.metadata.contents.frameCount
    data_array = np.asarray(nd2file_norm)
    #some empty arrays to hold the ROI intensities for the whole timeseries.
    #so these will eventually be 1D arrays, with the same length as the frame count taken from the metadata.
    ROI_Intensity = np.zeros(frameCount)
    Ref_Intensity = np.zeros(frameCount)

    #loops over each frame, creates the frame where all values except the ROIs are brought to zero
    #(separately for the background and 'normal' ROIs)
    #calculates the average intensity over both groups of ROIs, puts them in the arrays made above
    for t in range(0, frameCount):
        img = data_array[t, fluorescence_channel, :, :]
        img_8bit = np.rint(img * (np.iinfo(np.uint8).max / np.max(img))).astype(np.uint8)
        ROI_Intensity[t] = finding_average_intensity(nd2file_norm, img_8bit, 'normal')
        Ref_Intensity[t] = finding_average_intensity(nd2file_norm, img_8bit, 'ref')

    #this essentially 'straightens the background'
    #using the first five points to calculate the average initial background intensity
    bleaching_factor = Ref_Intensity[:] / np.mean(Ref_Intensity[0:5])
    bgcorr_ROI_Intensity = ROI_Intensity[:] / bleaching_factor

    #bringing everything between [0,1]
    Normalised_ROI_Int = (bgcorr_ROI_Intensity - bgcorr_ROI_Intensity[time0_after_bleach]) / (np.mean(bgcorr_ROI_Intensity[0:time0_after_bleach]) - bgcorr_ROI_Intensity[time0_after_bleach])
    return Normalised_ROI_Int

#this function accepts a nd2-format file, from the metadata extracts
#information on the time schedule used
#and creates an array where each number represents the time (in seconds)
#at which the corresponding frame was recorded.
#so this array will have the same length as amount of frames in the measurement.
def create_timearray_all(nd2file_timesall: nd2.nd2file.ND2File) -> np.ndarray:
    start_newperiod = 0
    timesarray = []
    phases = len(nd2file_timesall.experiment[0].parameters.periods)
    #going from 1 excludes the first (pre-bleach) period.
    #so only works if there is only one pre-bleach period
    for i in range(0, phases):
        count = nd2file_timesall.experiment[0].parameters.periods[i].count
        step=nd2file_timesall.experiment[0].parameters.periods[i].periodMs/1000 #in seconds
        #for if the delay is 0:
        if step == 0:
            step = 1
        timesarray_add = np.arange(start_newperiod, start_newperiod + (count*step), step)
        timesarray = np.concatenate((timesarray, timesarray_add))
        start_newperiod = timesarray[-1]+step
    return timesarray

#this function just cuts the pre-bleach period out of the
#time array created by function create_timearray_all
def create_timearray_woprebleach(nd2file_times: nd2.nd2file.ND2File) -> np.ndarray:
    time0_after_bleacht = nd2file_times.experiment[0].parameters.periods[0].count
    timesall = create_timearray_all(nd2file_times)
    times_wo_prebleach = timesall[time0_after_bleacht:]
    return times_wo_prebleach
    #could add in an error check here for the length of the created time array
