# AARP Dataset


## Curation
This Dataset is customly curated:
It extends the SHARP cutouts(Bobra 2015) + summary parameters with EUV channels, 
taken from the surya dataset(Roy 2025): (AIA131, 171, 304) and vector magnetogram channels (hmi_bx/y/z)
It also extends the dataset spacially:
    -there is a custom padding of 20%(min: 10px, max 100px), so the cutout is bigger
    -there is a position dependent limb padding (longitude/x-distance from center):
        norm_x_offset = (sharp_center-image_center)/solar_rad; solar_rad = 1625px
        limb_pad = arcsin(norm_x_offset) * 83.333
        limited to 100px max


## Storage


### Directory Structure
The files are stored in the following format:
year/month/sharp_id/:
    SHARP_{sharp_id}_yyyyymmdd_hh_mm.h5 
    For all the valid hourly timestamps, these .h5 files contain the sharp-cutout image
    with the given 7 channels, all at the same resolution of 0.6"/px

    For each AARP, there is a file sharp_params.csv, where all of the summary parameters are listed for all the given hourly timestamps

### Individual File structure
The files are stored in h5 format, can be opened with h5py.File(path) as f:
    It contains metadata: f.attrs: x/y1/2; x/y1/2_pad, centroid_x_y
    and images=>np.asarray( f[channel])

    Each file may have a different format, but all the channels within one file 
    share the same format





