
import sunpy.visualization.colormaps as sunpy_cm
import matplotlib.pyplot as plt
from datetime import datetime
import os
import xarray as xr
import numpy as np
from pathlib import Path
import h5py
import json
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ALL_CHANNELS = [
    'aia94', 'aia131', 'aia171', 'aia193', 'aia211', 'aia304', 'aia335', 'aia1600',
    'hmi_m', 'hmi_bx', 'hmi_by', 'hmi_bz', 'hmi_v'
]

# Local data locations (modified from the original Surya code: configurable via environment variables).
_DATA_ROOT = os.environ.get("BZ_DATA_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "data", "external"))
SDO_BASE = os.environ.get("SURYA_SDO_BASE", os.path.join(_DATA_ROOT, "Surya_full_data_hourly"))
AR_MASK_BASE = os.environ.get("SURYA_AR_MASK_BASE", os.path.join(_DATA_ROOT, "surya-bench-ar-segmentation", "data")) + "/"

# Process the tensors (e.g., scaling or normalization)
CHANNEL_COLORMAPS = {
    "aia94": sunpy_cm.cmlist["sdoaia94"],
    "aia131": sunpy_cm.cmlist["sdoaia131"],
    "aia171": sunpy_cm.cmlist["sdoaia171"],
    "aia193": sunpy_cm.cmlist["sdoaia193"],
    "aia211": sunpy_cm.cmlist["sdoaia211"],
    "aia304": sunpy_cm.cmlist["sdoaia304"],
    "aia335": sunpy_cm.cmlist["sdoaia335"],
    "aia1600": sunpy_cm.cmlist["sdoaia1600"],
    "hmi_m": plt.get_cmap("Greys_r"), #Line-of-sight magnetic field strength
    "hmi_bx": plt.get_cmap("Greys_r"),
    "hmi_by": plt.get_cmap("Greys_r"),
    "hmi_bz": plt.get_cmap("Greys_r"),
    "hmi_v": plt.get_cmap("bwr"),  # Special case for
    # "hmi_m": sunpy_cm.cmlist["hmimag"],
    # "hmi_bx": sunpy_cm.cmlist["hmimag"],
    # "hmi_by": sunpy_cm.cmlist["hmimag"],
    # "hmi_bz": sunpy_cm.cmlist["hmimag"],
    # "hmi_v": plt.get_cmap("bwr"),  # Special case for 'hmi_v' #Alt. "Greys_r"
}

NC_META_DEFAULT = {
                 "ctype1": "HPLN-TAN",
                 "ctype2": "HPLT-TAN",
                'cdelt1': 0.6, 
                'cdelt2': 0.6,  # arcsec/pixel
                'crpix1': 2048.5,#1987,#2048.5,#1987,#2048.5,   
                'crpix2': 2048.5,#1987,#2048.5,#1987,#2048.5,  # sun center pixels
                'crval1': 0.0, 
                'crval2': 0.0,  # reference world coordinates
                'cunit1': 'arcsec', 
                'cunit2': 'arcsec',
                'rsun_fix_as': 976.0,  # standardized solar radius in arcsec
                'r_sun_px': 976.0 / 0.6 , # solar radius in pixels #"RSUN_FIX"
                'rsun_obs_as': 976.0,   # observed solar radius in arcsec
                "dsun_m": 1.495978707e11,   # 1 AU [m] #"DSUN_REF": 149597870691.0,
                "rsun_m": 696000000.0,      # solar radius [m]
                "crln_obs": 0.0,              # Carrington longitude of observer [deg]
                "crlt_obs": 0.0,              # heliographic latitude of observer [deg]
                "crota2": 0.0,
                "date_obs": "",
                "t_obs": "",
                "bunit": "Gauss",
                "telescop": "SDO/HMI",
                "xdim": 4096,
                "ydim": 4096,

            }

def get_rsun_obs_adj_center(rsun_obs, sun_center, print=False):
    """adjusts center to the bottom left depending on rsun_obs"""
   
    max_rsun_error_arcsec = 32
    max_histogram_offset_px = 70#np.array([70, 70])
    rsun_error_arcsec = 976.0 - rsun_obs
    
    normalized_rsun_error = rsun_error_arcsec / max_rsun_error_arcsec
    histogram_offset = normalized_rsun_error * max_histogram_offset_px

   
    rsun_obs_adj_center = np.array([sun_center[0] - histogram_offset, sun_center[1] - histogram_offset])
    
    #print(f"RSUN_OBS adjusted center offset: {rsun_obs_adj_center:.2f} px")

    if print:
        print(f"Header RSUN_OBS: {rsun_obs:.2f} arcsec")
        print(f"RSUN_OBS error compared to assumed 976 arcsec: {rsun_error_arcsec:.2f} arcsec")
        print(f"Resulting offset in pixels: {histogram_offset:.0f} px")
        print(f"Adjusted header center based on RSUN_OBS: ({rsun_obs_adj_center[0]:.2f}, {rsun_obs_adj_center[1]:.2f}) px")
    
    return rsun_obs_adj_center

def get_nc_header(meta, hmi_data=None, invert_crpix: bool=False, print_m: bool = True) -> dict:
    """Extracts WCS header information from NetCDF metadata,
    with optional CRPIX inversion.
    and adds adjustment of center based on RSUN_OBS.
    Returns a dictionary with WCS parameters."""
    original_crpix1, original_crpix2 = meta["crpix1"], meta["crpix2"]
    if print_m:
        print(f"Original CRPIX values from metadata: crpix1 = {original_crpix1:.0f}, crpix2 = {original_crpix2:.0f}")
    if invert_crpix:
        flipped_crpix1, flipped_crpix2 = mirror_px_across_center(original_crpix1, original_crpix2, 2048.0, 2048.0)
        if print_m:
            print(f"Flipped CRPIX values across center: flipped_crpix1 = {flipped_crpix1}, flipped_crpix2 = {flipped_crpix2}")
        original_crpix1, original_crpix2 = flipped_crpix1, flipped_crpix2
    rsun_obs = meta.get("rsun_obs", None)
    if rsun_obs is not None:
        rsun_obs_adj_center = get_rsun_obs_adj_center(rsun_obs, sun_center=np.array([2048.0, 2048.0]), print=False)
    header={"xdim": hmi_data.shape[0] if hmi_data is not None else NC_META_DEFAULT["xdim"],
            "ydim": hmi_data.shape[1] if hmi_data is not None else NC_META_DEFAULT["ydim"],
            "original_crpix1": original_crpix1,
            "original_crpix2": original_crpix2,
            "original_cdelt1": meta["cdelt1"],
            "original_cdelt2": meta["cdelt2"],
            "rsun_obs_adj_center1": rsun_obs_adj_center[0] if rsun_obs is not None else None,
            "rsun_obs_adj_center2": rsun_obs_adj_center[1] if rsun_obs is not None else None
    }


    #print(f"Flipped CRPIX values in header: : original_crpix1 = {header['original_crpix1']}, original_crpix2 = {header['original_crpix2']} (inverted from metadata crpix1={meta['crpix1']}, crpix2={meta['crpix2']})")

    relevant_nc_headers= [
        "ctype1",
        # "HPLN-TAN"),
        "ctype2",
         # "HPLT-TAN"),
        "crpix1",  # pixel coord of center x
        "crpix2",  # pixel coord of center y
        "crota2",  # rotation of camera to fixed sun [deg]
        "crval1",  # ref. reference coord of center x
        "crval2",  # ref. referce coord of center y
        "cdelt1",  # platescale of original image in arcsec/px (x-dim)
        "cdelt2",  # patescale of original image in arcsec/px (y-dim)
        "cunit1",
        "cunit2",
        "dsun_obs",
        "dsun_ref",  # , 149597870691.0),
        "rsun_ref",  # , 696000000.0),
        "rsun_obs",  # arcsec, #this might work for aia?
        "rsun_fix_as",  # , 976),
        'r_sun',#: meta.get('r_sun', None),  # solar radius in pixels
        #"CRLN_OBS": meta.get("crln_obs"),
        # "CRLT_OBS": meta.get("crlt_obs"),
        # "HGLN_OBS": meta.get("hgln_obs"),   # Stonyhurst lon of observer – required by SunPy, not in file?
        # "HGLT_OBS": meta.get("hglt_obs"),   # Stonyhurst lat of observer – required by SunPy
        #"DATE-OBS": meta.get("date-obs"),  # , ""),
        "t_obs",  # , ""),
        'crln_obs',#: meta.get('crln_obs', None),    # Carrington longitude of observer [deg]
        'crlt_obs',#: meta.get('crlt_obs', None),    # heliographic latitude of observer [deg]
    ]
    
    for key in relevant_nc_headers:
        header[key]= meta.get(key)
        if key in ["r_sun", "rsun_fix_as", "rsun_obs", "rsun_obs_as", 'r_sun_px']:
            #default_value = NC_META_DEFAULT.get(key)
            value = header[key]
            default_value_str = f"{value:.2f}" if value is not None else "None"
            value_str = f"{header[key]:.2f}" if header[key] is not None else "None"
            if print_m:
                print(f"  {key}: {value_str},  (default {default_value_str})")

    return header



def compute_vmin_vmax(
    *arrays, percentile_low: float = 1.0, percentile_high: float = 99.0
) -> tuple[float, float]:
    """
    Compute vmin and vmax across multiple arrays using percentiles.

    Args:
        *arrays: Variable number of numpy arrays
        percentile_low: Lower percentile for vmin
        percentile_high: Upper percentile for vmax

    Returns:
        Tuple of (vmin, vmax)
    """
    combined = np.concatenate([arr.flatten() for arr in arrays])
    vmin = np.percentile(combined, percentile_low)
    vmax = np.percentile(combined, percentile_high)
    return vmin, vmax

def str_to_datetime(timestamp: str, format: str | None = None) -> datetime:
    """ Convert a timestamp string to a datetime object. Supports multiple formats.
    Args:        timestamp (str): Timestamp string in format YYYYMMDD_HHMM or YYYY-MM-DDTHH:MM or YYYY-MM-DDTHH:MM:SS
    Returns:        datetime: Corresponding datetime object
    """
    if format:
        try:
            return datetime.strptime(timestamp, format)
        except ValueError:
            raise ValueError(f"Timestamp {timestamp} does not match format {format}")

    if isinstance(timestamp, str):
        #ex. name: 20120301_0100; format: YYYYMMDD_HHMM
        try:
            dt = datetime.strptime(timestamp, "%Y%m%d_%H%M")
        except ValueError:
            #alternative format: 2013-01-13T01:00; format: YYYY-MM-DDTHH:MM
            try:
                dt = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M")
            except ValueError:
                dt = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%S")
     #ex. name: 20120301_0100; format: YYYYMMDD_HHMM
        # try:
        #     timestamp = datetime.strptime(timestamp, "%Y%m%d_%H%M")
        # except ValueError:
        #     #alternative format: 2013-01-13T01:00; format: YYYY-MM-DDTHH:MM

        #     try:
        #         timestamp = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M")
            
    else:
        raise ValueError(f"Invalid timestamp format: {timestamp}. Must be a string in format YYYYMMDD_HHMM or YYYY-MM-DDTHH:MM")
    return dt

def nc_path_for_dt(dt: datetime, sdo_dir: str = SDO_BASE) -> Path:
    """Construct the expected .nc path for *dt* under *sdo_dir*."""
    fname = dt.strftime("%Y%m%d_%H00.nc")
    return Path(sdo_dir) / dt.strftime("%Y") / dt.strftime("%m") / fname



def load_sdo_image(timestamp_dt: datetime, channel: str = 'aia304',  downsample_factor: int =1,
invert_crpix: bool = False,
load_image: bool = True,
print_m: bool = True
) -> tuple[np.ndarray, np.ndarray, str, datetime, dict]:
    """
    Loads one channel SDO image from NetCDF file.
    
    Args:
        timestamp_dt: Datetime object
        channel: Channel name (default: 'aia304')
        
    Returns:
        Tuple of (image_data, timestamp_str, datetime_obj, header)
            image_data: numpy array of shape (H, W)
            timestamp_str: formatted timestamp string
            datetime_obj: datetime object of the image timestamp
            header: dictionary containing WCS coordinate information
    """
    assert isinstance(timestamp_dt, datetime)
    # Parse date and time
    filepath = nc_path_for_dt(timestamp_dt, sdo_dir=SDO_BASE)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"SDO data file not found: {filepath}")

    if print_m:
        print(f"Loading SDO data from: {filepath}")
    
    # Load NetCDF file
    with xr.open_dataset(filepath, engine="h5netcdf", chunks=None, cache=False) as ds:
        # Check if channel exists
        if channel not in ds.data_vars:
            available_channels = list(ds.data_vars.keys())
            raise ValueError(f"Channel '{channel}' not found. Available channels: {available_channels}")
        
        # Load the specific channel
  
        image_data = ds[channel].values if load_image else None
        
        # Extract WCS coordinate information from metadata
        channel_var = ds[channel]
        
        # Try to get WCS info from meta_1 (Level 1.5) first, fallback to meta_0 (Level 1.0)
        wcs_meta = None
        for meta_key in ['meta_1', 'meta_0']:
            if hasattr(channel_var, 'attrs') and meta_key in channel_var.attrs:

                try:
                    wcs_meta = json.loads(channel_var.attrs[meta_key]) if isinstance(channel_var.attrs[meta_key], str) else channel_var.attrs[meta_key]
                   # break
                except:
                    if print_m:
                        print("Could not load meta")
                    continue
        
      
        if wcs_meta is None:
            # Fallback: use standardized values for pre-processed Surya data
            if print_m:
                print(f"Warning: WCS metadata not found for channel '{channel}' in {filepath}. Using default WCS values.")
        # else:
        #     if print_m:
        #         print(f"WCS metadata found for channel '{channel}' in {filepath}. Extracting WCS parameters.")


        if print_m:
            print(f"Original WCS metadata for channel '{channel}' in {filepath}:")



        header = get_nc_header(wcs_meta, image_data, invert_crpix, print_m=print_m)  # Invert CRPIX to match SunPy's convention

    if print_m:
        print(
            f" Original File metadata for cdelt1 & cdelt2: {header['cdelt1']} & {header['cdelt2']}"
        )
    if "hmi" in channel and (header['cdelt1'] != 0.6 or header['cdelt2'] != 0.6):
        if print_m:
            print("Replacing them with 0.6")
        header["cdelt1"] = 0.6  # override with nominal value for consistency with SHARP CEA
        header["cdelt2"] = 0.6
    # if "hmi" in channel:
    #     image_scale = header['original_cdelt1']
    #     #scale_factor_str = f" {header['original_cdelt1']:.4f} / 0.60 = {scale_factor:.4f}"

    # else: 
    #     #scale_factor = 0.5/header["original_cdelt1"] # SHARP coords are at 0.5 arcsec/px, aia cdelt is 0.6 arcsec/px, so we need to scale by 0.5/0.6 to match SHARP coords
    #     #scale_factor_str = f"0.5/{header['original_cdelt1']:.4f} / 0.6 = {scale_factor:.4f}"
    # print(f"Using scale factor of {scale_factor_str} to convert SHARP coords to pixel coords for channel '{channel}' \n"
    #f" in {filepath} "
    #)

    None_counter = 0
    for key, value in header.items():
        if value is None:
            None_counter += 1
            if print_m:
                print(f"Warning: WCS parameter '{key}' is missing in metadata for channel '{channel}' ")#in {filepath}. Using default value of { NC_META_DEFAULT.get(key, None)}.")
            header[key] = NC_META_DEFAULT.get(key, None)  # Try to get it from defaults, or set to None
    if print_m:
        print(f"Found {None_counter} missing WCS parameters in metadata for channel '{channel}' in {filepath}.")


    crota2 =wcs_meta.get("crota2", 0.0) if wcs_meta else 0.0
    if print_m and abs(crota2) > 0.1:
        print(f"  Warning: CROTA2 = {crota2:.3f} deg – the analytic WCS transform "
              f"below assumes no rotation; pixel positions may be slightly off.")

    if print_m:
        if image_data is not None:
            print(f"  Shape  : {image_data.shape}")
        print(f"  T_OBS  : {header.get('t_obs', 'N/A')}")
        print(f"  CDELT  : {header['cdelt1']:.4f} arcsec/px")
        print(f"  CRPIX  : ({header['crpix1']:.1f}, {header['crpix2']:.1f})")
        print(f"  B0/L0  : {header['crlt_obs']:.2f}° / {header['crln_obs']:.2f}°")

    if downsample_factor > 1 and image_data is not None:
        #DS = downsample_factor
        image_ds = np.nanmean(
            image_data.reshape(
                image_data.shape[0] // downsample_factor, downsample_factor,
                image_data.shape[1] // downsample_factor, downsample_factor,
            ),
            axis=(1, 3),
        )
        if print_m:
            print(f"  Down-sampled to {image_ds.shape}")
    else:
        image_ds = None

    if print_m:
        if image_data is not None:
            print(f"Loaded {channel} image with shape: {image_data.shape}")
        print(f"WCS info: CDELT={header['cdelt1']:.2f} arcsec/pixel, Sun center=({header['crpix1']:.1f}, {header['crpix2']:.1f}) pixels")
    
    timestamp_str = timestamp_dt.strftime("%Y-%m-%d %H:%M UT")
    
    return image_data, image_ds, timestamp_str, timestamp_dt, header


def get_image_path(timestamp: datetime | str, mode: str = "image")->tuple[Path, datetime]:
    """Takes in the timestamp and returns the path to the corresponding image.
        timestamp can alternatively be the filenamebase (e.g. "20120301_0100") as a string, 
        in which case it will be parsed to a datetime object.
    Args:
        timestamp (str): Timestamp in the format YYYYMMDD_HHMM (e.g., 20110301_0100) 
                                       or format YYYY-MM-DDTHH:MM (e.g. 2014-02-01T00:00")
                or a datetime object
            mode (str): "image" or "ar_mask" to specify which type of file to look for

    Returns:
        image_path: Path to the corresponding image file and the datetime object of the timestamp
        datetime: datetime object of the timestamp
    """
    if isinstance(timestamp, str):
        timestamp = str_to_datetime(timestamp)
       

    if mode=="image":
        base_dir = SDO_BASE
    elif mode=="ar_mask":
        base_dir = AR_MASK_BASE
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'image' or 'ar_mask'.")

    
    year, month, day, hour, minute = timestamp.strftime("%Y"), timestamp.strftime("%m"), timestamp.strftime("%d"), timestamp.strftime("%H"), timestamp.strftime("%M")
    #timestamp.month returns an int, but we need it as a zero-padded string for the filename
    #year, month, day, hour, minute = timestamp.year, timestamp.month, timestamp.day, timestamp.hour, timestamp.minute
    #year, month, day, hour, minute = timestamp[:4], timestamp[5:7], timestamp[8:10], timestamp[11:13], timestamp[14:16]
    filename_stem = f"{year}{month}{day}_{hour}{minute}"
    if mode=="image":
        filename = f"{filename_stem}.nc"
    elif mode=="ar_mask":    
        filename = f"{filename_stem}.h5"
    image_path = Path(base_dir) / year / month / filename
    print("Looking for image at:")
    print(image_path)
    assert(os.path.exists(image_path))
    return image_path, timestamp



# ---------------------------------------------------------------------------
# Mask loading
# ---------------------------------------------------------------------------

def load_ar_mask(timestamp: datetime, mode: str = "both" ) -> np.ndarray:
    """Load AR mask for the given timestamp from .h5 file.
    Args:        timestamp (str | datetime): Timestamp in the format YYYYMMDD_HHMM or a datetime object, e.g. 20120319_2300
    Returns:        tuple: (intersection, union_with_intersect) AR masks as numpy arrays, if mode is "both". 
                            Otherwise returns the specified mask and None for the other.
    Note: The .h5 file is expected to contain datasets named 'intersection' and 'union_with_intersect'. The function will load the specified mask(s) based on the mode argument.
    """
    base_dir = AR_MASK_BASE
    

    year = timestamp.strftime("%Y")
    month = timestamp.strftime("%m")
    filename = timestamp.strftime("%Y%m%d_%H00.h5")  # Hourly files, .h5 extension
    filepath = os.path.join(base_dir, year, month, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"AR mask file not found: {filepath}")
    print(f"Loading AR mask from: {filepath}")
    try:
        with h5py.File(filepath, "r") as f:
            for (key, value) in f.items():
                print(f"Dataset in AR mask file: {key}, shape: {value.shape}, dtype: {value.dtype}")
            # Assume mask is stored under 'mask' dataset; adjust if needed
            intersection_mask, union_mask = None, None
            if mode == "intersection" or mode == "both":
                intersection_mask = f["intersection"][:]
            if mode == "union" or mode == "both":
                union_mask = f["union_with_intersect"][:]
            else:
                raise ValueError(f"Unknown mode: {mode}")

        
        return intersection_mask, union_mask
    except Exception as e:
        print(f"Error loading AR mask: {e}")
        return None
    


def mirror_px_across_center(px_x, px_y, center_px_x, center_px_y):
    mirrored_x = -(px_x - center_px_x) + center_px_x
    mirrored_y = -(px_y - center_px_y) + center_px_y

    return mirrored_x, mirrored_y


def _parse_channel_wcs_meta(channel_attrs, channel_name: str = "") -> dict:
    """Return parsed WCS metadata from channel attrs without loading array data."""
    if channel_attrs is None:
        return {}

    for meta_key in ["meta_0", "meta_1"]:
        if meta_key not in channel_attrs:
            continue

        meta_val = channel_attrs[meta_key]
        if isinstance(meta_val, (bytes, np.bytes_)):
            try:
                meta_val = meta_val.decode("utf-8")
            except UnicodeDecodeError:
                print(f"Warning: Failed to decode WCS metadata from '{meta_key}' for channel '{channel_name}'.")
                continue

        if isinstance(meta_val, dict):
            return meta_val
        if isinstance(meta_val, str):
            try:
                parsed = json.loads(meta_val)
                if isinstance(parsed, dict):
                    #print(f"Successfully parsed WCS metadata from '{meta_key}' for channel '{channel_name}'.")
                    #print(f"Parsed WCS metadata keys: {list(parsed.keys())}")
                    return parsed
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse WCS metadata from '{meta_key}' for channel '{channel_name}'. Invalid JSON format.")
                continue
    return {}


def _meta_get_case_insensitive(meta: dict, key: str):
    """Get metadata value using case-insensitive key matching."""
    if key in meta:
        return meta[key]
    key_lower = key.lower()
    for existing_key, value in meta.items():
        if str(existing_key).lower() == key_lower:
            return value
    return None


def collect_crpix_for_nc_file(
    nc_path: Path,
    channels: list[str] | None = None,
) -> dict:
    """Collect CRPIX1/2 values for all channels from one .nc file using attrs only."""
    print(f"Collecting CRPIX values from {nc_path}...")
    channels = channels or ALL_CHANNELS
    row = {
        "timestamp": nc_path.stem,
        "filename": nc_path.name,
    }

    for channel in channels:
        row[f"{channel}_crpix1"] = "nan"
        row[f"{channel}_crpix2"] = "nan"

    with h5py.File(nc_path, "r") as ds:
        for channel in channels:
            if channel not in ds:
                continue

            channel_var = ds[channel]
            meta = _parse_channel_wcs_meta(channel_var.attrs, channel_name=channel)
            if not meta:
                print(f"Warning: No WCS metadata found for channel '{channel}' in {nc_path}. Skipping CRPIX extraction for this channel.")
                continue
            print(f"Extracted WCS metadata for channel '{channel}' in {nc_path}")
            print(f" crpix1: {meta.get('crpix1', 'N/A')}, crpix2: {meta.get('crpix2', 'N/A')}")
            #print(f" CRPIX1: {meta.get('CRPIX1', 'N/A')}, CRPIX2: {meta.get('CRPIX2', 'N/A')}")

            crpix1 = _meta_get_case_insensitive(meta, "crpix1")
            crpix2 = _meta_get_case_insensitive(meta, "crpix2")
            row[f"{channel}_crpix1"] = "nan" if crpix1 is None else crpix1
            row[f"{channel}_crpix2"] = "nan" if crpix2 is None else crpix2

    return row


def _collect_crpix_for_nc_file_worker(task: tuple[str, list[str]]) -> dict:
    """Worker wrapper for process-based metadata extraction."""
    nc_path_str, channels = task
    return collect_crpix_for_nc_file(Path(nc_path_str), channels=channels)


def write_monthly_crpix_csv(
    year: int,
    month: int,
    sdo_dir: str = SDO_BASE,
    channels: list[str] | None = None,
    output_name: str | None = None,
    workers: int = 1,
) -> Path:
    """Write one CSV row per .nc timestamp with CRPIX1/2 for all channels."""
    print(f"Collecting CRPIX values for year={year}, month={month:02d} in {sdo_dir}...")
    channels = channels or ALL_CHANNELS
    month_dir = Path(sdo_dir) / f"{year:04d}" / f"{month:02d}"
    if not month_dir.exists():
        raise FileNotFoundError(f"Month directory not found: {month_dir}")

    nc_files = sorted(month_dir.glob("*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No .nc files found in: {month_dir}")

    if output_name is None:
        output_name = f"crpix_summary_{year:04d}{month:02d}.csv"
    output_path = month_dir / output_name

    fieldnames = ["timestamp", "filename"]
    for channel in channels:
        fieldnames.append(f"{channel}_crpix1")
        fieldnames.append(f"{channel}_crpix2")

    rows = []
    if workers > 1:
        print(f"Using multiprocessing with {workers} workers...")
        tasks = [(str(nc_file), channels) for nc_file in nc_files]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for row in executor.map(_collect_crpix_for_nc_file_worker, tasks):
                rows.append(row)
    else:
        for nc_file in nc_files:
            rows.append(collect_crpix_for_nc_file(nc_file, channels=channels))

    df = pd.DataFrame(rows, columns=fieldnames)
    df.to_csv(output_path, index=False)

    return output_path