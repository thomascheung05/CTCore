import re                                       
from pathlib import Path
import numpy as np
import pandas as pd                            
import matplotlib.pyplot as plt
import pydicom

def load_scan(folder: Path):
    slices = [pydicom.dcmread(f) for f in folder.glob("*.dcm") if not f.name.startswith("._")]

    slices.sort(key=lambda ds: int(ds.InstanceNumber))

    volume = np.stack([ds.pixel_array.astype(np.float32) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
                       for ds in slices])

    row_mm, col_mm = (float(x) for x in slices[0].PixelSpacing)
    return volume, row_mm, col_mm


def find_strip(img, col_mm, core_threhold_hu, strip_width_mm):
    # the number of pixels in each colum giving us img height in pixels
    # img.shape[0] gives us the number of rows img.shape[1] gives number of colums
    n_rows = img.shape[0]
    # gives us the median pixel value for every column 
    # img[n_rows // 4: 3 * n_rows // 4] subsets the image to get the middle 50% then axis = 0 tell it to take the median of the columns
    col_median = np.median(img[n_rows // 4: 3 * n_rows // 4], axis=0)

    # only take columsn whose median is > threhold
    core_cols = np.where(col_median > core_threhold_hu)[0]
    # find the column in the centre
    centre = (core_cols.min() + core_cols.max()) / 2      

    # convert mm to pixels
    width_px = max(1, round(strip_width_mm / col_mm))
    # find the first column that is apart of our middel strip 
    first = int(round(centre - width_px / 2))
    return first, first + width_px


def find_core(volume, middle_slice, slices_to_average, core_threhold_hu, strip_width_mm, col_mm):
    # how many slices (images) are apart of the ct scan    
    n_slices = volume.shape[0]


    # the middle slice we are going to use
    if middle_slice != None:
        slice_no = middle_slice
    else:
        slice_no = n_slices // 2
    # the slices on each side of the middle slice
    each_side = slices_to_average
    first_s = max(0, slice_no - each_side)
    last_s = min(n_slices - 1, slice_no + each_side)    
    block = volume[first_s:last_s + 1]

    # average all the pixels in all the used slices into 1 image
    img = block.mean(axis=0)

    # running find_strip() function on the combined averaged image to get the first and last column of the strip
    c0, c1 = find_strip(img, col_mm, core_threhold_hu, strip_width_mm)
    # subsets the combined average image to only have the strip,# all slices all rows only the strips columns
    strip = block[:, :, c0:c1] 

    # get the means/sd of all the rows in the middle strip, axis=(0, 2) give use row values
    row_mean = strip.mean(axis=(0, 2))
    row_sd = strip.std(axis=(0, 2))           

    # only keep rows that are above threshold to get only rows on the core 
    core_rows = np.where(row_mean > core_threhold_hu)[0]
    return dict(first_s=first_s, last_s=last_s, img=img, block=block, c0=c0, c1=c1,
                row_mean=row_mean, row_sd=row_sd,
                raw_top=int(core_rows.min()), raw_bottom=int(core_rows.max()))

def core_info(ct_stack_path,
                strip_width_mm = 5.0, 
                core_threhold_hu = -500, 
                slices_to_average = 2, 
                middle_slice = None,
                trim_top_cm = 0.0, 
                trim_bot_cm = 0.0,
            ):
    ROOT = Path(__file__).resolve().parent   # the folder this script is in
    
    if ct_stack_path is None:
        raise ValueError("You must provide a CT data path")
    ct_stack_path = Path(ct_stack_path)
    if not ct_stack_path.is_dir():
        raise FileNotFoundError(f"The CT data path does not exist or is not a folder: {ct_stack_path}")

    # load the data 
    volume, row_mm, col_mm = load_scan(ct_stack_path)

    # runs the above fusnction to get all the stats on the strip in the core 
    core = find_core(volume, middle_slice, slices_to_average, core_threhold_hu, strip_width_mm, col_mm)

    d_top_to_topdetectedcore = core["raw_top"] * row_mm / 10
    d_top_to_botdetectedcore = core["raw_bottom"] * row_mm / 10
    d_bot_to_botdetectedcore = (volume.shape[1] - 1 - core["raw_bottom"]) * row_mm / 10
    length_detectedcore = (core["raw_bottom"] - core["raw_top"] + 1) * row_mm / 10

    index_trimmed_top_row = core["raw_top"] + round(trim_top_cm * 10 / row_mm)
    index_trimmed_bot_row = core["raw_bottom"] - round(trim_bot_cm * 10 / row_mm)
    d_top_to_toptrimmed = index_trimmed_top_row * row_mm / 10
    d_top_to_bottrimmed = index_trimmed_bot_row * row_mm / 10
    d_bot_to_bottrimmed = (volume.shape[1] - 1 - index_trimmed_bot_row) * row_mm / 10
    length_trimmed = (index_trimmed_bot_row - index_trimmed_top_row + 1) * row_mm / 10
    return {
        "d_top_to_topdetectedcore": d_top_to_topdetectedcore,
        "d_bot_to_botdetectedcore": d_bot_to_botdetectedcore,
        "length_detectedcore": length_detectedcore,
        "d_top_to_toptrimmed": d_top_to_toptrimmed,
        "d_bot_to_bottrimmed": d_bot_to_bottrimmed,
        "length_trimmed": length_trimmed,
    }


def ct_analysis(ct_stack_path,
                site_name = "Site", 
                strip_width_mm = 5.0, 
                core_threhold_hu = -500, 
                slices_to_average = 2, 
                middle_slice = None, 
                trim_top_cm = 0.0, 
                trim_bot_cm = 0.0,
                make_core_figure = False,
    ):

    ROOT = Path(__file__).resolve().parent   # the folder this script is in
    
    if ct_stack_path is None:
        raise ValueError("You must provide a CT data path")
    ct_stack_path = Path(ct_stack_path)
    if not ct_stack_path.is_dir():
        raise FileNotFoundError(f"The CT data path does not exist or is not a folder: {ct_stack_path}")

    # load the data 
    volume, row_mm, col_mm = load_scan(ct_stack_path)

    # runs the above fusnction to get all the stats on the strip in the core 
    core = find_core(volume, middle_slice, slices_to_average, core_threhold_hu, strip_width_mm, col_mm)
    first_s, last_s, img = core["first_s"], core["last_s"], core["img"]
    c0, c1, row_mean, row_sd = core["c0"], core["c1"], core["row_mean"], core["row_sd"]

    # trimming the image to only keeping rows that are below/above the foam on the ends
    trim_top = round(trim_top_cm * 10 / row_mm)
    trim_bottom = round(trim_bot_cm * 10 / row_mm)
    top = core["raw_top"] + trim_top
    bottom = core["raw_bottom"] - trim_bottom
    # contains the stats for all the rows in the core
    rows = np.arange(top, bottom + 1)        

    # putting data in dataframe 
    table = pd.DataFrame({
        "image_row": rows,                             
        "depth_mm": (rows - top) * row_mm,              
        "depth_cm": (rows - top) * row_mm / 10,
        "mean_hu": row_mean[rows],                      
        "sd_hu": row_sd[rows],                           
    })
    table.to_csv(ROOT / f"{site_name}_profile.csv", index=False, float_format="%.3f")

    if make_core_figure:
        # making and saving the figure, the image is an average of the 5 images we used which is why it looks so smooth 
        length_cm = (bottom - top + 1) * row_mm / 10
        n_cols = img.shape[1]                       # image width in pixels
        # makes a blank plot the size of the core, wide and short
        fig, ax = plt.subplots(figsize=(12, 2.4))   
        # img[top:bottom + 1] crops the ct image to be only the core (we kept all columns (non core columns removed earlier) and we did not keep the foam)
        # in grey scale, vmin=-1000, vmax=1500 -> −1000 HU (air) is black, 1500 HU is whit
        # aspect="auto" stetches image 
        # extent= for labelling axis 
        ax.imshow(img[top:bottom + 1].T, cmap="gray", vmin=-1000, vmax=1500, aspect="auto",
                extent=[0, length_cm, n_cols * col_mm, 0])
        # put in the strip shaded in red on the image
        ax.axhspan(c0 * col_mm, c1 * col_mm, color="red", alpha=0.3)     # the strip now horizontal
        # zoom image and create labels
        ax.set_ylim(c1 * col_mm + 15, c0 * col_mm - 15)
        ax.set_xlabel("depth (cm)")
        ax.set_ylabel("across (mm)")
        ax.set_title(f"{site_name}, slices {first_s}-{last_s} (averaged), strip {strip_width_mm} mm", fontsize=9)
        # adjust margins and save the figure     
        fig.tight_layout()
        fig.savefig(ROOT / f"{site_name}_strip_wide.png", dpi=300)
        plt.close(fig)

    trimmed = (f", trimmed {trim_top * row_mm / 10:.1f} cm top / {trim_bottom * row_mm / 10:.1f} cm bottom"
               if trim_top or trim_bottom else "")
    print(f"{site_name}: slices {first_s}-{last_s}, strip columns {c0}-{c1 - 1}, core rows {top}-{bottom} "
          f"({(bottom - top + 1) * row_mm / 10:.1f} cm{trimmed}) -> {ROOT}")


if __name__ == "__main__":
    # ct_analysis(
    #             # THE PATH TO THE FOLDER CONTAINING THE .TIFF CT FILES
    #             "/home/tom/c/orb/ct/data/halfmoon/HALFMOONB_D0_D45s_COR",
    #             # THE NAME OF THE SITE FOR NAMING OUTPUTS 
    #             site_name = "Half Moon", 
    #             # HOW LARGE SHOULD THE CENTERED STRIP WE ARE ANALYZING BE
    #             strip_width_mm = 5.0, 
    #             # THE MINIMUM HU VALUE FOR A PIXEL TO BE CONSIDERED NOT VOID 
    #             core_threhold_hu = -500, 
    #             # HOW MANY SLICES SHOULD WE AVERAGE, THIS NUMBER IS HOW MANY SLICES TO THE RIGHT AND LEFT OF THE CENTRE SO AMOUNT OF SLICES USED = n + 1 
    #             slices_to_average = 2, 
    #             # WHAT SLICE SHOULD BE THE MIDDLE SLICE, IF NONE THE MIDDLE SLICE IS THE MIDDLE OF TIFF OF THE CT SCAN
    #             
    #             # TRIM THE TOP AND BOTTOM OF THE IMAGE. DOES NOT INCLUDE VOID, MEANT TO TRIM FOAM/CASSING. If image starts at 0 cm, pixels are >-500 starting at 10 cm, but the core starts at 15 cm because we have 5 cm of foam, so trim top should = 5
    #             trim_top_cm = 0, 
    #             trim_bot_cm = 0,
    #             # SHOULD WE CREATE AND SAVE THE PIXEL AVERAGED IMAGE OF THE CORE
    #             make_core_figure = False, )

    # core_information = core_info("/home/tom/c/orb/ct/data/halfmoon/HALFMOONB_D0_D45s_COR",
    #                  strip_width_mm = 5.0,
    #                  core_threhold_hu = -500, 
    #                  slices_to_average = 2, 
    #                  middle_slice = None,
    #                  trim_top_cm = 3,
    #                  trim_bot_cm = 2.3)
    print("hellow world")
