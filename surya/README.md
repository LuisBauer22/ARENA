# `surya/` — utilities from the Surya foundation model

This package contains helper functions taken from
[Surya](https://github.com/NASA-IMPACT/Surya), the heliophysics foundation model
by NASA-IMPACT and IBM, which is released under the Apache License 2.0
(copy in [`LICENSE`](LICENSE)).

| File | Origin |
|------|--------|
| `utils/distributed.py` | Surya `surya/utils/distributed.py`, modified |
| `utils/log.py` | Surya `surya/utils/log.py`, modified |
| `utils/misc.py` | Surya `surya/utils/misc.py`, modified |
| `utils/visualization_utils.py` | written for this project (SDO channel colormaps, plotting) |
| `utils/sdo_metadata_keys.py` | written for this project (notes on SDO NetCDF metadata) |

The full-disk images used by the `full_disk` pipeline are hourly SDO data in the Surya
NetCDF format (`Surya_full_data_hourly`) and a downsampled copy of it (`Surya_low_res_data_v2`).

If you use this code, please also cite Surya:

```bibtex
@article{roy2025surya,
  title={Surya: Foundation Model for Heliophysics},
  author={Roy, Sujit and Schmude, Johannes and Lal, Rohit and Gaur, Vishal and Freitag, Marcus and Kuehnert, Julian and van Kessel, Theodore and Hegde, Dinesha V and Mu{\~n}oz-Jaramillo, Andr{\'e}s and Jakubik, Johannes and others},
  journal={arXiv preprint arXiv:2508.14112},
  year={2025}
}
```
