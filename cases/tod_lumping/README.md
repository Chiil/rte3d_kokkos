# `tod_lumping/` — the air above the top of domain

How much does it cost to stop the resolved column at a top of domain (TOD) below the
top of the atmosphere, and what should be done with the air above it? One RCEMIP
column (256 layers of 273 m to 70 km), clear and with a liquid cloud below the TOD,
solved five ways:

| method | the air above the TOD |
|---|---|
| `ref` | the full column, layer by layer |
| `lumpN` | gas optics of the full column, summed into N layers, as the ray tracers lump it into their box's top cell |
| `naiveN` | N real layers of mass-weighted p, T, H2O and O3, through the gas optics |
| `inc` | left out: the column below the TOD with the downward fluxes per g-point from a clear-sky `ref` |

and, with the ray tracer, a box of all 256 layers against a box of the layers below
the TOD plus the lumped top cell. The module docstring of
[`tod_lumping.py`](tod_lumping.py) says exactly what each method does.

## How to run

```bash
cd /path/to/rte3d                                               # the repository root
export RTE3D_PYTHON_PATH=$PWD/build_cpu_dp/main_python
python cases/tod_lumping/tod_lumping.py --plot                  # ~4 min on 32 threads
python cases/tod_lumping/tod_lumping.py --no-rt                 # the 1D part alone, ~2 s
python cases/tod_lumping/tod_lumping.py --mu0 0.5 --nlump 1 --rt-nmus 4
python cases/tod_lumping/tod_lumping.py --mu0 0.5 --nlump 1 --rt-lump-angles 4
```

`--tod` moves the TOD (m), `--mu0`, `--tsi` and `--nlump` set the 1D runs, and
`--rt-*` the ray tracer: `--rt-nmus` is the number of angles of its longwave
plane-parallel solves, the lumped air among them, and `--rt-lump-angles` gives the
lumped air alone Gauss angles of its own (`n_lump_angles`). `--plot` writes
`tod_lumping_heating.png`, the heating-rate errors below the TOD. The input is read
from `rte-rrtmgp-cpp/`.

## What it shows (TOD at 3 km)

- `lump1` changes the surface fluxes by at most 0.8 W/m2 in the shortwave and not at
  all in the longwave, and the heating below the TOD by less than 0.002 K/day.
- `inc` is exact in a clear sky, but under a cloud the shortwave misses what the air
  above scatters back of the cloud's reflection: up to 8.6 W/m2 less diffuse flux at
  the surface.
- `naive1` is what would go wrong: the longwave downward flux at the TOD is 32 W/m2
  low and the top resolved layer cools 5.3 K/day too much.
- In the ray tracer the lumped box matches the full box within the noise in the
  shortwave. In the longwave, with the single diffusivity angle microhh uses, the
  lumped air sends down the single-angle flux, about 0.3 W/m2 less than the traced
  multi-angle one, which costs 1-1.6 W/m2 of absorption below the TOD. With
  `--rt-nmus 4` the difference is within the noise, and so it is with
  `--rt-lump-angles 4`, which costs far less: 1.03-1.07x the single-angle longwave
  tracer on a CPU and 1.10-1.23x on a GPU, against 1.17-1.95x for four angles
  everywhere (64 x 64 columns, boxes of 12 and 64 layers).

`tod_lumping_output.txt`, `tod_lumping_output_rt_nmus4.txt` and
`tod_lumping_output_rt_lump4.txt` are the outputs of the commands above.
