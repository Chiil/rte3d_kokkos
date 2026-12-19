#!/usr/bin/env python
"""Draw the backward tracer's pictures of the LES cloud field.

    python cases/run_case.py cases/les_cloudfield/les_cloudfield_backward
    python cases/les_cloudfield/plot_backward.py [-o stem]

Reads les_cloudfield_backward_output.nc and draws what its camera saw, side by side:

    <stem>.png   the longwave image as a thermal camera would show it, and the
                 shortwave image in true colour

The thermal image is the longwave radiance shown as the temperature of the black
body that would send it. With camera-window set, as les_cloudfield_backward.toml sets
it to 8 to 14 micron, the run traces only the bands in that window, as a thermal camera
looks through it, and the temperature is that of the Planck function integrated over
those bands; the surface and the cloud bases then show through the air. Without it the
image is summed over the whole spectrum, (pi L/sigma)^(1/4), which mixes in the air in
between and has far less contrast. The colour scale is stretched to the image's own
range either way.

The true colour image converts the CIE X, Y and Z of the run to sRGB. Sunlit cloud
beside clear sky spans more brightness than a picture can show, so the image is
tone-mapped as a camera or the eye would do it: exposed for the median brightness, with
the bright parts compressed under white so that the dim ones keep their colour. The
clear sky then comes out the blue it is: its chromaticity is that of Rayleigh
scattering, about (0.24, 0.24).

A rectangular camera's image is a picture as it is, its first row at the bottom. A
fisheye's columns are the zenith angle off the camera's axis and its rows the azimuth,
so it is drawn in polar coordinates, the axis at the centre.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import require_plotting  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.join(HERE, 'les_cloudfield_backward')

SIGMA = 5.670374419e-8   # Stefan-Boltzmann constant [W/m2/K4]

# CIE XYZ to linear sRGB, for the D65 white point.
XYZ_TO_SRGB = np.array([[ 3.2406, -1.5372, -0.4986],
                        [-0.9689,  1.8758,  0.0415],
                        [ 0.0557, -0.2040,  1.0570]])


def band_radiance(t, wavenumbers, n=400):
    """A black body's radiance between two wavenumbers [cm-1] at temperatures t
    [W/m2/sr]."""
    h, c, k_b = 6.62607015e-34, 299792458.0, 1.380649e-23
    lo, hi = wavenumbers
    nu = 100.0*(lo + (np.arange(n) + 0.5)*(hi - lo)/n)        # [1/m]
    t = np.asarray(t, dtype=np.float64)[..., None]
    planck = 2.0*h*c*c*nu**3/np.expm1(h*c*nu/(k_b*t))       # [W/m2/sr per 1/m]
    return planck.sum(axis=-1)*100.0*(hi - lo)/n


def brightness_temperature(radiance, wavenumbers=None):
    """The temperature of the black body that sends this radiance [K]: over the whole
    spectrum, (pi L/sigma)^(1/4), or between two wavenumbers [cm-1], by inverting the
    Planck function integrated over them."""
    radiance = np.asarray(radiance, dtype=np.float64)
    if wavenumbers is None:
        return (np.pi*radiance/SIGMA)**0.25

    t = np.arange(100.0, 400.0, 0.01)
    return np.interp(radiance, band_radiance(t, wavenumbers), t)


def true_colour(xyz, key=0.25):
    """sRGB in [0, 1], (cam_y, cam_x, 3), from X, Y and Z, (3, cam_y, cam_x).

    A scene with cloud lit by the sun beside clear sky spans more brightness than a
    picture can, so it is tone-mapped as a camera or the eye would: exposed so that
    the median luminance Y comes out at key, then compressed by L/(1 + L) (Reinhard et
    al. 2002), which leaves the dim parts as they are and brings the bright ones in
    under white, and only then given the sRGB gamma. The compression scales the three
    channels of a pixel alike, so it keeps the pixel's colour. Colours outside the
    sRGB gamut are clipped.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    lum = xyz[1]

    median = np.median(lum[lum > 0.0]) if np.any(lum > 0.0) else 1.0
    exposed = lum*key/median
    scale = np.divide(exposed/(1.0 + exposed), lum, out=np.zeros_like(lum), where=lum > 0.0)

    rgb = np.einsum('ij,jyx->yxi', XYZ_TO_SRGB, xyz*scale)
    rgb = np.clip(rgb, 0.0, 1.0)

    return np.where(rgb <= 0.0031308, 12.92*rgb, 1.055*rgb**(1.0/2.4) - 0.055)


def is_fisheye(d):
    return d.attrs.get('camera_type') == 'fisheye'


def make_axes(plt, fig, n, fisheye):
    return [fig.add_subplot(1, 2, i + 1, projection='polar' if fisheye else None)
            for i in range(n)]


def show(ax, image, fisheye, fov, **kwargs):
    """Draw an image, (cam_y, cam_x) or (cam_y, cam_x, 3), as the camera saw it."""
    if not fisheye:
        ax.imshow(image, origin='lower', interpolation='nearest', **kwargs)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax.images[-1]

    # Rows are the azimuth all the way round, columns the zenith angle off the axis.
    ny, nx = image.shape[:2]
    azimuth = np.linspace(0.0, 2.0*np.pi, ny + 1)
    zenith = np.linspace(0.0, 0.5*fov, nx + 1)

    if image.ndim == 3:
        # pcolormesh takes one colour per cell through its facecolors.
        mesh = ax.pcolormesh(azimuth, zenith, np.zeros((nx, ny)), shading='flat')
        mesh.set_facecolor(np.swapaxes(image, 0, 1).reshape(-1, 3))
        mesh.set_array(None)
    else:
        mesh = ax.pcolormesh(azimuth, zenith, image.T, shading='flat', **kwargs)

    ax.set_ylim(0.0, 0.5*fov)
    ax.set_yticks([r for r in (30, 60, 90, 120, 150, 180) if r < 0.5*fov])
    ax.set_yticklabels([])
    ax.set_xticks([])
    ax.grid(color='white', alpha=0.3, linewidth=0.5)
    return mesh


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-o', '--output', default=os.path.join(HERE, 'les_backward'),
                   help='stem of the figure (default: %(default)s)')
    p.add_argument('-i', '--input', default=CASE + '_output.nc',
                   help='the backward run\'s output (default: %(default)s)')
    args = p.parse_args()

    import xarray as xr

    if not os.path.exists(args.input):
        raise SystemExit(
            f'{args.input} is not there. Run the case first:\n'
            f'    python cases/run_case.py {CASE}')

    d = xr.open_dataset(args.input)
    missing = [name for name in ('lw_radiance', 'xyz') if name not in d]
    if missing:
        raise SystemExit(
            f'{args.input} has no {", ".join(missing)}: camera in the longwave and '
            'camera-xyz in the shortwave have to be on, as they are in '
            'les_cloudfield_backward.toml.')

    require_plotting()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fisheye = is_fisheye(d)
    fov = float(d.attrs.get('camera_fov', 180.0))

    wavenumbers = d.attrs.get('camera_lw_wavenumbers')
    if wavenumbers is not None:
        wavenumbers = tuple(float(w) for w in np.atleast_1d(wavenumbers))
        spectrum = f'{1e4/wavenumbers[1]:.1f} to {1e4/wavenumbers[0]:.1f} micron'
    else:
        spectrum = 'whole spectrum'

    t_b = brightness_temperature(d['lw_radiance'], wavenumbers)
    rgb = true_colour(d['xyz'])

    fig = plt.figure(figsize=(12.5, 5.6))
    ax_lw, ax_sw = make_axes(plt, fig, 2, fisheye)

    lo, hi = np.percentile(t_b, [1.0, 99.0])
    mesh = show(ax_lw, t_b, fisheye, fov, cmap='inferno', vmin=lo, vmax=hi)
    fig.colorbar(mesh, ax=ax_lw, fraction=0.046, pad=0.04,
                 label=f'brightness temperature, {spectrum} (K)')
    ax_lw.set_title('Thermal')

    show(ax_sw, rgb, fisheye, fov)
    ax_sw.set_title('True colour')

    camera = d.attrs.get('camera_type', 'camera')
    ny, nx = d['lw_radiance'].shape
    fig.suptitle(f'LES cumulus field from the backward tracer, {camera}, '
                 f'{nx} x {ny} pixels')
    fig.tight_layout()

    path = f'{args.output}.png'
    fig.savefig(path, dpi=140, bbox_inches='tight')
    print(f'wrote {path}')
    print(f'brightness temperature {t_b.min():.1f} to {t_b.max():.1f} K, '
          f'mean {t_b.mean():.1f} K')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
