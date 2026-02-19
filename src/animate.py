import sys
import os
import glob
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from utils import load_config, ensure_dir

def read_tif(path):
    with rasterio.open(path) as ds:
        a = ds.read(1).astype(np.float32)
        nd = ds.nodata
        if nd is not None:
            a = np.where(a == nd, np.nan, a)
    return a

def normalize_bg(dem):
    vmin = np.nanpercentile(dem, 2)
    vmax = np.nanpercentile(dem, 98)
    x = (dem - vmin) / (vmax - vmin + 1e-12)
    return np.clip(x, 0, 1)

def main(cfg_path: str):
    cfg = load_config(cfg_path)
    outdir = cfg["output_dir"]
    ensure_dir(outdir)

    dem_path = f"{outdir}/dem_utm.tif" if os.path.exists(f"{outdir}/dem_utm.tif") else cfg["dem_path"]
    dem = read_tif(dem_path)
    bg = normalize_bg(dem)

    depth_files = sorted(glob.glob(f"{outdir}/depth_hour_*.tif"))
    if not depth_files:
        raise FileNotFoundError("No depth_hour_*.tif found. Enable write_hourly_tifs in config.json and rerun.")

    fps = int(cfg.get("animation_fps", 4))
    write_pngs = bool(cfg.get("write_png_frames", True))

    # pick robust water scale max
    water_max = cfg.get("water_color_scale_max_m")
    if water_max is None:
        mx = [float(np.nanmax(read_tif(f))) for f in depth_files]
        water_max = float(np.nanpercentile(mx, 95))
        if water_max <= 0:
            water_max = 0.1

    frames = []
    running_max = None

    for idx, f in enumerate(depth_files):
        h = read_tif(f)
        hour = idx

        # Optional: make it look like “flood is growing” by showing cumulative max
        if running_max is None:
            running_max = np.nan_to_num(h, nan=0.0)
        else:
            running_max = np.maximum(running_max, np.nan_to_num(h, nan=0.0))

        # show cumulative max so it visually "floods" over time
        h_show = np.where(running_max > 0.001, running_max, np.nan)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(bg, origin="upper", cmap="gray")

        im = ax.imshow(
            h_show,
            origin="upper",
            cmap="Blues",
            vmin=0.0,
            vmax=water_max,
            alpha=0.70
        )

        ax.set_title(f"Balkumari Flood Simulation — {cfg['date']} — Hour {hour:02d}")
        ax.set_axis_off()
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Water depth (m)")

        fig.tight_layout()

        if write_pngs:
            png_path = f"{outdir}/frame_{hour:02d}.png"
            fig.savefig(png_path, dpi=150)

        fig.canvas.draw()

# Backend-safe capture (works with TkAgg, QtAgg, etc.)
    rgba = np.asarray(fig.canvas.buffer_rgba())  # shape (H, W, 4)
    rgb = rgba[:, :, :3].copy()                  # drop alpha
    frames.append(rgb)

    plt.close(fig)


    gif_path = f"{outdir}/flood_animation.gif"
    imageio.mimsave(gif_path, frames, fps=fps)
    print("Wrote:", gif_path)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/animate.py config.json")
    main(sys.argv[1])
