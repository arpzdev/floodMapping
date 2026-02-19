import sys
import numpy as np
import rasterio

from utils import load_config, ensure_dir, SolverCfg, save_json

def gradient_centered(A, dx, dy):
    dAdx = np.zeros_like(A, dtype=float)
    dAdy = np.zeros_like(A, dtype=float)
    dAdx[:, 1:-1] = (A[:, 2:] - A[:, :-2]) / (2.0 * dx)
    dAdy[1:-1, :] = (A[2:, :] - A[:-2, :]) / (2.0 * dy)
    dAdx[:, 0] = dAdx[:, 1]
    dAdx[:, -1] = dAdx[:, -2]
    dAdy[0, :] = dAdy[1, :]
    dAdy[-1, :] = dAdy[-2, :]
    return dAdx, dAdy

def compute_dt_cfl(h, u, v, dx, dy, cfg: SolverCfg):
    h_eff = np.maximum(h, cfg.hmin)
    c = np.sqrt(cfg.g * h_eff)
    sx = np.maximum(np.abs(u) + c, 1e-6)
    sy = np.maximum(np.abs(v) + c, 1e-6)
    dt = cfg.cfl * min(dx / np.nanmax(sx), dy / np.nanmax(sy))
    return float(np.clip(dt, cfg.dt_min, cfg.dt_max))

def step(h, u, v, z, R_mps, dx, dy, dt, cfg: SolverCfg):
    # clamp velocities for safety
    u = np.clip(u, -cfg.vmax, cfg.vmax)
    v = np.clip(v, -cfg.vmax, cfg.vmax)

    infil_mps = (cfg.infil_mm_hr / 1000.0) / 3600.0
    S = max(R_mps - infil_mps, 0.0)  # simple loss model

    hu = h * u
    hv = h * v

    dhu_dx, _ = gradient_centered(hu, dx, dy)
    _, dhv_dy = gradient_centered(hv, dx, dy)

    dhdt = -(dhu_dx + dhv_dy) + S
    h_new = np.maximum(h + dt * dhdt, 0.0)

    dzdx, dzdy = gradient_centered(z, dx, dy)

    speed = np.sqrt(u*u + v*v) + 1e-12
    h_eff = np.maximum(h_new, cfg.hmin)
    friction = cfg.g * (cfg.manning_n ** 2) * speed / (h_eff ** (4.0/3.0))

    u_new = u + dt * (-cfg.g * dzdx - friction * u)
    v_new = v + dt * (-cfg.g * dzdy - friction * v)

    dry = h_new < cfg.hmin
    u_new[dry] = 0.0
    v_new[dry] = 0.0

    return h_new, u_new, v_new

def write_tif(path, arr, profile, nodata=-9999.0):
    prof = profile.copy()
    prof.update(dtype="float32", count=1, nodata=nodata, compress="lzw")
    out = arr.astype(np.float32)
    out = np.where(np.isfinite(out), out, nodata).astype(np.float32)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(out, 1)

def main(cfg_path: str):
    cfg = load_config(cfg_path)
    outdir = cfg["output_dir"]
    ensure_dir(outdir)

    dem_path = f"{outdir}/dem_utm.tif" if cfg.get("force_reproject_to_utm", True) else cfg["dem_path"]
    rain_path = f"{outdir}/rainfall_hourly.json"

    rain = load_config(rain_path)
    precip_mm_hr = np.array(rain["precip_mm_hr"], dtype=float)  # mm/hr
    R_series = (precip_mm_hr / 1000.0) / 3600.0                 # m/s

    s = cfg["solver"]
    scfg = SolverCfg(
        manning_n=float(s["manning_n"]),
        infil_mm_hr=float(s["infiltration_capacity_mm_hr"]),
        cfl=float(s["cfl"]),
        hmin=float(s["hmin"]),
        dt_min=float(s["dt_min"]),
        dt_max=float(s["dt_max"]),
        vmax=float(s["max_velocity"]),
    )

    with rasterio.open(dem_path) as ds:
        z = ds.read(1).astype(float)
        profile = ds.profile
        transform = ds.transform
        nodata = ds.nodata

    if nodata is not None:
        z = np.where(z == nodata, np.nan, z)

    # Fill NaNs with median
    if np.any(~np.isfinite(z)):
        med = float(np.nanmedian(z))
        z = np.where(np.isfinite(z), z, med)

    dx = transform.a
    dy = -transform.e
    if dx <= 0 or dy <= 0:
        raise ValueError("Bad pixel size; DEM transform unexpected.")

    ny, nx = z.shape
    h = np.zeros((ny, nx), dtype=float)
    u = np.zeros((ny, nx), dtype=float)
    v = np.zeros((ny, nx), dtype=float)

    seconds_per_hour = 3600.0
    hmax = np.zeros_like(h)

    write_hourly = bool(cfg.get("write_hourly_tifs", True))

    for hour in range(24):
        R = float(R_series[hour])
        t = 0.0
        steps = 0
        while t < seconds_per_hour:
            dt = compute_dt_cfl(h, u, v, dx, dy, scfg)
            if t + dt > seconds_per_hour:
                dt = seconds_per_hour - t
            h, u, v = step(h, u, v, z, R, dx, dy, dt, scfg)
            t += dt
            steps += 1

        hmax = np.maximum(hmax, h)

        print(f"[hour {hour:02d}] rain={precip_mm_hr[hour]:.2f} mm/hr  steps={steps}  max_depth={np.max(h):.4f} m")

        if write_hourly:
            write_tif(f"{outdir}/depth_hour_{hour:02d}.tif", h, profile)

    write_tif(f"{outdir}/max_depth.tif", hmax, profile)

    save_json(f"{outdir}/simulation_summary.json", {
        "dem_used": dem_path,
        "date": cfg["date"],
        "dx": dx, "dy": dy,
        "shape": [ny, nx],
        "solver": {
            "manning_n": scfg.manning_n,
            "infiltration_capacity_mm_hr": scfg.infil_mm_hr,
            "cfl": scfg.cfl,
            "hmin": scfg.hmin,
            "dt_min": scfg.dt_min,
            "dt_max": scfg.dt_max,
            "max_velocity": scfg.vmax
        },
        "outputs": {
            "max_depth_tif": "max_depth.tif",
            "hourly_depth_tifs": write_hourly
        }
    })

    print("Saved outputs to:", outdir)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/simulate.py config.json")
    main(sys.argv[1])
