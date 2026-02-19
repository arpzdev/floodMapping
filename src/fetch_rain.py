import sys
import numpy as np
import requests

import rasterio
from pyproj import CRS, Transformer

from utils import load_config, ensure_dir, save_json

def raster_center_latlon(dem_path: str):
    with rasterio.open(dem_path) as ds:
        b = ds.bounds
        cx = (b.left + b.right) / 2.0
        cy = (b.bottom + b.top) / 2.0
        if ds.crs is None:
            raise ValueError("DEM has no CRS.")
        crs = CRS.from_user_input(ds.crs)
        if crs.is_geographic:
            lon, lat = cx, cy
        else:
            tf = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True)
            lon, lat = tf.transform(cx, cy)
    return float(lat), float(lon)

def fetch_open_meteo_hourly_precip(lat, lon, date, timezone):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": date,
        "end_date": date,
        "hourly": "precipitation",
        "timezone": timezone
    }
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    precip = np.array(data["hourly"]["precipitation"], dtype=float)  # mm/hr
    times = data["hourly"]["time"]
    # keep exactly 24
    precip = precip[:24] if precip.size >= 24 else np.pad(precip, (0, 24 - precip.size))
    times = times[:24] if len(times) >= 24 else times + [""] * (24 - len(times))
    return precip, times

def main(cfg_path: str):
    cfg = load_config(cfg_path)
    outdir = cfg["output_dir"]
    ensure_dir(outdir)

    dem_path = cfg["dem_path"]
    lat = cfg.get("rain_point_lat")
    lon = cfg.get("rain_point_lon")
    if lat is None or lon is None:
        lat, lon = raster_center_latlon(dem_path)

    date = cfg["date"]
    tz = cfg.get("timezone", "Asia/Kathmandu")

    precip_mm_hr, times = fetch_open_meteo_hourly_precip(lat, lon, date, tz)

    save_json(f"{outdir}/rainfall_hourly.json", {
        "source": "Open-Meteo Historical Weather API",
        "lat": lat,
        "lon": lon,
        "date": date,
        "timezone": tz,
        "times": times,
        "precip_mm_hr": precip_mm_hr.tolist()
    })

    print("Saved:", f"{outdir}/rainfall_hourly.json")
    print("Rain point:", lat, lon)
    print("Example precip (mm/hr):", precip_mm_hr[:6])

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/fetch_rain.py config.json")
    main(sys.argv[1])
