# dl TUM VI static imu file (~5.1GB) in range chunks, save small copy + chk md5
# out: time_s.npy (f64), imu_f32.npy (Nx7: gx gy gz ax ay az temp)
# data: Schubert et al. IROS 18, CC BY 4.0
import ast, hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests

URL = "https://cdn2.vision.in.tum.de/tumvi/imu_static/dataset-calib-imu-static2.npy"
MD5_EXPECTED = "a1c62269c620a77b7c4b902887a26f54"
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data", "tumvi_static"))
ROWS_PER_CHUNK = 1 << 20  # 64 MiB / req
NCOL = 8

def get_range(a, b, tries=6):
    for k in range(tries):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == b - a + 1:
                return r.content
            raise IOError(f"bad response {r.status_code} len={len(r.content)}")
        except Exception as e:
            print(f"  retry {k+1} for {a}-{b}: {e}", flush=True)
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"failed range {a}-{b}")

def main():
    os.makedirs(OUT, exist_ok=True)
    head = get_range(0, 255)
    assert head[:6] == b"\x93NUMPY"
    hlen = int.from_bytes(head[8:10], "little")
    off = 10 + hlen
    hdr = ast.literal_eval(head[10:off].decode("latin1"))
    n, ncol = hdr["shape"]
    assert hdr["descr"] == "<f8" and ncol == NCOL and not hdr["fortran_order"]
    print(f"rows={n:,} cols={ncol} offset={off}", flush=True)

    t_mm = np.lib.format.open_memmap(os.path.join(OUT, "time_s.npy"), mode="w+", dtype=np.float64, shape=(n,))
    x_mm = np.lib.format.open_memmap(os.path.join(OUT, "imu_f32.npy"), mode="w+", dtype=np.float32, shape=(n, 7))

    md5 = hashlib.md5()
    md5.update(head[:off])
    chunks = [(i, min(i + ROWS_PER_CHUNK, n)) for i in range(0, n, ROWS_PER_CHUNK)]

    def fetch(c):
        i, j = c
        return i, j, get_range(off + i * 64, off + j * 64 - 1)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, (i, j, raw) in enumerate(ex.map(fetch, chunks)):  # map keeps order, md5 needs it
            md5.update(raw)
            a = np.frombuffer(raw, dtype="<f8").reshape(-1, NCOL)
            t_mm[i:j] = a[:, 0]
            x_mm[i:j] = a[:, 1:].astype(np.float32)
            el = time.time() - t0
            print(f"chunk {k+1}/{len(chunks)}  {100 * j / n:5.1f}%  {el:.0f}s", flush=True)
    t_mm.flush(); x_mm.flush()
    digest = md5.hexdigest()
    ok = digest == MD5_EXPECTED
    meta = {"source_url": URL, "md5_original": digest, "md5_expected": MD5_EXPECTED, "md5_ok": ok,
            "rows": int(n), "columns_imu_f32": ["gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z", "temp_C"],
            "units": {"gyro": "rad/s", "acc": "m/s^2", "temp": "degC", "time": "s"},
            "license": "CC BY 4.0", "download_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("md5", digest, "ok" if ok else "MISMATCH", flush=True)

if __name__ == "__main__":
    main()
