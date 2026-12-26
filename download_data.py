"""Download CAISO OASIS DAM NP15 hourly LMPs, with cached validated chunks."""

import datetime as dt, io, pathlib, time, zipfile
import pandas as pd, requests

ROOT = pathlib.Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
RAW.mkdir(parents=True, exist_ok=True)
start = dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)
end = dt.datetime(2026, 10, 1, tzinfo=dt.timezone.utc)
frames = []
cur = start
while cur < end:
    nxt = min(cur + dt.timedelta(days=30), end)
    p = RAW / f"{cur:%Y%m%d}_{nxt:%Y%m%d}.zip"

    def parse(content):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise ValueError(
                    z.read(z.namelist()[0])[:1000].decode(errors="replace")
                )
            df = pd.read_csv(z.open(names[0]))
            df = df[df.LMP_TYPE.eq("LMP")]
            if df.empty:
                raise ValueError("No LMP records")
            return df[["INTERVALSTARTTIME_GMT", "MW"]]

    if p.exists():
        df = parse(p.read_bytes())
    else:
        params = dict(
            queryname="PRC_LMP",
            startdatetime=cur.strftime("%Y%m%dT%H:%M-0000"),
            enddatetime=nxt.strftime("%Y%m%dT%H:%M-0000"),
            version=12,
            market_run_id="DAM",
            node="TH_NP15_GEN-APND",
            resultformat=6,
        )
        for attempt in range(5):
            try:
                r = requests.get(
                    "https://oasis.caiso.com/oasisapi/SingleZip",
                    params=params,
                    timeout=90,
                )
                r.raise_for_status()
                df = parse(r.content)
                p.write_bytes(r.content)
                break
            except Exception as e:
                print("retry", cur, e, flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed chunk {cur}")
        time.sleep(4)
    frames.append(df)
    print(cur.date(), len(df), flush=True)
    cur = nxt
x = pd.concat(frames)
x.columns = ["utc_time", "price_mwh"]
x["utc_time"] = pd.to_datetime(x.utc_time, utc=True)
x = x.sort_values("utc_time")
if x.utc_time.duplicated().any():
    if (x.groupby("utc_time").price_mwh.nunique() > 1).any():
        raise ValueError("Conflicting duplicate timestamps")
    x = x.drop_duplicates("utc_time")
x = x[(x.utc_time >= start) & (x.utc_time < end)]
x.to_csv(ROOT / "data/np15.csv", index=False)
print(
    "Saved",
    len(x),
    "missing hours",
    len(pd.date_range(start, end, freq="h", inclusive="left").difference(x.utc_time)),
    flush=True,
)
