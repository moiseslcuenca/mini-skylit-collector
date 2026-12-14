import os
import re
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import numpy as np
import pandas as pd
from scipy.stats import norm

NY_TZ = ZoneInfo("America/New_York")
TICKERS = ["SPX", "SPY", "QQQ", "NDX", "VIX"]
INDICES = {"SPX", "NDX", "RUT", "VIX", "DJX"}
YAHOO_CANDLE_SYMS = ["^GSPC", "ES=F", "SPY", "QQQ", "^NDX", "NQ=F", "^VIX"]

NYSE_HOLIDAYS = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03",
    "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
    "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26",
    "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06",
    "2027-11-25", "2027-12-24",
}

TURSO_URL_RAW = os.environ.get("TURSO_DATABASE_URL", "").strip()
TURSO_TOKEN = os.environ.get("TURSO_AUTH_TOKEN", "").strip()

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


class TursoHTTP:
    def __init__(self, db_url: str, token: str):
        if not db_url or not token:
            raise ValueError("Faltan TURSO_DATABASE_URL o TURSO_AUTH_TOKEN.")
        http_url = db_url.replace("libsql://", "https://").rstrip("/")
        self.endpoint = f"{http_url}/v2/pipeline"
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _encode_arg(val):
        if val is None:
            return {"type": "null"}
        if isinstance(val, bool):
            return {"type": "integer", "value": "1" if val else "0"}
        if isinstance(val, int):
            return {"type": "integer", "value": str(val)}
        if isinstance(val, float):
            if np.isnan(val) or np.isinf(val):
                return {"type": "null"}
            return {"type": "float", "value": float(val)}
        return {"type": "text", "value": str(val)}

    def execute_batch(self, statements):
        reqs = []
        for sql, args in statements:
            stmt = {"sql": sql}
            if args:
                stmt["args"] = [self._encode_arg(a) for a in args]
            reqs.append({"type": "execute", "stmt": stmt})
        reqs.append({"type": "close"})

        resp = requests.post(
            self.endpoint,
            headers=self.headers,
            json={"requests": reqs},
            timeout=20,
        )
        resp.raise_for_status()
        body = resp.json()
        out_rows = []
        for res in body.get("results", [])[:len(statements)]:
            if res.get("type") == "error":
                raise RuntimeError(f"Turso SQL error: {res.get('error')}")
            result = res.get("response", {}).get("result", {})
            cols = [c["name"] for c in result.get("cols", [])]
            rows = []
            for r in result.get("rows", []):
                obj = {}
                for i, cell in enumerate(r):
                    ctype = cell.get("type")
                    if ctype == "null":
                        obj[cols[i]] = None
                    elif ctype == "integer":
                        obj[cols[i]] = int(cell["value"])
                    elif ctype == "float":
                        obj[cols[i]] = float(cell["value"])
                    else:
                        obj[cols[i]] = cell.get("value")
                rows.append(obj)
            out_rows.append(rows)
        return out_rows

    def init_schema(self):
        self.execute_batch([
            ("""
            CREATE TABLE IF NOT EXISTS snapshots (
                trade_date   TEXT NOT NULL,
                ticker       TEXT NOT NULL,
                snap_ts      INTEGER NOT NULL,
                cboe_ts      TEXT,
                spot         REAL NOT NULL,
                em1d         REAL,
                atm_iv       REAL,
                net_gex      REAL,
                net_vex      REAL,
                king_strike  REAL,
                king_gex     REAL,
                regime       TEXT,
                scoped_json  TEXT NOT NULL,
                proj_json    TEXT NOT NULL,
                PRIMARY KEY (ticker, snap_ts)
            )
            """, None),
            ("""
            CREATE INDEX IF NOT EXISTS idx_snap_date_ticker
            ON snapshots (trade_date, ticker, snap_ts)
            """, None),
            ("""
            CREATE TABLE IF NOT EXISTS job_locks (
                shift_key   TEXT PRIMARY KEY,
                started_at  INTEGER NOT NULL
            )
            """, None),
        ])

    def claim_shift_lock(self, shift_key: str, ttl_sec=14400) -> bool:
        """Evita que el cron de respaldo duplique un turno que ya arrancó."""
        now_sec = int(time.time())
        [rows] = self.execute_batch([
            ("SELECT started_at FROM job_locks WHERE shift_key = ?", [shift_key])
        ])
        if rows and (now_sec - rows[0]["started_at"] < ttl_sec):
            return False
        self.execute_batch([
            ("INSERT OR REPLACE INTO job_locks (shift_key, started_at) VALUES (?, ?)", [shift_key, now_sec])
        ])
        return True

    def prune_old(self, keep_days=45):
        cutoff_ts = int(time.time()) - keep_days * 86400
        self.execute_batch([
            ("DELETE FROM snapshots WHERE snap_ts < ?", [cutoff_ts]),
            ("DELETE FROM job_locks WHERE started_at < ?", [int(time.time()) - 7 * 86400]),
        ])


def fetch_cboe_chain(ticker: str):
    cboe_sym = f"_{ticker.upper()}" if ticker.upper() in INDICES else ticker.upper()
    url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{cboe_sym}.json"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.cboe.com/",
    }
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    raw = resp.json()
    data = raw["data"]
    spot = float(data["current_price"])
    ts = str(raw.get("timestamp") or data.get("last_trade_time") or "")

    df = pd.DataFrame(data["options"])
    parsed = df["option"].str.extract(re.compile(r"^(.+?)(\d{6})([CP])(\d{8})$"))
    df["root"] = parsed[0]
    df["expiration"] = pd.to_datetime("20" + parsed[1], format="%Y%m%d", errors="coerce")
    df["type"] = parsed[2]
    df["strike"] = pd.to_numeric(parsed[3], errors="coerce") / 1000.0
    df = df.dropna(subset=["expiration", "strike"]).copy()

    num_cols = [
        "open_interest", "volume", "iv", "delta", "gamma",
        "vega", "theta", "bid", "ask", "last_trade_price",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    return spot, ts, df


def compute_gex_vex_clean(df: pd.DataFrame, spot: float, ticker: str, ts_str=None, r=0.045):
    q = 0.0 if ticker == "VIX" else 0.013
    work = df.copy()
    ref_dt = pd.to_datetime(ts_str, errors="coerce")
    ref_dt = ref_dt.normalize() if pd.notna(ref_dt) else pd.Timestamp.now().normalize()
    work = work[work["expiration"] >= ref_dt].copy()

    dte_days = np.maximum((work["expiration"] - ref_dt).dt.days.astype(float), 0.5)
    T = dte_days / 365.0
    sign = np.where(work["type"] == "C", 1.0, -1.0)

    valid = (work["strike"] > 0) & (work["iv"] > 0.001) & (work["open_interest"] > 0)
    vanna = np.zeros(len(work), dtype=float)

    if valid.any():
        K = work.loc[valid, "strike"].values
        sigma = work.loc[valid, "iv"].values
        t = T[valid].values
        sqrt_t = np.sqrt(t)
        d1 = (np.log(spot / K) + (r - q + 0.5 * sigma ** 2) * t) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t
        pdf_d1 = norm.pdf(d1)

        gamma_bs = np.exp(-q * t) * pdf_d1 / (spot * sigma * sqrt_t)
        gamma_bs = np.nan_to_num(gamma_bs, nan=0.0, posinf=0.0, neginf=0.0)
        cur_gamma = work.loc[valid, "gamma"].values
        work.loc[valid, "gamma"] = np.where(cur_gamma <= 1e-9, gamma_bs, cur_gamma)

        vanna_vals = -np.exp(-q * t) * pdf_d1 * (d2 / sigma)
        vanna[valid] = np.nan_to_num(vanna_vals, nan=0.0, posinf=0.0, neginf=0.0)

    work["gex"] = sign * work["gamma"] * work["open_interest"] * 100.0 * (spot ** 2) * 0.01
    work["vex"] = sign * vanna * work["open_interest"] * spot
    return work


def calc_atm_iv_and_em1d(df_calc: pd.DataFrame, spot: float):
    sub = df_calc[(df_calc["iv"] > 0.01) & (df_calc["iv"] < 3.5)].copy()
    if sub.empty:
        return 0.18, 0.0
    exps = sorted(sub["expiration"].unique())
    front = sub[sub["expiration"] == exps[0]]
    atm_strike = front.loc[(front["strike"] - spot).abs().idxmin(), "strike"]
    atm_iv = float(front[front["strike"] == atm_strike]["iv"].mean())
    em1d = round(float(spot * atm_iv * np.sqrt(1.0 / 252.0)), 2)
    return round(atm_iv, 4), em1d


def build_scoped_nodes(df_calc: pd.DataFrame, spot: float):
    sub = df_calc[df_calc["open_interest"] > 0].copy()
    band = 0.50 if spot < 100 else 0.22
    sub = sub[(sub["strike"] >= spot * (1.0 - band)) & (sub["strike"] <= spot * (1.0 + band))]
    exps = sorted(sub["expiration"].unique())
    next_exp = exps[:1]
    week_cutoff = pd.Timestamp(exps[0]) + pd.Timedelta(days=7) if exps else pd.Timestamp.now()
    week_exps = [e for e in exps if e <= week_cutoff]

    res = {"gex": {}, "vex": {}}
    for metric in ("gex", "vex"):
        for sc_name, sc_exps in (("next", next_exp), ("week", week_exps), ("all", exps)):
            grouped = sub[sub["expiration"].isin(sc_exps)].groupby("strike")[metric].sum() / 1e6
            rows = []
            for k, v in grouped.sort_index(ascending=False).items():
                rv = round(float(v), 2)
                if abs(rv) >= 0.01:
                    rows.append([round(float(k), 2), rv])
            res[metric][sc_name] = rows
    return res


def compute_regime_summary(df_calc: pd.DataFrame, spot: float):
    sub = df_calc[(df_calc["open_interest"] > 0) & (df_calc["strike"] > 0)].copy()
    if sub.empty:
        return {"net_gex": 0.0, "net_vex": 0.0, "king_strike": spot, "king_gex": 0.0, "regime": "NEUTRAL"}

    exps = sorted(sub["expiration"].unique())[:8]
    roll = sub[sub["expiration"].isin(exps)]
    near = roll[(roll["strike"] >= spot * 0.95) & (roll["strike"] <= spot * 1.05)]
    if near.empty:
        near = roll

    net_gex = round(float(near["gex"].sum() / 1e6), 2)
    net_vex = round(float(near["vex"].sum() / 1e6), 2)

    by_k = near.groupby("strike")["gex"].sum() / 1e6
    king_strike = float(by_k.abs().idxmax()) if not by_k.empty else spot
    king_gex = round(float(by_k.loc[king_strike]), 2) if not by_k.empty else 0.0

    total_abs = float(by_k.abs().sum()) if not by_k.empty else 1.0
    ratio = net_gex / max(total_abs, 1e-6)
    if ratio >= 0.12:
        regime = "LEAN_POS"
    elif ratio <= -0.12:
        regime = "CHASE_NEG"
    else:
        regime = "TRANSITION"

    return {
        "net_gex": net_gex,
        "net_vex": net_vex,
        "king_strike": round(king_strike, 2),
        "king_gex": king_gex,
        "regime": regime,
    }


def build_projection_model(df_calc: pd.DataFrame, spot: float, atm_iv: float):
    sub = df_calc[(df_calc["open_interest"] > 0) & (df_calc["strike"] > 0)].copy()
    if sub.empty:
        return {"atmIv": atm_iv, "nodes": [], "horizons": {}}

    exps = sorted(sub["expiration"].unique())
    roll = sub[sub["expiration"].isin(exps[:8])].copy()
    near = roll[(roll["strike"] >= spot * 0.93) & (roll["strike"] <= spot * 1.07)]
    grouped = near.groupby("strike")[["gex", "vex"]].sum() / 1e6

    nodes = []
    target_shift = 0.0
    if not grouped.empty:
        g_abs_max = max(float(grouped["gex"].abs().max()), 0.5)
        for k, row in grouped.iterrows():
            g_val = float(row["gex"])
            v_val = float(row["vex"])
            if abs(g_val) >= g_abs_max * 0.12:
                nodes.append([round(float(k), 2), round(g_val, 2), round(v_val, 2)])

        strikes = grouped.index.values.astype(float)
        gex_arr = grouped["gex"].values.astype(float)
        vex_arr = grouped["vex"].values.astype(float)

        pos_w = np.maximum(gex_arr, 0.0)
        neg_w = np.maximum(-gex_arr, 0.0)
        pos_center = float(np.sum(strikes * pos_w) / pos_w.sum()) if pos_w.sum() > 0 else spot
        neg_center = float(np.sum(strikes * neg_w) / neg_w.sum()) if neg_w.sum() > 0 else spot

        local_mask = np.abs(strikes - spot) / spot <= 0.03
        local_net = float(gex_arr[local_mask].sum()) if local_mask.any() else float(gex_arr.sum())
        local_abs = max(float(np.abs(gex_arr[local_mask]).sum()) if local_mask.any() else float(np.abs(gex_arr).sum()), 1e-6)
        w_pos = 0.5 * (1.0 + float(np.tanh(2.5 * (local_net / local_abs))))
        gex_shift = w_pos * (pos_center - spot) + (1.0 - w_pos) * (neg_center - spot)

        vex_net = float(vex_arr.sum())
        vex_abs = max(float(np.abs(vex_arr).sum()), 1e-6)
        max_1d = spot * atm_iv * np.sqrt(1.0 / 252.0)
        vex_shift = 0.25 * max_1d * float(np.tanh(2.0 * (vex_net / vex_abs)))

        target_shift = float(np.clip(0.75 * gex_shift + vex_shift, -1.10 * max_1d, 1.10 * max_1d))

    horizons = {}
    for d in (1, 2, 3):
        sigma_d = spot * atm_iv * np.sqrt(d / 252.0)
        mu_d = float(np.clip(target_shift * np.sqrt(d), -0.85 * sigma_d, 0.85 * sigma_d))
        target_d = round(float(spot + mu_d), 2)

        scored = sorted(nodes, key=lambda x: abs(x[1]), reverse=True)[:10]
        probs = []
        for k_val, g_val, _ in sorted(scored, key=lambda x: x[0], reverse=True):
            dist = abs(k_val - spot)
            z = dist / max(sigma_d, 1e-6)
            dir_align = 1.0 if (k_val - spot) * mu_d >= 0 else -1.0
            drift_factor = 1.0 + 0.30 * dir_align * float(np.tanh(abs(mu_d) / max(sigma_d, 1e-6)))
            p_touch = 2.0 * (1.0 - float(norm.cdf(z / max(drift_factor, 0.45))))
            p_pct = int(round(np.clip(p_touch * 100.0, 5.0, 99.0)))
            probs.append([k_val, p_pct, g_val])

        horizons[str(d)] = {
            "days": d,
            "sigma": round(float(sigma_d), 2),
            "mu": round(float(mu_d), 2),
            "target": target_d,
            "pctMove": round((mu_d / spot) * 100.0, 2),
            "upper": round(float(target_d + sigma_d), 2),
            "lower": round(float(target_d - sigma_d), 2),
            "probs": probs[:8],
        }

    return {"atmIv": atm_iv, "nodes": nodes, "horizons": horizons}


def fetch_yahoo_1m_df(yahoo_sym: str, range_str="2d"):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}"
        params = {"interval": "1m", "range": range_str, "includePrePost": "true"}
        r = requests.get(url, headers=headers, params=params, timeout=15)
        if r.status_code != 200:
            return pd.DataFrame()
        res_list = r.json().get("chart", {}).get("result") or []
        if not res_list:
            return pd.DataFrame()
        res = res_list[0]
        ts_arr = res.get("timestamp") or []
        q_arr = (res.get("indicators", {}).get("quote") or [{}])[0]
        rows = []
        opens = q_arr.get("open", [])
        highs = q_arr.get("high", [])
        lows = q_arr.get("low", [])
        closes = q_arr.get("close", [])
        vols = q_arr.get("volume", [])
        for i, t in enumerate(ts_arr):
            if t is None:
                continue
            o = opens[i] if i < len(opens) else None
            h = highs[i] if i < len(highs) else None
            l = lows[i] if i < len(lows) else None
            c = closes[i] if i < len(closes) else None
            if None in (o, h, l, c):
                continue
            v = vols[i] if (i < len(vols) and vols[i] is not None) else 0.0
            rows.append({
                "symbol": yahoo_sym,
                "time": int(t),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v),
            })
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"[WARN] Yahoo 1m {yahoo_sym}: {e}")
        return pd.DataFrame()


def dump_candles_parquet(trade_date_str: str, range_str="2d"):
    frames = [fetch_yahoo_1m_df(sym, range_str=range_str) for sym in YAHOO_CANDLE_SYMS]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return
    all_c = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["symbol", "time"])
    out_path = DATA_DIR / f"candles_{trade_date_str}.parquet"
    all_c.to_parquet(out_path, index=False, compression="zstd")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[PARQUET] Velas guardadas: {out_path} ({len(all_c)} filas, {size_mb:.2f} MB)")


def flush_options_parquet_by_ticker(raw_by_ticker: dict, trade_date_str: str, shift_tag: str):
    """Guarda 1 archivo compacto por ticker (primeros 12 vencimientos, ±15% spot) -> ~2-6 MB c/u."""
    for sym, chunks in raw_by_ticker.items():
        if not chunks:
            continue
        df_all = pd.concat(chunks, ignore_index=True)
        df_all = df_all.sort_values(["expiration", "strike", "type", "snap_ts"]).reset_index(drop=True)
        out_path = DATA_DIR / f"options_{trade_date_str}_{shift_tag}_{sym}.parquet"
        df_all.to_parquet(out_path, index=False, compression="zstd")
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[PARQUET] {out_path.name} ({len(df_all)} filas, {size_mb:.2f} MB)")


def collect_cycle(db: TursoHTTP, last_cboe_ts: dict, raw_by_ticker: dict, trade_date_str: str, force=False):
    now_sec = int(time.time())
    stmts = []
    saved_tickers = []

    for sym in TICKERS:
        try:
            spot, cboe_ts, df_raw = fetch_cboe_chain(sym)
            if not force and cboe_ts and last_cboe_ts.get(sym) == cboe_ts:
                continue

            df_calc = compute_gex_vex_clean(df_raw, spot, sym, ts_str=cboe_ts)
            atm_iv, em1d = calc_atm_iv_and_em1d(df_calc, spot)
            scoped = build_scoped_nodes(df_calc, spot)
            regime = compute_regime_summary(df_calc, spot)

            # Blindaje anti-subasta de apertura CBOE (evita guardar snapshots con IV/Gamma en 0)
            if not scoped["gex"]["next"] and not scoped["gex"]["week"]:
                print(f"[SKIP-EMPTY] {sym}: CBOE sin nodos válidos (subasta apertura), ignorado.")
                continue
            if sym != "VIX" and abs(regime["net_gex"]) < 0.01 and abs(regime["king_gex"]) < 0.01:
                print(f"[SKIP-ZERO] {sym}: CBOE devolvió GEX=0 temporal, ignorado.")
                continue

            proj = build_projection_model(df_calc, spot, atm_iv)

            stmts.append((
                """
                INSERT OR IGNORE INTO snapshots (
                    trade_date, ticker, snap_ts, cboe_ts, spot, em1d, atm_iv,
                    net_gex, net_vex, king_strike, king_gex, regime,
                    scoped_json, proj_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    trade_date_str, sym, now_sec, cboe_ts, round(spot, 2), em1d, atm_iv,
                    regime["net_gex"], regime["net_vex"], regime["king_strike"],
                    regime["king_gex"], regime["regime"],
                    json.dumps(scoped, separators=(",", ":")),
                    json.dumps(proj, separators=(",", ":")),
                ],
            ))

            # Filtro compacto para backtesting: primeros 12 vencimientos + strikes ±15% (±45% en VIX)
            exps_keep = sorted(df_calc["expiration"].unique())[:12]
            band = 0.45 if sym == "VIX" else 0.15
            keep_mask = (
                df_calc["expiration"].isin(exps_keep)
                & (df_calc["strike"] >= spot * (1.0 - band))
                & (df_calc["strike"] <= spot * (1.0 + band))
                & ((df_calc["open_interest"] > 0) | (df_calc["volume"] > 0))
            )
            slim = df_calc.loc[keep_mask, [
                "expiration", "type", "strike", "open_interest", "volume",
                "iv", "delta", "gamma", "vega", "theta", "bid", "ask",
                "last_trade_price", "gex", "vex",
            ]].copy()
            slim["snap_ts"] = np.int64(now_sec)
            slim["spot"] = np.float32(spot)
            slim["expiration"] = slim["expiration"].dt.strftime("%Y-%m-%d")
            for fcol in ["strike", "iv", "delta", "gamma", "vega", "theta", "bid", "ask", "last_trade_price", "gex", "vex"]:
                slim[fcol] = slim[fcol].astype(np.float32)
            for icol in ["open_interest", "volume"]:
                slim[icol] = slim[icol].astype(np.int32)
            raw_by_ticker[sym].append(slim)

            last_cboe_ts[sym] = cboe_ts
            saved_tickers.append(f"{sym}={spot:.2f}({regime['regime']})")
        except Exception as e:
            print(f"[ERR] {sym}: {e}")

    if stmts:
        db.execute_batch(stmts)
        ny_str = datetime.now(NY_TZ).strftime("%H:%M:%S")
        print(f"[{ny_str} ET] Turso OK -> " + " | ".join(saved_tickers))
    else:
        ny_str = datetime.now(NY_TZ).strftime("%H:%M:%S")
        print(f"[{ny_str} ET] Sin cambios nuevos en caché CBOE.")


def ny_minutes_now():
    now = datetime.now(NY_TZ)
    return now, now.hour * 60 + now.minute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["once", "shift1", "shift2"], default="once")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--scheduled", action="store_true")
    args = parser.parse_args()

    now_ny, _ = ny_minutes_now()
    trade_date_str = now_ny.strftime("%Y-%m-%d")

    if args.mode != "once":
        if now_ny.weekday() >= 5 or trade_date_str in NYSE_HOLIDAYS:
            print(f"[SKIP] {trade_date_str} es fin de semana o festivo NYSE.")
            return

    db = TursoHTTP(TURSO_URL_RAW, TURSO_TOKEN)
    db.init_schema()

    if args.scheduled and args.mode in ("shift1", "shift2"):
        lock_key = f"{args.mode}_{trade_date_str}"
        if not db.claim_shift_lock(lock_key):
            print(f"[SKIP-LOCK] {lock_key} ya fue reclamado por el cron principal. Saliendo limpio.")
            return

    print(f"[INIT] Conectado a Turso. Modo={args.mode} | Fecha NY={trade_date_str}")

    last_cboe_ts = {}
    raw_by_ticker = {sym: [] for sym in TICKERS}

    if args.mode == "once":
        collect_cycle(db, last_cboe_ts, raw_by_ticker, trade_date_str, force=True)
        flush_options_parquet_by_ticker(raw_by_ticker, trade_date_str, "once")
        dump_candles_parquet(trade_date_str, range_str="2d")
        return

    if args.mode == "shift1":
        start_min, end_min = 9 * 60 + 20, 13 * 60 + 0   # 09:20 - 13:00 ET
    else:
        start_min, end_min = 12 * 60 + 55, 16 * 60 + 15  # 12:55 - 16:15 ET

    while True:
        now_ny, mins = ny_minutes_now()
        if mins >= start_min:
            break
        wait_s = min((start_min - mins) * 60, 60)
        print(f"[WAIT] {now_ny.strftime('%H:%M:%S')} ET < inicio turno. Durmiendo {wait_s}s...")
        time.sleep(wait_s)

    last_flush = time.time()
    try:
        while True:
            _, mins = ny_minutes_now()
            if mins >= end_min:
                print(f"[END] Fin de {args.mode} alcanzado.")
                break

            t0 = time.time()
            collect_cycle(db, last_cboe_ts, raw_by_ticker, trade_date_str, force=False)

            if time.time() - last_flush >= 1800:
                flush_options_parquet_by_ticker(raw_by_ticker, trade_date_str, args.mode)
                last_flush = time.time()

            elapsed = time.time() - t0
            time.sleep(max(5.0, args.interval - elapsed))
    finally:
        flush_options_parquet_by_ticker(raw_by_ticker, trade_date_str, args.mode)
        if args.mode == "shift2":
            dump_candles_parquet(trade_date_str, range_str="1d")
            try:
                db.prune_old(keep_days=45)
                print("[CLEAN] Limpieza de snapshots >45 días en Turso completada.")
            except Exception as e:
                print(f"[WARN] Prune Turso: {e}")


if __name__ == "__main__":
    main()
