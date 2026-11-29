"""信用风险模块:看"借钱的人"在不在撤。股票往往是最后知道的,债市和贷款人通常先动。

四块,全部用免费、能自动抓的数据;拿不到直接数据的地方用代理,并在页面上写明是代理:
  1 公司债利差(ICE 指数,FRED):投资级 IG、BBB、高收益 HY、BB、CCC。
       另用穆迪 Baa − 10 年美债(FRED BAA10Y,2003 年起)看长历史分位,因为 ICE 在 FRED 只给 3 年。
  2 信用 vs 股市恐慌(VIX)背离:两者各自做 1 年滚动 z 分数,信用 z − VIX z > 1 说明债市比股市更紧张。
       视频里的论点是"信用先于股票",这张图就是检验它的。
  3 AI 借款人代理:甲骨文 ORCL、CoreWeave CRWV 的 CDS 和单只债券价格没有免费接口,
       用股价离一年高点的回撤 + 60 日年化波动率做代理(Merton 模型里股价波动越大、
       权益垫越薄,违约概率越高,所以它和 CDS 通常同向,但不是 CDS 本身)。
  4 私募信贷:上市 BDC(ARCC、OBDC、BXSL、FSK)的股价 ÷ 最近公布的每股净值(SEC XBRL),
       折价越深说明市场越不信账面估值。另看 BDC ETF(BIZD)和杠杆贷款 ETF(BKLN)的回撤。

另外有一个"12 月 9 日议息前"的观察点:从 2026-11-28 起,HY/IG 利差和 AI 代理是否继续恶化。

亮灯阈值是经验值,没有回测,只做观察,不进仓位规则。输出 output/credit.json,页面 HTML 和脚本也在本文件里。
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
FRED_IDS = {"BAMLC0A0CM": "投资级 OAS", "BAMLC0A4CBBB": "BBB 级 OAS", "BAMLH0A0HYM2": "高收益 OAS",
            "BAMLH0A1HYBB": "BB 级 OAS", "BAMLH0A3HYC": "CCC 及以下 OAS"}
SPREAD_NAMES = {"BAMLC0A0CM": "投资级 IG", "BAMLC0A4CBBB": "BBB", "BAMLH0A0HYM2": "高收益 HY",
                "BAMLH0A1HYBB": "BB", "BAMLH0A3HYC": "CCC"}
# 经验压力线(%):历史上 HY 超过 5% 多是信用收紧期,超过 8% 是危机;IG 超过 1.5% 偏紧,2.5% 危机
STRESS = {"BAMLC0A0CM": (1.5, 2.5), "BAMLH0A0HYM2": (5.0, 8.0), "BAMLH0A3HYC": (12.0, 18.0)}
AI_NAMES = {"ORCL": "甲骨文 ORCL", "CRWV": "CoreWeave CRWV"}
BDC = ["ARCC", "OBDC", "BXSL", "FSK"]
BDC_CIK = {"ARCC": 1287750, "OBDC": 1655888, "BXSL": 1736035, "FSK": 1422183}  # 抓 SEC 代码表失败时用
ETFS = {"BIZD": "BDC ETF BIZD", "BKLN": "杠杆贷款 ETF BKLN", "HYG": "高收益债 ETF HYG"}
WATCH_FROM, WATCH_TO = "2026-11-28", "2026-12-09"
# SEC 要求 User-Agent 写"名字 邮箱"。可在仓库 Secrets 里设 SEC_UA(例如 "张三 me@example.com")覆盖;
# 默认用通用名字和 noreply 地址,不带个人信息。
SEC_UAS = [u for u in [os.environ.get("SEC_UA"), "LiquidityMonitor bot@users.noreply.github.com",
                       "Mozilla/5.0 (compatible; LiquidityMonitor/1.0; +https://github.com)"] if u]
_sec_ok: dict = {}


def sec_get(url: str):
    """依次试几个 User-Agent;403 不重试同一个。记住第一个成功的。"""
    last = None
    for ua in ([_sec_ok["ua"]] if "ua" in _sec_ok else SEC_UAS):
        try:
            r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=30)
            if r.status_code == 200:
                _sec_ok["ua"] = ua
                return r
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = str(e)[:80]
        time.sleep(0.5)
    raise RuntimeError(f"{url.rsplit('/', 3)[-3]}: {last}")


def _get(url: str, params: dict | None = None, headers: dict | None = None, retries: int = 3):
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=60)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"{url}: {str(last)[:120]}")


def fred(sid: str) -> pd.Series:
    """不带自定义 User-Agent(FRED 会卡住)。"""
    r = _get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": sid, "cosd": "1996-12-31"})
    df = pd.read_csv(io.StringIO(r.text))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.dropna()


def _r(v, nd=2):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v) else round(float(v), nd)


def _ser(s: pd.Series, idx, nd=2):
    return [_r(v, nd) for v in s.reindex(idx)]


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_spreads(out: Path, offline: bool) -> tuple[pd.DataFrame, dict]:
    """ICE 利差:先用每日存档(credit_archive.csv,由主程序维护),缺的序列(BBB)单独抓并存档。"""
    status = {}
    arch = out / "credit_archive.csv"
    df = pd.read_csv(arch, index_col=0, parse_dates=True) if arch.exists() else pd.DataFrame()
    own = out / "credit_spreads.csv"   # 本模块自己的存档,只放主存档里没有的序列
    old = pd.read_csv(own, index_col=0, parse_dates=True) if own.exists() else pd.DataFrame()
    extra = {}
    for sid in FRED_IDS:
        if sid in df and sid not in old:
            status[sid] = {"src": f"FRED {sid}({FRED_IDS[sid]})", "ok": True, "note": "来自 credit_archive.csv"}
            continue
        s, note = None, ""
        if not offline:
            try:
                s = fred(sid)
            except Exception as e:  # noqa: BLE001
                note = f"抓取失败,用存档:{str(e)[:60]}"
                print(f"[警告] 信用模块 {sid}: {e}", file=sys.stderr)
        if sid in old:
            s = old[sid].dropna() if s is None else s.combine_first(old[sid].dropna())
        if s is not None and len(s):
            extra[sid] = s
        status[sid] = {"src": f"FRED {sid}({FRED_IDS[sid]})", "ok": s is not None and len(s) > 0 and not note,
                       "note": note or (f"到 {s.index[-1]:%Y-%m-%d}" if s is not None and len(s) else "无数据")}
    if extra:
        e = pd.DataFrame(extra).sort_index()
        e.to_csv(own, float_format="%.4f")
        for c in e:
            df[c] = e[c] if c not in df else df[c].combine_first(e[c])
    return df.sort_index(), status


def sec_nav(offline: bool, out: Path) -> tuple[dict, dict]:
    """BDC 每股净值(us-gaap:NetAssetValuePerShare),按申报日生效。失败就用上次存档。"""
    cache = out / "credit_bdc_nav.csv"
    old = pd.read_csv(cache, parse_dates=["end", "filed"]) if cache.exists() else pd.DataFrame()
    rows, status = [], {}
    ciks = dict(BDC_CIK)
    if not offline:
        try:
            t = sec_get("https://www.sec.gov/files/company_tickers.json").json()
            m = {v["ticker"]: int(v["cik_str"]) for v in t.values()}
            ciks.update({k: m[k] for k in BDC if k in m})
        except Exception as e:  # noqa: BLE001
            print(f"[提示] SEC 代码表抓取失败,用内置 CIK:{e}", file=sys.stderr)
    for tk in BDC:
        got = []
        if not offline:
            try:
                url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{ciks[tk]:010d}/us-gaap/NetAssetValuePerShare.json"
                j = sec_get(url).json()
                for unit, arr in j.get("units", {}).items():
                    for x in arr:
                        if x.get("form") in ("10-Q", "10-K", "10-Q/A", "10-K/A") and x.get("end") and x.get("val"):
                            got.append({"ticker": tk, "end": x["end"], "filed": x["filed"], "nav": float(x["val"])})
                time.sleep(0.3)
            except Exception as e:  # noqa: BLE001
                print(f"[警告] SEC 净值 {tk}: {e}", file=sys.stderr)
        if got:
            rows += got
            status[tk] = {"src": f"SEC XBRL {tk} 每股净值", "ok": True, "note": f"{len(got)} 条"}
        elif len(old) and (old["ticker"] == tk).any():
            o = old[old["ticker"] == tk]
            rows += o.assign(end=o["end"].dt.strftime("%Y-%m-%d"), filed=o["filed"].dt.strftime("%Y-%m-%d")).to_dict("records")
            status[tk] = {"src": f"SEC XBRL {tk} 每股净值", "ok": False, "note": "抓取失败,用存档"}
        else:
            status[tk] = {"src": f"SEC XBRL {tk} 每股净值", "ok": False, "note": "无数据"}
    if not rows:
        return {}, status
    nv = pd.DataFrame(rows)
    nv["end"] = pd.to_datetime(nv["end"])
    nv["filed"] = pd.to_datetime(nv["filed"])
    # 同一季末可能在后来的申报里重复出现:取最早一次申报(那才是市场当时知道的时间)
    nv = nv.sort_values("filed").drop_duplicates(["ticker", "end"], keep="first").sort_values(["ticker", "end"])
    nv.to_csv(cache, index=False, date_format="%Y-%m-%d")
    res = {}
    for tk, g in nv.groupby("ticker"):
        g = g.sort_values("filed")
        # 申报日生效;同一天多条取季末最晚的那条
        s = g.groupby("filed").apply(lambda d: d.sort_values("end").iloc[-1])
        res[tk] = {"nav": pd.Series(s["nav"].values, index=pd.to_datetime(s.index)),
                   "end": pd.Series(pd.to_datetime(s["end"]).values, index=pd.to_datetime(s.index))}
    return res, status


# ---------------------------------------------------------------------------
# 计算
# ---------------------------------------------------------------------------
def rolling_z(s: pd.Series, n: int = 252) -> pd.Series:
    m = s.rolling(n, min_periods=n // 2).mean()
    sd = s.rolling(n, min_periods=n // 2).std()
    return (s - m) / sd


def chg(s: pd.Series, days: int):
    s = s.dropna()
    if len(s) <= days:
        return None
    return _r(s.iloc[-1] - s.iloc[-1 - days])


def pctile(s: pd.Series):
    s = s.dropna()
    return None if len(s) < 50 else _r((s <= s.iloc[-1]).mean() * 100, 0)


def since(s: pd.Series, t0: str):
    s = s.dropna()
    b = s[s.index <= pd.Timestamp(t0)]
    if s.empty or b.empty:
        return None
    return _r(s.iloc[-1] - b.iloc[-1])


def run(out: Path, offline: bool = False) -> dict | None:
    sp, status = load_spreads(out, offline)
    raw = pd.read_csv(out / "raw_data.csv", index_col=0, parse_dates=True) if (out / "raw_data.csv").exists() else pd.DataFrame()
    mk = pd.read_csv(out / "market.csv", index_col=0, parse_dates=True) if (out / "market.csv").exists() else pd.DataFrame()
    if sp.empty or "BAMLH0A0HYM2" not in sp:
        return None
    sp = sp[[c for c in FRED_IDS if c in sp]].dropna(how="all")
    hy, ig = sp["BAMLH0A0HYM2"].dropna(), sp["BAMLC0A0CM"].dropna()

    # 1 利差
    spreads = []
    for sid in FRED_IDS:
        if sid not in sp:
            continue
        s = sp[sid].dropna()
        lo, hi = STRESS.get(sid, (None, None))
        v = s.iloc[-1]
        spreads.append({"id": sid, "name": SPREAD_NAMES[sid], "v": _r(v), "asof": s.index[-1].strftime("%Y-%m-%d"),
                        "chg21": chg(s, 21), "chg63": chg(s, 63), "pct3y": pctile(s), "min3y": _r(s.min()),
                        "max3y": _r(s.max()), "since": since(s, WATCH_FROM), "lines": [lo, hi],
                        "state": None if lo is None else ("危机" if v >= hi else "偏紧" if v >= lo else "正常")})
    baa = raw["baa_spread"].dropna() if "baa_spread" in raw else pd.Series(dtype=float)
    baa = baa[baa.index <= pd.Timestamp.today().normalize() + pd.Timedelta(days=1)]
    baa_info = {"v": _r(baa.iloc[-1]) if len(baa) else None, "pct": pctile(baa),
                "asof": baa.index[-1].strftime("%Y-%m-%d") if len(baa) else None,
                "start": baa.index[0].strftime("%Y") if len(baa) else None}

    # 2 信用 vs VIX 背离(用 Baa 长历史做 z,避开 ICE 只有 3 年的问题;同时给 HY 版本)
    vix = raw["vix"].dropna() if "vix" in raw else pd.Series(dtype=float)
    if "VIX_Y" in mk:
        vix = vix.combine_first(mk["VIX_Y"].dropna())
    div = {}
    if len(vix) and len(baa):
        j = pd.concat({"baa": baa, "hy": hy, "ig": ig, "vix": vix}, axis=1, sort=True).sort_index().ffill()
        j = j[j.index.dayofweek < 5]
        z = pd.DataFrame({"baa": rolling_z(j["baa"]), "hy": rolling_z(j["hy"]), "ig": rolling_z(j["ig"]),
                          "vix": rolling_z(j["vix"])})
        z["gap"] = z["baa"] - z["vix"]
        z["gap_hy"] = z["hy"] - z["vix"]
        zz = z.dropna(subset=["baa", "vix"])
        last = zz.iloc[-1]
        # 历史上 gap > 1 的日子,之后 63 个交易日 SPY 的平均收益(粗看,不是严格回测)
        fwd = None
        if "SPY" in mk:
            spy = mk["SPY"].dropna()
            r63 = (spy.shift(-63) / spy - 1) * 100
            g = zz["gap"].reindex(r63.index).dropna()
            hit, base = r63.reindex(g[g > 1].index).dropna(), r63.reindex(g.index).dropna()
            if len(hit) > 30:
                fwd = {"n": int(len(hit)), "hit": _r(hit.mean(), 1), "base": _r(base.mean(), 1),
                       "neg": _r((hit < 0).mean() * 100, 0)}
        show = zz[zz.index >= zz.index[-1] - pd.DateOffset(years=6)]
        div = {"asof": zz.index[-1].strftime("%Y-%m-%d"), "baa_z": _r(last["baa"]), "vix_z": _r(last["vix"]),
               "hy_z": _r(last["hy"]), "ig_z": _r(last["ig"]), "gap": _r(last["gap"]), "gap_hy": _r(last["gap_hy"]),
               "fwd": fwd, "dates": [d.strftime("%Y-%m-%d") for d in show.index],
               "s": {k: _ser(show[k], show.index) for k in ["baa", "hy", "vix", "gap"]}}

    # 3 AI 借款人代理
    ai = []
    ai_dates, ai_series = [], {}
    if len(mk):
        t1 = mk.index[-1]
        win = mk[mk.index >= t1 - pd.DateOffset(years=2)]
        ai_dates = [d.strftime("%Y-%m-%d") for d in win.index]
        for tk in list(AI_NAMES) + ["QQQ"]:
            if tk not in mk or mk[tk].dropna().empty:
                continue
            s = mk[tk].dropna()
            hi = s.rolling(252, min_periods=20).max()
            dd = (s / hi - 1) * 100
            vol = s.pct_change().rolling(60, min_periods=40).std() * math.sqrt(252) * 100
            rel = None
            if tk != "QQQ" and "QQQ" in mk and len(s) > 63:
                q = mk["QQQ"].reindex(s.index).ffill()
                rel = _r(((s.iloc[-1] / s.iloc[-64]) / (q.iloc[-1] / q.iloc[-64]) - 1) * 100, 1)
            ai_series[tk] = {"dd": _ser(dd, win.index, 1), "vol": _ser(vol, win.index, 1)}
            if tk == "QQQ":
                continue
            ai.append({"tk": tk, "name": AI_NAMES[tk], "px": _r(s.iloc[-1]), "asof": s.index[-1].strftime("%Y-%m-%d"),
                       "dd": _r(dd.iloc[-1], 1), "vol": _r(vol.iloc[-1], 1), "vol_1y": _r(vol.iloc[-252:].median(), 1),
                       "rel63": rel, "vol_since": since(vol, WATCH_FROM), "dd_since": since(dd, WATCH_FROM)})
    qqq_vol = None
    if "QQQ" in mk:
        q = mk["QQQ"].dropna()
        qqq_vol = _r(q.pct_change().rolling(60).std().iloc[-1] * math.sqrt(252) * 100, 1)

    # 4 私募信贷:BDC 市净率 + ETF 回撤
    navs, nst = sec_nav(offline, out)
    status.update(nst)
    bdc, pnav = [], {}
    for tk in BDC:
        if tk not in mk or tk not in navs or mk[tk].dropna().empty:
            continue
        px = mk[tk].dropna()
        # market.csv 里 BDC 存的是未复权收盘价(fetch_market.UNADJ),可以直接和当时的净值比
        nav = navs[tk]["nav"].reindex(px.index, method="ffill")
        ratio = (px / nav).dropna()
        ratio = ratio[ratio.index >= px.index[-1] - pd.DateOffset(years=3)]
        if ratio.empty:
            continue
        pnav[tk] = ratio
        bdc.append({"tk": tk, "px": _r(px.iloc[-1]), "nav": _r(navs[tk]["nav"].iloc[-1]),
                    "nav_end": pd.Timestamp(navs[tk]["end"].iloc[-1]).strftime("%Y-%m-%d"),
                    "pnav": _r(ratio.iloc[-1], 3), "pnav_1y": _r(ratio.iloc[-252:].median(), 3)})
    bdc_avg = _r(sum(b["pnav"] for b in bdc) / len(bdc), 3) if bdc else None
    pn = pd.DataFrame(pnav).ffill()
    pn_avg = pn.mean(axis=1) if len(pn.columns) else pd.Series(dtype=float)
    etf = []
    for tk, name in ETFS.items():
        if tk in mk and mk[tk].dropna().size > 30:
            s = mk[tk].dropna()
            dd = (s / s.rolling(252, min_periods=20).max() - 1) * 100
            etf.append({"tk": tk, "name": name, "dd": _r(dd.iloc[-1], 1),
                        "r21": _r((s.iloc[-1] / s.iloc[-22] - 1) * 100, 1) if len(s) > 22 else None})

    # 亮灯(经验阈值,未回测)
    def sp_of(sid):
        return next((x for x in spreads if x["id"] == sid), {})
    H, I = sp_of("BAMLH0A0HYM2"), sp_of("BAMLC0A0CM")
    lights = [
        {"name": "高收益利差", "on": bool((H.get("v") or 0) >= 5 or (H.get("chg21") or 0) >= 0.75),
         "rule": "HY OAS ≥ 5% 或一个月走阔 ≥ 0.75 个百分点"},
        {"name": "投资级利差", "on": bool((I.get("v") or 0) >= 1.5 or (I.get("chg21") or 0) >= 0.25),
         "rule": "IG OAS ≥ 1.5% 或一个月走阔 ≥ 0.25 个百分点"},
        {"name": "债比股更慌", "on": bool(div and (div.get("gap") or 0) >= 1),
         "rule": "Baa 利差 z − VIX z ≥ 1(1 年滚动)"},
        {"name": "AI 借款人", "on": any((a["dd"] or 0) <= -35 and (a["vol"] or 0) >= 60 for a in ai),
         "rule": "ORCL 或 CRWV 回撤 ≥ 35% 且 60 日波动率 ≥ 60%"},
        {"name": "私募信贷", "on": bool(bdc_avg is not None and bdc_avg <= 0.9),
         "rule": "BDC 平均股价/净值 ≤ 0.90"},
    ]
    n_on = sum(x["on"] for x in lights)
    lv = ("平稳", "--loose") if n_on == 0 else ("局部紧张", "--semitight") if n_on <= 2 else ("信用收紧", "--tight")

    watch = {"from": WATCH_FROM, "to": WATCH_TO,
             "hy": H.get("since"), "ig": I.get("since"),
             "ai": [{"tk": a["tk"], "vol": a["vol_since"], "dd": a["dd_since"]} for a in ai],
             "bdc": _r(pn_avg.iloc[-1] - pn_avg[pn_avg.index <= pd.Timestamp(WATCH_FROM)].iloc[-1], 3)
             if len(pn_avg) and (pn_avg.index <= pd.Timestamp(WATCH_FROM)).any() else None}
    worse = sum([(watch["hy"] or 0) >= 0.3, (watch["ig"] or 0) >= 0.1,
                 any((a["vol"] or 0) >= 10 for a in watch["ai"]), (watch["bdc"] or 0) <= -0.03])
    watch["worse"] = int(worse)

    # 利差走势图:ICE 存档全部 + Baa 近 3 年
    sd = sp.index[sp.index >= sp.index[-1] - pd.DateOffset(years=3)]
    data = {
        "asof": sp.index[-1].strftime("%Y-%m-%d"),
        "level": lv[0], "color": lv[1], "n_on": n_on, "lights": lights,
        "spreads": spreads, "baa": baa_info, "div": div,
        "ai": ai, "qqq_vol": qqq_vol, "ai_dates": ai_dates, "ai_series": ai_series,
        "bdc": bdc, "bdc_avg": bdc_avg, "etf": etf,
        "pnav": {"dates": [d.strftime("%Y-%m-%d") for d in pn.index],
                 "avg": _ser(pn_avg, pn.index, 3), **{k: _ser(pn[k], pn.index, 3) for k in pn}},
        "chart": {"dates": [d.strftime("%Y-%m-%d") for d in sd],
                  **{sid: _ser(sp[sid], sd) for sid in sp}, "baa": _ser(baa, sd)},
        "watch": watch, "sources": status,
    }
    (out / "credit.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return data


def _f(v, nd=2, suf=""):
    return "—" if v is None else f"{v:.{nd}f}{suf}"


def _s(v, nd=2, suf=""):
    return "—" if v is None else f"{v:+.{nd}f}{suf}"


def report_lines(d: dict | None) -> list[str]:
    if not d:
        return []
    L = ["## 信用风险(只做观察)", "",
         f"- **总体**:{d['level']},5 盏灯亮 {d['n_on']} 盏(" + "、".join(x["name"] for x in d["lights"] if x["on"]) + ")。"
         if d["n_on"] else f"- **总体**:{d['level']},5 盏灯都没亮。"]
    L.append("- **公司债利差**:" + ";".join(
        f"{x['name']} {_f(x['v'])}%(一个月 {_s(x['chg21'])},3 年分位 {_f(x['pct3y'], 0)}%)" for x in d["spreads"]) + "。")
    b = d["baa"]
    if b["v"] is not None:
        L.append(f"- **Baa − 10 年美债**:{b['v']}%,{b['start']} 年以来分位 {_f(b['pct'], 0)}%。")
    v = d["div"]
    if v:
        L.append(f"- **债 vs 股恐慌**:Baa 利差 z {_s(v['baa_z'])},VIX z {_s(v['vix_z'])},差 {_s(v['gap'])}"
                 f"({'债市更紧张' if (v['gap'] or 0) >= 1 else '股市更紧张' if (v['gap'] or 0) <= -1 else '大致同步'})。")
    for a in d["ai"]:
        L.append(f"- **{a['name']}(股价代理,不是 CDS)**:离一年高点 {_f(a['dd'], 1, '%')},60 日波动率 {_f(a['vol'], 1, '%')}"
                 f"(一年中位 {_f(a['vol_1y'], 1, '%')}),近 3 个月相对 QQQ {_s(a['rel63'], 1, '%')}。")
    if d["bdc"]:
        L.append("- **私募信贷 BDC 股价/净值**:" + ";".join(f"{x['tk']} {_f(x['pnav'], 2)}(净值截至 {x['nav_end']})" for x in d["bdc"])
                 + f";平均 {_f(d['bdc_avg'], 2)}。")
    if d["etf"]:
        L.append("- **ETF 回撤**:" + ";".join(f"{x['name']} {_f(x['dd'], 1, '%')}" for x in d["etf"]) + "。")
    w = d["watch"]
    L.append(f"- **议息前观察点({w['from']} → {w['to']})**:HY {_s(w['hy'])},IG {_s(w['ig'])}"
             + "".join(f",{a['tk']} 波动率 {_s(a['vol'], 1)}" for a in w["ai"])
             + f",BDC 股价/净值 {_s(w['bdc'], 3)};4 项里 {w['worse']} 项在恶化。")
    L.append("")
    return L


# ---------------------------------------------------------------------------
# 页面部分
# ---------------------------------------------------------------------------
HTML = r"""
  <div class="card" id="crCard">
    <h2>信用风险:借钱的人在不在撤</h2>
    <div class="sub">股市常常最后知道。这里看债市和贷款人:公司债利差、债市和股市谁更慌、AI 基建的主要借款人、私募信贷。只做观察,不进仓位规则,亮灯阈值是经验值,没有回测。</div>
    <div class="hero" style="margin-top:12px">
      <div>
        <div class="sub" id="crAsof"></div>
        <div class="big" id="crNow"></div>
        <div style="margin-top:8px"><span class="badge" id="crLevel"></span></div>
      </div>
      <div class="bPil" id="crPil"></div>
    </div>
    <div class="note" id="crLights" style="margin-top:10px"></div>
    <h3 class="bH3">公司债利差(ICE,%)</h3>
    <div class="scroll"><table id="crSp"></table></div>
    <div id="cCrSp" class="chart" style="height:320px"></div>
    <div class="note" id="crBaa"></div>
    <h3 class="bH3">债市 vs 股市恐慌</h3>
    <div class="note" id="crDivTxt"></div>
    <div id="cCrDiv" class="chart" style="height:300px"></div>
    <h3 class="bH3">AI 基建借款人(股价代理,不是 CDS)</h3>
    <div class="note">甲骨文和 CoreWeave 的 CDS、单只债券价格没有免费接口。这里用股价离一年高点的回撤和 60 日年化波动率做代理:按 Merton 模型,股价波动越大、权益垫越薄,违约概率越高,所以它和 CDS 通常同向。真实 CDS 报价可以在新闻里核对。</div>
    <div class="scroll"><table id="crAi"></table></div>
    <div id="cCrAi" class="chart" style="height:300px"></div>
    <h3 class="bH3">私募信贷(BDC 股价 ÷ 每股净值)</h3>
    <div class="note">BDC 是上市的私募信贷基金,每季度公布净值(贷款按模型估值)。股价低于净值越多,说明市场越不信账面估值。净值来自 SEC 申报,按申报日生效,所以有 1–2 个月滞后。</div>
    <div class="scroll"><table id="crBdc"></table></div>
    <div id="cCrBdc" class="chart" style="height:280px"></div>
    <div class="note" id="crEtf"></div>
    <h3 class="bH3">12 月 9 日议息前观察点</h3>
    <div class="note" id="crWatch"></div>
    <details><summary>数据来源</summary><div class="note" id="crSrc"></div></details>
  </div>
"""

SCRIPT = r"""
<script>
(function(){
const card = document.getElementById("crCard");
const R = window.__CREDIT__;
if (!R){ card.style.display = "none"; return; }
const $ = id => document.getElementById(id);
const C = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const f = (v, n = 2, s = "") => v == null ? "—" : Number(v).toFixed(n) + s;
const sg = (v, n = 2, s = "") => v == null ? "—" : (v >= 0 ? "+" : "") + Number(v).toFixed(n) + s;
const bad = c => `color:${C("--tight")}`;

$("crAsof").textContent = `利差数据截至 ${R.asof}`;
$("crNow").textContent = `${R.n_on} / ${R.lights.length} 盏灯`;
$("crLevel").textContent = R.level; $("crLevel").style.background = C(R.color);
const H = R.spreads.find(x => x.id === "BAMLH0A0HYM2") || {}, I = R.spreads.find(x => x.id === "BAMLC0A0CM") || {};
const tiles = [
  ["高收益 OAS", f(H.v, 2, "%"), `一个月 ${sg(H.chg21)}`, H.state && H.state !== "正常"],
  ["投资级 OAS", f(I.v, 2, "%"), `一个月 ${sg(I.chg21)}`, I.state && I.state !== "正常"],
  ["债 z − VIX z", R.div ? sg(R.div.gap) : "—", "≥ 1 债市更慌", R.div && R.div.gap >= 1],
  ["BDC 股价/净值", f(R.bdc_avg, 2), "≤ 0.90 亮灯", R.bdc_avg != null && R.bdc_avg <= 0.9]];
$("crPil").innerHTML = tiles.map(([a, b, c, x]) => `<div>${a}<b style="color:${x ? C("--tight") : C("--ink")}">${b}</b><span>${c}</span></div>`).join("");
$("crLights").innerHTML = R.lights.map(l => `<span style="white-space:nowrap">${l.on ? "🔴" : "⚪"} ${l.name}</span>`).join(" · ") +
  "<br>" + R.lights.map(l => `${l.name}:${l.rule}`).join(";") + "。";

$("crSp").innerHTML = `<tr><th>评级</th><th>最新</th><th>一个月</th><th>三个月</th><th>3 年分位</th><th>3 年区间</th><th>状态</th></tr>` +
  R.spreads.map(x => `<tr><td>${x.name}</td><td><b>${f(x.v)}</b></td><td style="${x.chg21 > 0 ? bad() : ""}">${sg(x.chg21)}</td><td>${sg(x.chg63)}</td><td>${f(x.pct3y, 0, "%")}</td><td style="white-space:nowrap">${f(x.min3y)}–${f(x.max3y)}</td><td>${x.state || "—"}</td></tr>`).join("");
const b = R.baa;
$("crBaa").textContent = b.v == null ? "" : `穆迪 Baa 公司债 − 10 年美债:${b.v}%,在 ${b.start} 年以来处于 ${f(b.pct, 0)}% 分位(越低越宽松)。ICE 指数在 FRED 只能拿到近 3 年,所以长历史位置看这条。压力线:HY 5% 偏紧、8% 危机;IG 1.5% 偏紧、2.5% 危机。`;

const lay = (extra) => Object.assign({paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: {color: C("--ink"), size: 12},
  margin: {l: 44, r: 44, t: 12, b: 30}, hovermode: "x unified", legend: {orientation: "h", y: -0.15},
  xaxis: {type: "date", gridcolor: C("--grid"), linecolor: C("--line")}, yaxis: {gridcolor: C("--grid")}}, extra || {});
const cfg = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"]};
const ln = (x, y, name, col, ax, w = 1.6, dash) => ({x, y, name, type: "scatter", mode: "lines", yaxis: ax, connectgaps: true,
  line: {color: C(col), width: w, dash}, hovertemplate: name + " %{y:.2f}<extra></extra>"});
if (window.Plotly){
  const X = R.chart.dates;
  Plotly.newPlot("cCrSp", [
    ln(X, R.chart.BAMLH0A0HYM2, "高收益 HY", "--p3"), ln(X, R.chart.BAMLH0A1HYBB, "BB", "--p2", undefined, 1.2),
    ln(X, R.chart.BAMLC0A4CBBB, "BBB(右轴)", "--p4", "y2", 1.2), ln(X, R.chart.BAMLC0A0CM, "投资级 IG(右轴)", "--p1", "y2"),
    ln(X, R.chart.baa, "Baa−10 年(右轴)", "--neutral", "y2", 1.2, "dot")].filter(t => Array.isArray(t.y) && t.y.some(v => v != null)),
    lay({yaxis: {gridcolor: C("--grid"), ticksuffix: "%", title: {text: "HY / BB"}},
         yaxis2: {overlaying: "y", side: "right", showgrid: false, ticksuffix: "%", title: {text: "IG / BBB"}}}), cfg);
  if (R.div && R.div.dates){
    const D = R.div;
    Plotly.newPlot("cCrDiv", [ln(D.dates, D.s.baa, "Baa 利差 z", "--p3"), ln(D.dates, D.s.vix, "VIX z", "--p1"),
      Object.assign(ln(D.dates, D.s.gap, "差(债 − 股)", "--p4", undefined, 1, "dot"), {})],
      lay({shapes: [{type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: {color: C("--tight"), width: 1, dash: "dash"}}]}), cfg);
  }
  if (R.ai_dates.length){
    const tr = [];
    const cols = {ORCL: "--p3", CRWV: "--p2", QQQ: "--neutral"};
    Object.entries(R.ai_series).forEach(([k, v]) => {
      tr.push(ln(R.ai_dates, v.dd, `${k} 回撤`, cols[k] || "--p4", undefined, k === "QQQ" ? 1 : 1.6));
      tr.push(ln(R.ai_dates, v.vol, `${k} 波动率(右轴)`, cols[k] || "--p4", "y2", 1, "dot"));
    });
    Plotly.newPlot("cCrAi", tr, lay({yaxis: {gridcolor: C("--grid"), ticksuffix: "%", title: {text: "离一年高点"}},
      yaxis2: {overlaying: "y", side: "right", showgrid: false, ticksuffix: "%", title: {text: "60 日波动率"}}}), cfg);
  }
  if (R.pnav.dates.length){
    const P = R.pnav, pc = ["--p1", "--p2", "--p4", "--p5"];
    const tr = Object.keys(P).filter(k => k !== "dates" && k !== "avg").map((k, i) => ln(P.dates, P[k], k, pc[i % 4], undefined, 1));
    tr.push(ln(P.dates, P.avg, "平均", "--ink", undefined, 2.2));
    Plotly.newPlot("cCrBdc", tr, lay({shapes: [{type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: {color: C("--neutral"), width: 1}},
      {type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.9, y1: 0.9, line: {color: C("--tight"), width: 1, dash: "dash"}}]}), cfg);
  } else $("cCrBdc").style.display = "none";
}
const D = R.div;
$("crDivTxt").innerHTML = !D || D.gap == null ? "数据不足。" :
  `两者各自和过去一年比(z 分数,0 是一年平均,+1 是高出一个标准差)。平时同涨同跌;如果债市 z 明显高于 VIX z,说明借钱的人比炒股的人更早紧张,这就是"信用先于股票"。` +
  `<br>现在:Baa 利差 z <b>${sg(D.baa_z)}</b>,高收益 z ${sg(D.hy_z)},投资级 z ${sg(D.ig_z)},VIX z <b>${sg(D.vix_z)}</b>,差 <b style="${D.gap >= 1 ? bad() : ""}">${sg(D.gap)}</b>` +
  `(${D.gap >= 1 ? "债市更慌" : D.gap <= -1 ? "股市更慌,债市还算平静" : "大致同步"})。` +
  (D.fwd ? `<br>粗看历史(2003 年起):差 > 1 的 ${D.fwd.n} 个交易日之后 3 个月,SPY 平均 ${sg(D.fwd.hit, 1, "%")},全部日子平均 ${sg(D.fwd.base, 1, "%")},下跌占比 ${f(D.fwd.neg, 0, "%")}。样本重叠,只当参考。` : "");
$("crAi").innerHTML = `<tr><th>公司</th><th>股价</th><th>离一年高点</th><th>60 日波动率</th><th>一年中位</th><th>3 个月相对 QQQ</th></tr>` +
  R.ai.map(a => `<tr><td>${a.name}</td><td>${f(a.px)}</td><td style="${a.dd <= -35 ? bad() : ""}">${f(a.dd, 1, "%")}</td><td style="${a.vol >= 60 ? bad() : ""}">${f(a.vol, 1, "%")}</td><td>${f(a.vol_1y, 1, "%")}</td><td>${sg(a.rel63, 1, "%")}</td></tr>`).join("") +
  (R.qqq_vol != null ? `<tr><td>对照:QQQ</td><td></td><td></td><td>${f(R.qqq_vol, 1, "%")}</td><td></td><td></td></tr>` : "");
$("crBdc").innerHTML = R.bdc.length ? `<tr><th>BDC</th><th>股价</th><th>每股净值</th><th>净值截至</th><th>股价/净值</th><th>一年中位</th></tr>` +
  R.bdc.map(x => `<tr><td>${x.tk}</td><td>${f(x.px)}</td><td>${f(x.nav)}</td><td style="white-space:nowrap">${x.nav_end}</td><td style="${x.pnav <= 0.9 ? bad() : ""}"><b>${f(x.pnav, 2)}</b></td><td>${f(x.pnav_1y, 2)}</td></tr>`).join("") +
  `<tr><td>平均</td><td></td><td></td><td></td><td><b>${f(R.bdc_avg, 2)}</b></td><td></td></tr>` : "<tr><td>BDC 净值暂时没抓到(SEC 接口失败),见数据来源。</td></tr>";
$("crEtf").textContent = R.etf.length ? "ETF 离一年高点:" + R.etf.map(x => `${x.name} ${f(x.dd, 1, "%")}(一个月 ${sg(x.r21, 1, "%")})`).join(";") + "。" : "";
const W = R.watch;
$("crWatch").innerHTML = `从 ${W.from} 到 ${W.to}(FOMC 决议日)这段,看信用是不是在议息前继续恶化。到现在的变化:高收益 OAS ${sg(W.hy)} 个百分点,投资级 ${sg(W.ig)}` +
  W.ai.map(a => `,${a.tk} 波动率 ${sg(a.vol, 1)} 个百分点、回撤 ${sg(a.dd, 1)}`).join("") + `,BDC 股价/净值 ${sg(W.bdc, 3)}。` +
  `<br>4 项里 <b>${W.worse}</b> 项在恶化(HY 走阔 ≥ 0.3、IG 走阔 ≥ 0.1、AI 波动率升 ≥ 10、BDC 下降 ≥ 0.03)。2 项以上同时恶化,议息会上偏鹰的表态更容易被放大。`;
$("crSrc").innerHTML = Object.values(R.sources).map(s => `${s.ok ? "✓" : "✗"} ${s.src}(${s.note})`).join(";") +
  ";股价来自 Yahoo(market.csv;BDC 用未复权收盘价,其余用复权价)。";
})();
</script>
"""


def page(out: Path) -> tuple[str, str]:
    p = out / "credit.json"
    data = p.read_text(encoding="utf-8") if p.exists() else "null"
    return HTML, f"<script>window.__CREDIT__ = {data};</script>" + SCRIPT


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "output"))
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    print("\n".join(report_lines(run(Path(a.out), a.offline)) or ["没有数据"]))
