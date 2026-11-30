"""观察指标:回购管道分档、反抽体检、跨资产砍仓检测、事件日历、券商融资余额。

这些指标来自对外部分析(视频)的对比讨论,只做展示和预警,**不进仓位规则**。
它们的历史检验在 backtest/research.py,结果见 output/research_summary.md。
"""
from __future__ import annotations

import io
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# 回购管道分档(SOFR − IORB,BP)
# ---------------------------------------------------------------------------
PIPE_TIERS = [  # (上限, 名称, 颜色变量)
    (0, "宽松(低于 IORB)", "--loose"),
    (3, "正常", "--neutral"),
    (5, "偏紧", "--semitight"),
    (10, "紧张", "--tight"),
    (float("inf"), "瘫痪", "--tight"),
]


def pipe_tier(bp: float) -> tuple[str, str]:
    if pd.isna(bp):
        return "无数据", "--neutral"
    for hi, name, color in PIPE_TIERS:
        if (bp <= 0) if hi == 0 else (bp < hi):
            return name, color
    return PIPE_TIERS[-1][1], PIPE_TIERS[-1][2]


# 原始序列 -> 衍生列,用来标注每个指标的最新数据日期
ASOF_SRC = {
    "reserves": "WRESBAL", "reserves_chg": "WRESBAL", "fed_assets": "WALCL", "net_liq": "WALCL",
    "tga": "TGA_DAILY", "tga_chg": "TGA_DAILY", "rrp": "RRPONTSYD", "fed_bills_chg": "WSHOBL",
    "sofr_iorb": "SOFR", "sofr99_iorb": "SOFR99", "tgcr_rrp": "TGCR", "srf": "RPONTSYD",
    "ccc_oas": "BAMLH0A3HYC", "ccc_yield": "BAMLH0A3HYCEY", "hy_oas": "BAMLH0A0HYM2", "ig_oas": "BAMLC0A0CM",
    "ccc_bb_gap": "BAMLH0A1HYBB", "ccc_cost_approx": "BAMLH0A3HYC", "ust5": "DGS5",
    "core_pce_yoy": "PCEPILFE", "real_policy_rate": "PCEPILFE", "tips5": "DFII5", "tips10": "DFII10",
    "ust2_chg": "DGS2", "term_premium": "THREEFYTP10", "vix": "VIXCLS", "usd_chg": "DTWEXBGS",
    "usdjpy": "DEXJPUS", "usdjpy_chg": "DEXJPUS", "nfci": "NFCI", "stlfsi": "STLFSI4",
    "baa_spread": "BAA10Y", "hyg_ief": "HYG_IEF", "ofr_fsi": "OFR_FSI", "dvp_iorb": "OFR_DVP_RATE", "dvp_vol": "OFR_DVP_VOL",
}


def asof_dates(raw: pd.DataFrame) -> dict[str, str]:
    out = {}
    for k, src in ASOF_SRC.items():
        if src in raw and raw[src].notna().any():
            out[k] = raw[src].dropna().index.max().strftime("%Y-%m-%d")
    return out


def _last(s: pd.Series):
    s = s.dropna()
    return (s.index[-1], float(s.iloc[-1])) if len(s) else (None, float("nan"))


def _not_new_high(s: pd.Series, n: int = 20) -> tuple[bool | None, float, float, str | None]:
    """最新值是否不高于此前 n 个观测的最高值。返回 (是否通过, 最新值, 前高, 日期)。"""
    s = s.dropna()
    if len(s) < n + 1:
        return None, float("nan"), float("nan"), None
    prev = float(s.iloc[-n - 1:-1].max())
    v = float(s.iloc[-1])
    return v <= prev, v, prev, s.index[-1].strftime("%Y-%m-%d")


def load_market(out: Path) -> pd.DataFrame:
    p = out / "market.csv"
    return pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else pd.DataFrame()


def best_vix(raw: pd.DataFrame, m: pd.DataFrame) -> pd.Series:
    """FRED 的 VIX 通常滞后 1–2 天;Yahoo 有当天收盘就用它补上最新几天。"""
    fred = raw["VIXCLS"].dropna() if "VIXCLS" in raw else pd.Series(dtype=float)
    yah = m["VIX_Y"].dropna() if "VIX_Y" in m else pd.Series(dtype=float)
    return fred.combine_first(yah).sort_index()


def streak_above(raw_bp: pd.Series) -> int:
    n = 0
    for v in raw_bp.dropna()[::-1]:
        if v > 0:
            n += 1
        else:
            break
    return n


# ---------------------------------------------------------------------------
# 跨资产砍仓检测(黄金 vs 纳指)
# ---------------------------------------------------------------------------
DD_THRESH = -0.01     # 同日双跌:黄金、纳指各跌超 1%
CORR_HI = 0.5         # 20 日收益相关性高于 0.5 视为“同涨同跌”
QUADRANTS = {
    (True, True): ("同涨", "砍仓压力暂停;只能说明是反抽还是回暖,要看管道和信用"),
    (False, True): ("股跌金稳", "周期或基本面问题,不是流动性挤兑"),
    (True, False): ("股涨金跌", "风险偏好回升,资金从避险资产流出"),
    (False, False): ("同跌", "无差别砍仓的特征:为补保证金先卖最好卖的"),
}


def cross_asset(m: pd.DataFrame, tips10: pd.Series) -> dict | None:
    if not {"GLD", "QQQ"} <= set(m.columns):
        return None
    px = m[["GLD", "QQQ"]].dropna()
    if len(px) < 30:
        return None
    r = px.pct_change().dropna()
    corr = r["GLD"].rolling(20).corr(r["QQQ"])
    both = (r["GLD"] < DD_THRESH) & (r["QQQ"] < DD_THRESH)
    dd20 = int(both.iloc[-20:].sum())
    r5 = px.iloc[-1] / px.iloc[-6] - 1
    quad = QUADRANTS[(bool(r5["QQQ"] >= 0), bool(r5["GLD"] >= 0))]
    t = tips10.dropna()
    tips_chg = float((t.iloc[-1] - t.iloc[-6]) * 100) if len(t) > 6 else float("nan")
    diverge = pd.notna(tips_chg) and tips_chg < 0 and r5["GLD"] < -0.02
    hist = corr.iloc[-520:]
    return {
        "date": px.index[-1].strftime("%Y-%m-%d"),
        "corr20": round(float(corr.iloc[-1]), 2),
        "dd20": dd20,
        "dd_days": [d.strftime("%Y-%m-%d") for d in both.iloc[-20:][both.iloc[-20:]].index],
        "qqq5": round(float(r5["QQQ"]), 4), "gld5": round(float(r5["GLD"]), 4),
        "quadrant": quad[0], "quadrant_note": quad[1],
        "tips10_5d_bp": None if pd.isna(tips_chg) else round(tips_chg, 0),
        "gold_rate_diverge": bool(diverge),
        "alarm": bool((corr.iloc[-1] > CORR_HI and dd20 >= 2) or (quad[0] == "同跌" and dd20 >= 2)),
        "hist": {"dates": [d.strftime("%Y-%m-%d") for d in hist.index],
                 "corr20": [None if pd.isna(v) else round(float(v), 3) for v in hist]},
    }


# ---------------------------------------------------------------------------
# 事件日历
# ---------------------------------------------------------------------------
# FOMC 议息日(决议当天)。来源:美联储官网 https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
# (2026-11-18 核对)。2027 年按 2026-11-12 修订版日程,10 月 26-27 日为不做决议的战略会议,所以不列。
# 维护:美联储每年年中前后公布次年日程,公布后把新日期追加到末尾;仪表盘的择时配置图会把未来约 3 个月内的
# 会议画成问号,日程不够覆盖时图下会提示更新。FOMC_SEP 是带经济预测(点阵图)的会议,官网标星号的才填。
FOMC = ["2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28",
        "2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15",
        "2027-11-17", "2028-01-26"]
FOMC_SEP = {"2026-03-18", "2026-06-17", "2026-09-16", "2026-12-09"}
# 其他已知事件(需要人工维护)
KNOWN = {
    "2026-11-26": "感恩节休市",
    "2026-11-27": "感恩节次日,美股半天",
    "2026-12-11": "纽约联储公布下一期购债计划(11/16–12/11 期 RMP 为零,看是否恢复)",
    "2026-12-24": "平安夜,美股半天",
    "2026-12-25": "圣诞节休市",
    "2027-01-01": "元旦休市",
}


def third_friday(y: int, m: int) -> date:
    d = date(y, m, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def events(days: int = 30, today: date | None = None) -> dict[date, list[str]]:
    today = today or date.today()
    end = today + timedelta(days=days)
    ev: dict[date, list[str]] = {}
    add = lambda d, t: ev.setdefault(d, []).append(t) if today <= d <= end else None  # noqa: E731
    for s in FOMC:
        add(date.fromisoformat(s), "FOMC 议息决议")
    for s, t in KNOWN.items():
        add(date.fromisoformat(s), t)
    for y in (today.year, today.year + 1):
        for mth in range(1, 13):
            tf = third_friday(y, mth)
            add(tf, "月度期权到期" + ("(季度到期,量大)" if mth in (3, 6, 9, 12) else ""))
            me = (pd.Timestamp(y, mth, 1) + pd.offsets.BMonthEnd(0)).date()
            add(me, "年末" if mth == 12 else "季末" if mth in (3, 6, 9) else "月末")
        for mth in (1, 3, 4, 6, 9, 12):
            add(date(y, mth, 15), "缴税日")
    return ev


def fetch_maturities(days: int = 30) -> pd.Series:
    """未来 N 天每天到期的国债金额(十亿美元,按拍卖记录加总,约数)。"""
    today = date.today()
    end = today + timedelta(days=days)
    r = requests.get("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query",
                     params={"filter": f"maturity_date:gte:{today.isoformat()},maturity_date:lte:{end.isoformat()}",
                             "fields": "maturity_date,cusip,offering_amt", "page[size]": 10000}, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json().get("data", []))
    if df.empty:
        return pd.Series(dtype=float)
    df["maturity_date"] = pd.to_datetime(df["maturity_date"], errors="coerce")
    df["offering_amt"] = pd.to_numeric(df["offering_amt"].replace({"null": None}), errors="coerce")
    df = df.drop_duplicates()
    return df.groupby("maturity_date")["offering_amt"].sum() / 1e9


# ---------------------------------------------------------------------------
# FINRA 券商融资余额(月度,约滞后 3 周)
# ---------------------------------------------------------------------------
FINRA_PAGE = "https://www.finra.org/finra-data/browse-catalog/industry-snapshot/margin-statistics"
# 页面链接常由脚本生成,抓不到时按历史上用过的固定地址依次尝试
FINRA_XLSX = ["https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx",
              "https://www.finra.org/sites/default/files/margin-statistics.xlsx"]


def fetch_margin(cache: Path) -> pd.Series:
    path = cache / "FINRA_MARGIN.csv"
    try:
        h = {"User-Agent": "Mozilla/5.0"}
        page = requests.get(FINRA_PAGE, headers=h, timeout=30).text
        links = re.findall(r'["\'(]([^"\'()]*margin[^"\'()]*\.xlsx)', page, flags=re.I)
        cands = [u if u.startswith("http") else "https://www.finra.org" + u for u in links] + FINRA_XLSX
        x, errs = None, []
        for url in dict.fromkeys(cands):
            try:
                rr = requests.get(url, headers=h, timeout=60)
                rr.raise_for_status()
                for hdr in range(5):  # 表头前可能有标题行
                    x = pd.read_excel(io.BytesIO(rr.content), sheet_name=0, header=hdr)
                    if any("debit" in str(c).lower() for c in x.columns):
                        break
                break
            except Exception as e:  # noqa: BLE001
                errs.append(f"{url}: {e}")
        if x is None:
            raise RuntimeError("; ".join(errs)[:500])
        dcol = next(c for c in x.columns if "month" in str(c).lower() or "date" in str(c).lower())
        vcol = next(c for c in x.columns if "debit" in str(c).lower() and "margin" in str(c).lower())
        s = pd.Series(pd.to_numeric(x[vcol], errors="coerce").values,
                      index=pd.to_datetime(x[dcol].astype(str), errors="coerce")).dropna()
        s = s[s.index.notna()].sort_index()
        s = s[~s.index.duplicated(keep="last")]
        if s.empty:
            raise RuntimeError("解析结果为空")
        cache.mkdir(parents=True, exist_ok=True)
        s.rename("margin_debit_mn").to_csv(path, header=True)
        return s
    except Exception as e:  # noqa: BLE001
        print(f"[警告] FINRA 融资余额获取失败,尝试用缓存: {e}", file=sys.stderr)
        if path.exists():
            return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        return pd.Series(dtype=float)


def margin_summary(s: pd.Series) -> dict | None:
    s = s.dropna()
    if len(s) < 13:
        return None
    v, peak = float(s.iloc[-1]), float(s.max())
    return {"month": s.index[-1].strftime("%Y-%m"), "value_bn": round(v / 1e3, 0),
            "yoy": round(v / float(s.iloc[-13]) - 1, 4), "from_peak": round(v / peak - 1, 4),
            "peak_month": s.idxmax().strftime("%Y-%m")}


# ---------------------------------------------------------------------------
# 信用与股市背离("2007 式背离",参考 SunFish98/MacroDashboard 的信用监测)
# ---------------------------------------------------------------------------
DIV_BAA_BP = 30      # Baa 利差 3 个月(63 个交易日)走阔至少 30BP
DIV_NEAR_HIGH = 0.97  # 同时 SPY 在一年最高点 3% 以内
DIV_HY5_BP = 50      # 短期版:高收益 OAS 5 日走阔超过 50BP,而 QQQ 5 日不跌


def divergence(f: pd.DataFrame, m: pd.DataFrame) -> dict | None:
    """信用在变差、股市却在高位:2007 年 6–10 月就是这样,利差走阔了几个月,标普 10 月才见顶。"""
    if m.empty or "SPY" not in m or "baa_spread" not in f:
        return None
    spy = m["SPY"].dropna()
    if len(spy) < 260:
        return None
    hi = spy.rolling(252, min_periods=200).max()
    near = float(spy.iloc[-1] / hi.iloc[-1])
    baa = f["baa_spread"].dropna()
    baa63 = (baa.iloc[-1] - baa.iloc[-64]) * 100 if len(baa) > 64 else float("nan")

    def chg(c, n, scale=100.0):
        x = f[c].dropna() if c in f else pd.Series(dtype=float)
        return round(float((x.iloc[-1] - x.iloc[-1 - n]) * scale), 0) if len(x) > n else None

    hy63, hy5 = chg("hy_oas", 63), chg("hy_oas", 5)
    hi_ief = f["hyg_ief"].dropna() if "hyg_ief" in f else pd.Series(dtype=float)
    hyg63 = round(float(hi_ief.iloc[-1] / hi_ief.iloc[-64] - 1), 4) if len(hi_ief) > 64 else None
    q = m["QQQ"].dropna() if "QQQ" in m else pd.Series(dtype=float)
    qqq5 = round(float(q.iloc[-1] / q.iloc[-6] - 1), 4) if len(q) > 6 else None
    long_ = pd.notna(baa63) and baa63 >= DIV_BAA_BP and near >= DIV_NEAR_HIGH
    short = hy5 is not None and qqq5 is not None and hy5 >= DIV_HY5_BP and qqq5 >= 0
    return {"date": spy.index[-1].strftime("%Y-%m-%d"), "spy_vs_high": round(near - 1, 4),
            "baa63_bp": None if pd.isna(baa63) else round(float(baa63), 0), "hy63_bp": hy63, "hy5_bp": hy5,
            "hyg_ief63": hyg63, "qqq5": qqq5, "long": bool(long_), "short": bool(short), "alarm": bool(long_ or short),
            "rule": f"Baa 利差 3 个月走阔 ≥ {DIV_BAA_BP}BP 且 SPY 距一年高点不到 {round((1 - DIV_NEAR_HIGH) * 100)}%;"
                    f"短期版:高收益 OAS 5 日走阔 ≥ {DIV_HY5_BP}BP 且 QQQ 5 日不跌"}


def divergence_alert(d: dict | None) -> str | None:
    if not d or not d["alarm"]:
        return None
    if d["long"]:
        return (f"信用与股市背离(2007 式):Baa 利差 3 个月走阔 {d['baa63_bp']:+.0f}BP,"
                f"SPY 仍在一年高点 {abs(d['spy_vs_high']):.1%} 以内")
    return f"信用与股市短期背离:高收益 OAS 5 日走阔 {d['hy5_bp']:+.0f}BP,QQQ 5 日 {d['qqq5']:+.1%}"


# ---------------------------------------------------------------------------
# 逆回购缓冲状态(参考 cvalienteDS/fed-liquidity-monitor 的 RRP 耗尽判定)
# ---------------------------------------------------------------------------
RRP_EMPTY_BN = 100   # 逆回购低于 1000 亿美元 = 缓冲耗尽


def _tga_pass_through(f: pd.DataFrame, since: str = "2009-01-01") -> dict:
    """按周数据回归:TGA 4 周变化 1 美元,准备金和逆回购各变多少(控制联储总资产变化)。按当时的逆回购余额分组。"""
    import numpy as np
    w = f[["reserves", "tga", "rrp", "fed_assets"]].resample("W-WED").last().dropna()
    d = w.diff(4).dropna()
    rr = w["rrp"].shift(4).reindex(d.index)
    out = {}
    for key, mask in (("empty", rr < RRP_EMPTY_BN), ("buffer", rr >= RRP_EMPTY_BN)):
        x = d[mask & (d.index >= since)]
        if len(x) < 30:
            continue
        X = np.c_[x["tga"], x["fed_assets"], np.ones(len(x))]
        res = np.linalg.lstsq(X, x["reserves"], rcond=None)[0][0]
        rrp = np.linalg.lstsq(X, x["rrp"], rcond=None)[0][0]
        out[key] = {"reserves": round(float(res), 2), "rrp": round(float(rrp), 2), "weeks": int(len(x))}
    return out


def rrp_regime(f: pd.DataFrame) -> dict | None:
    """逆回购还有没有余额替准备金挡住 TGA 回补。耗尽以后,财政部多收的每一块钱几乎都直接从银行准备金里抽走。"""
    if "rrp" not in f or f["rrp"].dropna().empty:
        return None
    rrp = f["rrp"].dropna()
    now = float(rrp.iloc[-1])
    empty = now < RRP_EMPTY_BN
    flip = rrp[(rrp < RRP_EMPTY_BN) != empty]
    since = (rrp.index[rrp.index > flip.index[-1]][0] if len(flip) else rrp.index[0])
    tga_chg = f["tga_chg"].dropna() if "tga_chg" in f else pd.Series(dtype=float)
    pt = _tga_pass_through(f)
    k = pt.get("empty" if empty else "buffer", {}).get("reserves")
    t4 = round(float(tga_chg.iloc[-1]), 0) if len(tga_chg) else None
    return {"date": rrp.index[-1].strftime("%Y-%m-%d"), "rrp_bn": round(now, 1), "empty": bool(empty),
            "line_bn": RRP_EMPTY_BN, "since": since.strftime("%Y-%m-%d"), "days": int((rrp.index[-1] - since).days),
            "tga_chg_bn": t4, "reserve_hit_bn": None if k is None or t4 is None else round(k * t4, 0),
            "pass_through": pt}


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def compute(f: pd.DataFrame, raw: pd.DataFrame, out: Path, offline: bool = False) -> dict:
    m = load_market(out)
    sofr_bp = ((raw.get("SOFR") - raw.get("IORB")) * 100).dropna() if {"SOFR", "IORB"} <= set(raw) else pd.Series(dtype=float)
    sofr_bp = sofr_bp.round(0)
    d_pipe, bp = _last(sofr_bp)
    tier, color = pipe_tier(bp)
    vix = best_vix(raw, m)
    ccc = raw["BAMLH0A3HYC"].dropna() if "BAMLH0A3HYC" in raw else pd.Series(dtype=float)
    v_ok, v_now, v_prev, v_date = _not_new_high(vix)
    c_ok, c_now, c_prev, c_date = _not_new_high(ccc)
    conds = [
        {"name": "回购管道没恶化:SOFR − IORB < 3BP", "ok": None if pd.isna(bp) else bool(bp < 3),
         "value": f"{bp:.0f}BP" if pd.notna(bp) else "—", "date": d_pipe.strftime("%Y-%m-%d") if d_pipe is not None else None},
        {"name": "恐慌没创新高:VIX 不高于前 20 日最高收盘", "ok": v_ok,
         "value": f"{v_now:.2f}(前高 {v_prev:.2f})" if v_ok is not None else "—", "date": v_date},
        {"name": "垃圾债没创新高:CCC OAS 不高于前 20 日最高", "ok": c_ok,
         "value": f"{c_now:.2f}%(前高 {c_prev:.2f}%)" if c_ok is not None else "—", "date": c_date},
    ]
    passed = sum(1 for c in conds if c["ok"])
    srf5 = float(f["srf"].iloc[-5:].max()) if "srf" in f else float("nan")
    hist = sofr_bp.iloc[-260:]
    margin = None if offline else margin_summary(fetch_margin(out / "cache"))
    if offline and (out / "cache" / "FINRA_MARGIN.csv").exists():
        margin = margin_summary(pd.read_csv(out / "cache" / "FINRA_MARGIN.csv", index_col=0, parse_dates=True).iloc[:, 0])
    try:
        mats = pd.Series(dtype=float) if offline else fetch_maturities(30)
    except Exception as e:  # noqa: BLE001
        print(f"[警告] 到期数据获取失败: {e}", file=sys.stderr)
        mats = pd.Series(dtype=float)
    return {
        "pipe": {"bp": None if pd.isna(bp) else bp, "date": d_pipe.strftime("%Y-%m-%d") if d_pipe is not None else None,
                 "tier": tier, "color": color, "streak": streak_above(sofr_bp),
                 "sofr99": None if pd.isna(f["sofr99_iorb"].dropna().iloc[-1]) else round(float(f["sofr99_iorb"].dropna().iloc[-1]), 0),
                 "srf5": round(srf5, 2),
                 "hist": {"dates": [d.strftime("%Y-%m-%d") for d in hist.index], "bp": [float(v) for v in hist]}},
        "rebound": {"conds": conds, "passed": passed, "total": len(conds)},
        "cross": cross_asset(m, raw["DFII10"] if "DFII10" in raw else pd.Series(dtype=float)),
        "vix_latest": {"value": None if pd.isna(vix.iloc[-1]) else round(float(vix.iloc[-1]), 2),
                       "date": vix.index[-1].strftime("%Y-%m-%d")} if len(vix) else None,
        "margin": margin,
        "maturities": {d.strftime("%Y-%m-%d"): round(float(v), 1) for d, v in mats.items()},
        "gears": _gears(f, raw, m, vix),
        "diverge": divergence(f, m),
        "rrp_regime": rrp_regime(f),
    }


def _gears(f, raw, m, vix):
    try:
        import gears
        return gears.compute(f, raw, m, vix)
    except Exception as e:  # noqa: BLE001
        print(f"[警告] 传动图计算失败: {e}", file=sys.stderr)
        return None


def report_lines(w: dict, research_note: str | None = None) -> list[str]:
    L = ["## 观察指标(未经回测验证,不进仓位规则)", ""]
    p = w["pipe"]
    L.append(f"- **回购管道**:SOFR − IORB = {p['bp'] if p['bp'] is not None else '—'}BP({p['date']}),"
             f"分档「{p['tier']}」;已连续 {p['streak']} 天高于 IORB;SOFR99 − IORB {p['sofr99']}BP;SRF 近 5 日最高 {p['srf5']} 十亿美元。")
    L.append("  分档:≤0 宽松 / 0–3 正常 / 3–5 偏紧 / 5–10 紧张 / ≥10 瘫痪。")
    rb = w["rebound"]
    L.append(f"- **反抽体检**:满足 {rb['passed']}/{rb['total']} 条")
    for c in rb["conds"]:
        mark = "—" if c["ok"] is None else ("✓" if c["ok"] else "✗")
        L.append(f"  - {mark} {c['name']}:{c['value']}({c['date'] or '无数据'})")
    x = w.get("cross")
    if x:
        L.append(f"- **跨资产砍仓检测**({x['date']}):GLD 与 QQQ 20 日收益相关 {x['corr20']:+.2f};"
                 f"近 20 日同日双跌(各跌超 1%){x['dd20']} 天;近 5 日 QQQ {x['qqq5']:+.1%}、GLD {x['gld5']:+.1%} →「{x['quadrant']}」:{x['quadrant_note']}。"
                 + (f" 10 年 TIPS 5 日变化 {x['tips10_5d_bp']:+.0f}BP。" if x['tips10_5d_bp'] is not None else "")
                 + (" **黄金在实际利率下降时下跌,疑似被砍仓。**" if x["gold_rate_diverge"] else "")
                 + (" **砍仓警报。**" if x["alarm"] else ""))
    else:
        L.append("- **跨资产砍仓检测**:缺少 GLD 价格数据")
    if w.get("vix_latest"):
        L.append(f"- 最新 VIX(含 Yahoo 当日收盘):{w['vix_latest']['value']}({w['vix_latest']['date']})")
    mg = w.get("margin")
    if mg:
        L.append(f"- **券商融资余额(FINRA,月度)**:{mg['month']} 为 {mg['value_bn']:,.0f} 十亿美元,"
                 f"同比 {mg['yoy']:+.1%},距 {mg['peak_month']} 峰值 {mg['from_peak']:+.1%}。")
    dv = w.get("diverge")
    if dv:
        L.append(f"- **信用与股市背离**({dv['date']}):Baa 利差 3 个月 {dv['baa63_bp']:+.0f}BP"
                 + (f",高收益 OAS 3 个月 {dv['hy63_bp']:+.0f}BP、5 日 {dv['hy5_bp']:+.0f}BP" if dv['hy63_bp'] is not None else "")
                 + (f",HYG/IEF 3 个月 {dv['hyg_ief63']:+.1%}" if dv['hyg_ief63'] is not None else "")
                 + f";SPY 距一年高点 {dv['spy_vs_high']:+.1%}。"
                 + ("**背离警报。**" if dv["alarm"] else "未触发。") + f"规则:{dv['rule']}。")
    rg = w.get("rrp_regime")
    if rg:
        pt = rg["pass_through"]
        L.append(f"- **逆回购缓冲**({rg['date']}):逆回购 {rg['rrp_bn']:,.1f} 十亿美元,"
                 + (f"**缓冲已耗尽**(低于 {rg['line_bn']} 十亿,自 {rg['since']} 起 {rg['days']} 天)" if rg["empty"]
                    else f"还有缓冲(自 {rg['since']} 起高于 {rg['line_bn']} 十亿)")
                 + (f";TGA 4 周 {rg['tga_chg_bn']:+,.0f} 十亿,按历史关系对应准备金约 {rg['reserve_hit_bn']:+,.0f} 十亿" if rg["reserve_hit_bn"] is not None else "")
                 + "。" + (f"2009 年以来:逆回购耗尽时 TGA 每增加 1 美元,4 周内准备金平均减少 {-pt['empty']['reserves']:.2f} 美元、逆回购减少 {-pt['empty']['rrp']:.2f};"
                          f"有缓冲时准备金减少 {-pt['buffer']['reserves']:.2f}、逆回购吸收 {-pt['buffer']['rrp']:.2f}(控制了联储总资产变化)。"
                          if {"empty", "buffer"} <= set(pt) else ""))
    if w.get("gears"):
        import gears
        g = gears.report_line(w["gears"])
        if g:
            L.append(g)
    if research_note:
        L.append(f"- {research_note}")
    L.append("")
    return L


def calendar_rows(cal: pd.DataFrame, w: dict | None, days: int = 30) -> list[dict]:
    """把国债结算、到期、FOMC、期权到期、缴税日、月末等合并成一张日历。"""
    ev = events(days)
    mats = (w or {}).get("maturities", {}) or {}
    cmap = {r.issue_date.date(): r for r in cal.itertuples()} if not cal.empty else {}
    out = []
    for d in sorted(set(ev) | set(cmap) | {date.fromisoformat(k) for k in mats}):
        r = cmap.get(d)
        gross = float(r.gross_bn) if r is not None and pd.notna(r.gross_bn) else None
        mat = mats.get(d.isoformat())
        out.append({"date": d.isoformat(), "gross_bn": None if gross is None else round(gross, 1),
                    "pending": r is not None and gross is None,
                    "mature_bn": mat, "net_bn": None if gross is None or mat is None else round(gross - mat, 1),
                    "events": ev.get(d, []), "detail": r.detail if r is not None else ""})
    return out
