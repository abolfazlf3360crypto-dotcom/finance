"""Extra daily data sources; collected for later research, not used in trading signals."""
import json
import os
import urllib.parse
import urllib.request
from market_data import load_fred

COT = {"gold": "088691", "yen": "097741", "sp500": "13874A", "bitcoin": "133741"}
CIK = {"AAPL": "0000320193", "MSFT": "0000789019", "NVDA": "0001045810"}

def _json(url, agent="finance-dashboard"):
    req = urllib.request.Request(url, headers={"User-Agent": agent})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)

def cot(code):
    query = urllib.parse.urlencode({"cftc_contract_market_code": code, "$limit": 1,
        "$order": "report_date_as_yyyy_mm_dd DESC"})
    rows = _json(f"https://publicreporting.cftc.gov/resource/6dca-aqww.json?{query}")
    if not rows:
        raise ValueError("CFTC returned no rows")
    row = rows[0]
    net = float(row["noncomm_positions_long_all"]) - float(row["noncomm_positions_short_all"])
    return row["report_date_as_yyyy_mm_dd"][:10], round(net / float(row["open_interest_all"]) * 100, 2)

def nfci():
    series = load_fred("NFCI")
    if series is None or series.empty:
        raise ValueError("FRED NFCI series unavailable")
    return series.index[-1].date().isoformat(), float(series.iloc[-1])

def funding(coin):
    row = _json(f"https://www.okx.com/api/v5/public/funding-rate?instId={coin}-USDT-SWAP")["data"][0]
    return "", float(row["fundingRate"]) * 100

def form4_count(cik, contact):
    from datetime import date, timedelta
    recent = _json(f"https://data.sec.gov/submissions/CIK{cik}.json", contact)["filings"]["recent"]
    since = (date.today() - timedelta(days=30)).isoformat()
    return "", sum(form == "4" and filing_date >= since
                   for form, filing_date in zip(recent["form"], recent["filingDate"]))

def collect(today):
    jobs = {f"cot_net_%_{name}": (cot, code) for name, code in COT.items()}
    jobs["nfci"] = (nfci,)
    jobs.update({f"funding_%_{coin}": (funding, coin) for coin in ("BTC", "ETH")})
    contact = os.environ.get("SEC_CONTACT")
    if contact:
        jobs.update({f"form4_30d_{symbol}": (form4_count, cik, contact)
                     for symbol, cik in CIK.items()})
    rows = []
    for name, (function, *args) in jobs.items():
        try:
            as_of, value = function(*args)
            rows.append({"seen": today, "name": name, "as_of": as_of, "value": value})
        except Exception as error:
            print("source failed:", name, error)
    return rows
