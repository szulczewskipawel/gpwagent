from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage
from langchain_ollama import ChatOllama
import yfinance as yf

PORTFOLIO_FILE = Path("portfolio.json")
INITIAL_CASH_PLN = 2000.0
CACHE_TTL_SECONDS = 300  # 5 minut cache
DOWNLOAD_CHUNK_SIZE = 25

# Polskie kanały RSS z newsami giełdowymi / ekonomicznymi
RSS_FEEDS: dict[str, str] = {
    "Bankier - Wiadomości": "https://www.bankier.pl/rss/wiadomosci.xml",
    "Bankier - Giełda": "https://www.bankier.pl/rss/gielda.xml",
    "Money.pl - Giełda": "https://www.money.pl/rss/gielda.xml",
    "StockWatch": "https://www.stockwatch.pl/rss/wiadomosci.xml",  # dlaczego ten przestał działać?!
}

# Lista spółek z GPW
WATCHLIST_GPW: dict[str, str] = {
    "PKO.WA": "PKO Bank Polski",
    "PKN.WA": "Orlen",
    "PZU.WA": "PZU",
    "PEO.WA": "Bank Pekao",
    "MBK.WA": "mBank",
    "ING.WA": "ING Bank Śląski",
    "ALR.WA": "Alior Bank",
    "CDR.WA": "CD Projekt",
    "XTB.WA": "XTB",
    "KGH.WA": "KGHM Polska Miedź",
    "ALE.WA": "Allegro",
    "LPP.WA": "LPP",
    "DNP.WA": "Dino Polska",
    "KRU.WA": "Kruk",
    "BDX.WA": "Budimex",
    "OPL.WA": "Orange Polska",
    "PGE.WA": "PGE",
    "TPE.WA": "Tauron Polska Energia",
    "ENA.WA": "Enea",
    "JSW.WA": "JSW",
    "CPS.WA": "Cyfrowy Polsat",
    "ACP.WA": "Asseco Poland",
    "KTY.WA": "Grupa Kęty",
    "PCO.WA": "Pepco Group",
    "ZAB.WA": "Żabka Group",
    "BHW.WA": "Bank Handlowy",
    "BOS.WA": "BOŚ Bank",
    "MIL.WA": "Bank Millennium",
    "GPW.WA": "Giełda Papierów Wartościowych w Warszawie",
    "DOM.WA": "Dom Development",
    "DVL.WA": "Develia",
    "1AT.WA": "Atal",
    "MRB.WA": "Mirbud",
    "TOR.WA": "Torpol",
    "ERB.WA": "Erbud",
    "CAR.WA": "Inter Cars",
    "APR.WA": "Auto Partner",
    "EAT.WA": "AmRest Holdings",
    "BFT.WA": "Benefit Systems",
    "DIA.WA": "Diagnostyka",
    "NEU.WA": "Neuca",
    "SGN.WA": "Sygnity",
    "TXT.WA": "Text",
    "11B.WA": "11 bit studios",
    "TEN.WA": "Ten Square Games",
    "HUG.WA": "Huuuge",
    "CIG.WA": "CI Games",
    "CBF.WA": "Cyber_Folks",
    "SHG.WA": "Shoper",
    "WPL.WA": "Wirtualna Polska Holding",
    "AGO.WA": "Agora",
    "EUR.WA": "Eurocash",
    "ATT.WA": "Grupa Azoty",
    "LWB.WA": "Lubelski Węgiel Bogdanka",
    "MBR.WA": "Mo-BRUK",
    "SNT.WA": "Synektik",
    "VOT.WA": "Votum",
    "XTP.WA": "XTPL",
    "MLS.WA": "ML System",
    "COG.WA": "Cognor Holding",
    "AMC.WA": "Amica",
    "FTE.WA": "Fabryki Mebli Forte",
    "SNK.WA": "Sanok Rubber Company",
    "ASB.WA": "ASBISc Enterprises",
    "RBW.WA": "Rainbow Tours",
    "ENT.WA": "Enter Air",
    "SLV.WA": "Selvita",
    "RVU.WA": "Ryvu Therapeutics",
    "MAB.WA": "Mabion",
    "CLN.WA": "Celon Pharma",
    "PKP.WA": "PKP Cargo",
}

_PRICE_CACHE: dict[str, tuple[float, dict]] = {}
_SCAN_CACHE: tuple[float, list[dict]] | None = None
_RSS_CACHE: tuple[float, list[dict]] | None = None


def _normalize_gpw_ticker(ticker: str) -> str:
    clean = ticker.strip().upper()
    if not clean:
        return ""
    return clean if clean.endswith(".WA") else f"{clean}.WA"


def _pct_change(current: float, past: float) -> float | None:
    if past <= 0:
        return None
    return round(((current - past) / past) * 100.0, 2)


def _load_or_init_portfolio() -> dict:
    if not PORTFOLIO_FILE.exists():
        initial_data = {
            "currency": "PLN",
            "cash": INITIAL_CASH_PLN,
            "positions": {},
            "trades": [],
        }
        PORTFOLIO_FILE.write_text(
            json.dumps(initial_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return initial_data

    try:
        data = json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "cash" in data:
            data.setdefault("currency", "PLN")
            data.setdefault("positions", {})
            data.setdefault("trades", [])
            return data
    except (json.JSONDecodeError, OSError):
        pass

    return {
        "currency": "PLN",
        "cash": INITIAL_CASH_PLN,
        "positions": {},
        "trades": [],
    }


def _save_portfolio(data: dict) -> None:
    PORTFOLIO_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _strip_html(text: str) -> str:
    unescaped = html.unescape(text or "")
    cleaned = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", cleaned).strip()


def _fetch_all_rss_items() -> tuple[list[dict], list[str]]:
    global _RSS_CACHE
    now = time.monotonic()
    if _RSS_CACHE and (now - _RSS_CACHE[0]) < CACHE_TTL_SECONDS:
        return _RSS_CACHE[1], []

    all_items: list[dict] = []
    errors: list[str] = []

    for source_name, url in RSS_FEEDS.items():
        try:
            req = Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; VirtualGPWAgent/1.0)"},
            )
            with urlopen(req, timeout=8) as resp:
                raw_xml = resp.read()

            root = ET.fromstring(raw_xml)

            # RSS głupcze!
            items = root.findall(".//item")
            if not items:
                items = root.findall(".//{http://www.w3.org/2005/Atom}entry")

            for item in items:
                title = (
                    item.findtext("title")
                    or item.findtext("{http://www.w3.org/2005/Atom}title")
                    or ""
                )
                desc = (
                    item.findtext("description")
                    or item.findtext("{http://www.w3.org/2005/Atom}summary")
                    or item.findtext("{http://www.w3.org/2005/Atom}content")
                    or ""
                )
                pub_date = (
                    item.findtext("pubDate")
                    or item.findtext("{http://www.w3.org/2005/Atom}updated")
                    or item.findtext("{http://www.w3.org/2005/Atom}published")
                    or ""
                )
                link = item.findtext("link") or ""
                if not link:
                    atom_link = item.find("{http://www.w3.org/2005/Atom}link")
                    if atom_link is not None:
                        link = atom_link.attrib.get("href", "")

                clean_title = _strip_html(title)
                clean_desc = _strip_html(desc)[:280]
                if clean_title:
                    all_items.append(
                        {
                            "source": source_name,
                            "title": clean_title,
                            "summary": clean_desc,
                            "published": pub_date.strip(),
                            "link": link.strip(),
                        }
                    )
        except (URLError, ET.ParseError, TimeoutError, Exception) as exc:
            errors.append(f"{source_name}: {exc}")

    if all_items:
        _RSS_CACHE = (now, all_items)
    return all_items, errors


def _build_company_keywords(ticker_or_name: str) -> list[str]:
    raw = ticker_or_name.strip()
    if not raw:
        return []

    keywords: set[str] = {raw.lower()}
    symbol = _normalize_gpw_ticker(raw)
    short_ticker = symbol.replace(".WA", "")

    if short_ticker:
        keywords.add(short_ticker.lower())

    full_name = WATCHLIST_GPW.get(symbol)
    if full_name:
        keywords.add(full_name.lower())
        # + główne człony nazwy ("Bank Polski", "CD Projekt", "Dino" itd etc hdmi hwdp)
        stop_words = {"bank", "polski", "polska", "group", "grupa", "holdings", "sa", "s.a."}
        for part in re.split(r"[\s\-_/]+", full_name.lower()):
            if len(part) >= 4 and part not in stop_words:
                keywords.add(part)

    return sorted(k for k in keywords if len(k) >= 3)


def _compute_metrics_from_series(symbol: str, close_series, cached: bool = False) -> dict:
    clean_close = close_series.dropna()
    if clean_close.empty:
        return {
            "status": "not_found",
            "ticker": symbol,
            "message": f"Brak poprawnych cen zamknięcia dla '{symbol}'.",
        }

    last_idx = clean_close.index[-1]
    current_price = round(float(clean_close.iloc[-1]), 2)
    as_of_date = str(last_idx.date()) if hasattr(last_idx, "date") else str(last_idx)

    ref_7d = float(clean_close.iloc[-6]) if len(clean_close) >= 6 else float(clean_close.iloc[0])
    ref_30d = float(clean_close.iloc[-22]) if len(clean_close) >= 22 else float(clean_close.iloc[0])

    low_period = round(float(clean_close.min()), 2)
    high_period = round(float(clean_close.max()), 2)
    sma_20d = round(float(clean_close.tail(20).mean()), 2)
    vs_sma20_pct = _pct_change(current_price, sma_20d)

    return {
        "status": "ok",
        "ticker": symbol,
        "name": WATCHLIST_GPW.get(symbol, symbol),
        "price_pln": current_price,
        "currency": "PLN",
        "as_of_date": as_of_date,
        "change_7d_pct": _pct_change(current_price, ref_7d),
        "change_30d_pct": _pct_change(current_price, ref_30d),
        "low_90d_pln": low_period,
        "high_90d_pln": high_period,
        "sma_20d_pln": sma_20d,
        "vs_sma20_pct": vs_sma20_pct,
        "sessions_count": int(len(clean_close)),
        "source": "yfinance",
        "cached": cached,
    }


def _fetch_gpw_quote(ticker: str) -> dict:
    symbol = _normalize_gpw_ticker(ticker)
    if not symbol:
        return {"status": "error", "message": "Nie podano tickera spółki."}

    now = time.monotonic()
    cached = _PRICE_CACHE.get(symbol)
    if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
        payload = dict(cached[1])
        payload["cached"] = True
        return payload

    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(period="3mo")
        if hist is None or hist.empty or "Close" not in hist:
            return {
                "status": "not_found",
                "ticker": symbol,
                "message": f"Brak danych historycznych (3mo) dla '{symbol}' w yfinance.",
            }

        payload = _compute_metrics_from_series(symbol, hist["Close"], cached=False)
        if payload.get("status") == "ok":
            _PRICE_CACHE[symbol] = (now, dict(payload))
        return payload
    except Exception as exc:
        return {
            "status": "error",
            "ticker": symbol,
            "message": f"Błąd podczas pobierania historii dla '{symbol}': {exc}",
        }


def _chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


@tool
def get_company_news_rss(ticker_or_name: str) -> str:
    """Pobiera najnowsze wiadomości z polskich kanałów RSS (giełdowych/ekonomicznych) i filtruje je po tickerze lub nazwie spółki."""
    keywords = _build_company_keywords(ticker_or_name)
    if not keywords:
        return json.dumps(
            {"status": "error", "message": "Podaj ticker lub nazwę spółki do wyszukania w RSS."},
            ensure_ascii=False,
        )

    items, feed_errors = _fetch_all_rss_items()
    patterns = [re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE) for kw in keywords]

    matched: list[dict] = []
    seen_titles: set[str] = set()

    for entry in items:
        haystack = f"{entry['title']} {entry['summary']}"
        if any(p.search(haystack) for p in patterns):
            if entry["title"] not in seen_titles:
                seen_titles.add(entry["title"])
                matched.append(entry)

    return json.dumps(
        {
            "status": "ok",
            "query": ticker_or_name,
            "matched_keywords": keywords,
            "matches_count": len(matched),
            "articles": matched[:10],
            "feed_warnings": feed_errors if feed_errors else None,
        },
        ensure_ascii=False,
        indent=2,
    )


@tool
def scan_gpw_watchlist() -> str:
    """Skanuje kilkadziesiąt spółek z GPW i zwraca zwięzłe zestawienie ich kursów oraz zmian 7d, 30d itd."""
    global _SCAN_CACHE
    now = time.monotonic()
    if _SCAN_CACHE and (now - _SCAN_CACHE[0]) < CACHE_TTL_SECONDS:
        compact_rows = [
            {
                "ticker": s["ticker"],
                "name": s["name"],
                "price_pln": s["price_pln"],
                "chg_7d": s["change_7d_pct"],
                "chg_30d": s["change_30d_pct"],
                "vs_sma20": s["vs_sma20_pct"],
                "low_90d": s["low_90d_pln"],
                "high_90d": s["high_90d_pln"],
            }
            for s in _SCAN_CACHE[1]
        ]
        return json.dumps(
            {
                "status": "ok",
                "cached": True,
                "scanned_total": len(WATCHLIST_GPW),
                "available_count": len(compact_rows),
                "stocks": compact_rows,
            },
            ensure_ascii=False,
        )

    tickers = list(WATCHLIST_GPW.keys())
    results: list[dict] = []

    try:
        for chunk in _chunked(tickers, DOWNLOAD_CHUNK_SIZE):
            data = yf.download(
                tickers=chunk,
                period="3mo",
                group_by="ticker",
                progress=False,
                threads=True,
            )
            if data is None or data.empty:
                continue

            for symbol in chunk:
                try:
                    if len(chunk) == 1 and "Close" in data:
                        close_col = data["Close"]
                    elif symbol in data and "Close" in data[symbol]:
                        close_col = data[symbol]["Close"]
                    else:
                        continue

                    metrics = _compute_metrics_from_series(symbol, close_col, cached=False)
                    if metrics.get("status") == "ok":
                        _PRICE_CACHE[symbol] = (now, dict(metrics))
                        results.append(metrics)
                except Exception:
                    continue

        results.sort(
            key=lambda x: x["change_30d_pct"] if x["change_30d_pct"] is not None else -9999.0,
            reverse=True,
        )
        _SCAN_CACHE = (now, results)

        compact_rows = [
            {
                "ticker": s["ticker"],
                "name": s["name"],
                "price_pln": s["price_pln"],
                "chg_7d": s["change_7d_pct"],
                "chg_30d": s["change_30d_pct"],
                "vs_sma20": s["vs_sma20_pct"],
                "low_90d": s["low_90d_pln"],
                "high_90d": s["high_90d_pln"],
            }
            for s in results
        ]

        return json.dumps(
            {
                "status": "ok",
                "cached": False,
                "scanned_total": len(WATCHLIST_GPW),
                "available_count": len(compact_rows),
                "stocks": compact_rows,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "message": f"Błąd skanowania listy GPW: {exc}"},
            ensure_ascii=False,
        )


@tool
def get_portfolio() -> str:
    """Zwraca aktualny stan wirtualnego portfela (gotówkę w PLN, posiadane akcje i historię transakcji) z pliku portfolio.json."""
    portfolio = _load_or_init_portfolio()
    return json.dumps(portfolio, ensure_ascii=False, indent=2)


@tool
def get_portfolio_valuation() -> str:
    """Pobiera aktualne kursy posiadanych spółek i oblicza wynik w PLN oraz procentach dla każdej pozycji i całego wirtualnego portfela."""
    portfolio = _load_or_init_portfolio()
    cash_pln = round(float(portfolio.get("cash", INITIAL_CASH_PLN)), 2)
    positions: dict = portfolio.get("positions", {})

    valued_positions: list[dict] = []
    positions_value_pln = 0.0
    total_cost_basis_pln = 0.0

    for raw_ticker, pos in positions.items():
        symbol = _normalize_gpw_ticker(raw_ticker)
        shares = int(pos.get("shares", 0))
        avg_price = round(float(pos.get("avg_price", 0.0)), 2)
        cost_basis = round(shares * avg_price, 2)
        total_cost_basis_pln = round(total_cost_basis_pln + cost_basis, 2)

        quote = _fetch_gpw_quote(symbol)
        if quote.get("status") == "ok" and "price_pln" in quote:
            current_price = round(float(quote["price_pln"]), 2)
            market_value = round(shares * current_price, 2)
            pnl_pln = round(market_value - cost_basis, 2)
            pnl_pct = _pct_change(current_price, avg_price)
            positions_value_pln = round(positions_value_pln + market_value, 2)

            valued_positions.append(
                {
                    "ticker": symbol,
                    "name": WATCHLIST_GPW.get(symbol, symbol),
                    "shares": shares,
                    "avg_price_pln": avg_price,
                    "current_price_pln": current_price,
                    "as_of_date": quote.get("as_of_date"),
                    "cost_basis_pln": cost_basis,
                    "market_value_pln": market_value,
                    "unrealized_pnl_pln": pnl_pln,
                    "unrealized_pnl_pct": pnl_pct,
                    "change_7d_pct": quote.get("change_7d_pct"),
                    "change_30d_pct": quote.get("change_30d_pct"),
                    "sma_20d_pln": quote.get("sma_20d_pln"),
                }
            )
        else:
            positions_value_pln = round(positions_value_pln + cost_basis, 2)
            valued_positions.append(
                {
                    "ticker": symbol,
                    "shares": shares,
                    "avg_price_pln": avg_price,
                    "current_price_pln": None,
                    "cost_basis_pln": cost_basis,
                    "market_value_pln": cost_basis,
                    "unrealized_pnl_pln": 0.0,
                    "unrealized_pnl_pct": 0.0,
                    "valuation_note": quote.get("message", "Brak bieżącego kursu"),
                }
            )

    total_portfolio_pln = round(cash_pln + positions_value_pln, 2)
    total_unrealized_pnl_pln = round(positions_value_pln - total_cost_basis_pln, 2)
    total_unrealized_pnl_pct = _pct_change(positions_value_pln, total_cost_basis_pln)

    total_vs_initial_pln = round(total_portfolio_pln - INITIAL_CASH_PLN, 2)
    total_vs_initial_pct = _pct_change(total_portfolio_pln, INITIAL_CASH_PLN)

    return json.dumps(
        {
            "status": "ok",
            "currency": "PLN",
            "initial_capital_pln": INITIAL_CASH_PLN,
            "cash_pln": cash_pln,
            "positions_cost_basis_pln": total_cost_basis_pln,
            "positions_market_value_pln": positions_value_pln,
            "positions_unrealized_pnl_pln": total_unrealized_pnl_pln,
            "positions_unrealized_pnl_pct": total_unrealized_pnl_pct,
            "total_portfolio_pln": total_portfolio_pln,
            "total_pnl_vs_initial_pln": total_vs_initial_pln,
            "total_pnl_vs_initial_pct": total_vs_initial_pct,
            "positions": valued_positions,
        },
        ensure_ascii=False,
        indent=2,
    )


@tool
def get_stock_info(ticker: str) -> str:
    """Pobiera szczegółowe dane jednej spółki z GPW (w PLN) oraz statystyki z 3 miesięcy przez yfinance (dla dowolnego tickera, także spoza listy obserwacyjnej)."""
    quote = _fetch_gpw_quote(ticker)
    return json.dumps(quote, ensure_ascii=False, indent=2)


@tool
def record_virtual_trade(
    ticker: str,
    side: str,
    shares: int,
    reason: str,
) -> str:
    """Rejestruje wirtualną transakcję BUY lub SELL dla podanego tickera i liczby akcji na podstawie bieżącego kursu z yfinance."""
    clean_symbol = _normalize_gpw_ticker(ticker)
    clean_side = side.strip().upper()
    clean_reason = reason.strip()

    if not clean_symbol:
        return "Błąd: podaj poprawny ticker spółki."
    if clean_side not in {"BUY", "SELL"}:
        return "Błąd: 'side' musi mieć wartość 'BUY' albo 'SELL'."
    if shares <= 0:
        return "Błąd: liczba akcji ('shares') musi być większa od zera."
    if not clean_reason:
        return "Błąd: podaj krótki powód ('reason') wirtualnej transakcji."

    quote = _fetch_gpw_quote(clean_symbol)
    if quote.get("status") != "ok" or "price_pln" not in quote:
        return (
            f"Nie zarejestrowano transakcji dla '{clean_symbol}': "
            f"{quote.get('message', 'brak aktualnego kursu')}."
        )

    price = float(quote["price_pln"])
    total_value = round(price * shares, 2)

    portfolio = _load_or_init_portfolio()
    cash = round(float(portfolio["cash"]), 2)
    positions: dict = portfolio["positions"]
    current_pos = positions.get(clean_symbol, {"shares": 0, "avg_price": 0.0})
    current_shares = int(current_pos.get("shares", 0))
    current_avg = float(current_pos.get("avg_price", 0.0))

    if clean_side == "BUY":
        if total_value > cash:
            return (
                f"Odrzucono BUY: koszt {total_value:.2f} PLN przekracza dostępną gotówkę "
                f"{cash:.2f} PLN."
            )
        new_shares = current_shares + shares
        new_avg = round(
            ((current_shares * current_avg) + total_value) / new_shares,
            2,
        )
        portfolio["cash"] = round(cash - total_value, 2)
        positions[clean_symbol] = {
            "shares": new_shares,
            "avg_price": new_avg,
        }
    else:  # SELL
        if shares > current_shares:
            return (
                f"Odrzucono SELL: chcesz sprzedać {shares} akcji {clean_symbol}, "
                f"a w portfelu masz tylko {current_shares}."
            )
        remaining_shares = current_shares - shares
        portfolio["cash"] = round(cash + total_value, 2)
        if remaining_shares == 0:
            positions.pop(clean_symbol, None)
        else:
            positions[clean_symbol] = {
                "shares": remaining_shares,
                "avg_price": current_avg,
            }

    trade_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticker": clean_symbol,
        "side": clean_side,
        "shares": shares,
        "price_pln": price,
        "total_pln": total_value,
        "as_of_date": quote.get("as_of_date"),
        "reason": clean_reason,
    }
    portfolio["trades"].append(trade_entry)
    _save_portfolio(portfolio)

    return json.dumps(
        {
            "status": "recorded",
            "trade": trade_entry,
            "remaining_cash_pln": portfolio["cash"],
            "position": positions.get(clean_symbol, {"shares": 0, "avg_price": 0.0}),
        },
        ensure_ascii=False,
    )


llm = ChatOllama(
    model="gemma4_12b_10240_model:latest",
    base_url="http://localhost:11434",
    temperature=0,
)

virtual_gpw_agent = create_agent(
    model=llm,
    tools=[
        get_portfolio_valuation,
        scan_gpw_watchlist,
        get_company_news_rss,
        get_portfolio,
        get_stock_info,
        record_virtual_trade,
    ],
    system_prompt=(
        "Jesteś asystentem do zabawy w wirtualny portfel giełdowy GPW (tylko symulacja, "
        "brak prawdziwych pieniędzy ani porad inwestycyjnych). "
        "Gdy analizujesz portfel lub planujesz transakcje, postępuj w tej kolejności: "
        "1. Wywołaj get_portfolio_valuation oraz scan_gpw_watchlist. "
        "2. Dla posiadanych pozycji w portfelu oraz 2-3 najciekawszych kandydatów ze skanera "
        "wywołaj get_company_news_rss, aby sprawdzić bieżące wiadomości i kontekst. "
        "3. Oceń posiadane akcje (SELL, jeśli zysk jest wyraźny i kurs słabnie poniżej SMA 20d, "
        "strata pogłębia się w spadkowym trendzie lub pojawiły się negatywne informacje). "
        "4. Jeśli wolna gotówka pozwala, rozważ wirtualny zakup 1-2 spółek o dobrych "
        "wskaźnikach i braku negatywnych niespodzianek w RSS (maksymalnie 30% portfela "
        "w jedną spółkę). "
        "Nigdy nie zmyślaj cen, statystyk ani tytułów artykułów. Odpowiadaj po polsku."
        "Nie pytaj się o zgode na działania, po przeprowadzonej analizie samodzielnie "
        "kup/sprzedaj akcje."
    ),
)


def print_tool_trace(messages: list) -> None:
    print("\n--- Ślad narzędzi ---")
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"[AIMessage -> {call.get('name')}] args={call.get('args')}")
        elif isinstance(msg, ToolMessage):
            preview = msg.content if len(msg.content) < 400 else msg.content[:400] + "... [ucięto]"
            print(f"[ToolMessage <- {msg.name}] {preview}")


if __name__ == "__main__":
    prompt = (
        "Zrób wycenę mojego portfela, przeskanuj spółki z GPW, a dla posiadanych pozycji "
        "oraz 2-3 najciekawszych kandydatów sprawdź najnowsze wiadomości z kanałów RSS. "
        "Na podstawie liczb i newsów podejmij ewentualne wirtualne decyzje (SELL lub BUY) "
        "i krótko je uzasadnij."
    )
    result = virtual_gpw_agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    print_tool_trace(result["messages"])

    print("\n--- Odpowiedź agenta ---")
    print(result["messages"][-1].content)
