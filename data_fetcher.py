# data_fetcher_fixed.py - corrected SEC filing downloader
from dotenv import load_dotenv
import requests
import json
import os
import time
from pathlib import Path

load_dotenv()
COMPANY = os.getenv("SAMPLE_COMPANY", "PersonalProject")
EMAIL = os.getenv("CONTACT_EMAIL", "dev@example.com")

# SEC-preferred User-Agent format (app/version (company; mailto:...))
USER_AGENT = f"{COMPANY} {EMAIL}"

class SECDataFetcher:
    def __init__(self, sleep_between_requests: float = 0.2):
        self.base_api = "https://data.sec.gov"
        self.base_www = "https://www.sec.gov"  
        self.headers = {
            "User-Agent": USER_AGENT,
            "Accept-Encoding": "gzip, deflate",
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.sleep = sleep_between_requests

    def _fetch_json(self, url, max_retries=3):
        backoff = 0.5
        for attempt in range(max_retries):
            r = self.session.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 503):
                time.sleep(backoff)
                backoff *= 2
                continue
            # unexpected: return None but log status
            print(f"[DEBUG] GET {url} -> {r.status_code}")
            return None
        return None

    def get_company_cik_from_tickers(self, ticker: str):
        """
        Robustly get CIK (as string, no leading zeros), using official company_tickers.json.
        This file is hosted under www.sec.gov/files/company_tickers.json.
        """
        # this file is periodically updated by the SEC; fetch and cache if you're doing many lookups
        url = f"{self.base_www}/files/company_tickers.json"
        data = self._fetch_json(url)
        if not data:
            print("Failed to fetch company_tickers.json")
            return None

        # file format: keys -> { 'cik_str': <int-or-str>, 'ticker': 'AAPL', 'title': 'APPLE INC' }
        ticker_up = ticker.upper()
        for entry in data.values():
            # several versions use 'cik_str' or 'cik'
            t = entry.get("ticker") or entry.get("tickr")
            if t and t.upper() == ticker_up:
                cik_str = str(entry.get("cik_str") or entry.get("cik"))
                # return as string without zero padding
                try:
                    return str(int(cik_str))
                except Exception:
                    return cik_str.lstrip("0") or "0"
        print(f"Ticker {ticker} not found in company_tickers.json")
        return None

    def get_company_filings(self, ticker: str, form_type: str = "10-K", count: int = 1):
        """Get recent filings for a company (uses data.sec.gov submissions endpoint)"""
        time.sleep(self.sleep)

        cik_no_zero = self.get_company_cik_from_tickers(ticker)
        if not cik_no_zero:
            return None

        # Submissions endpoint expects 10-digit zero-padded CIK in the filename: CIK0000320193.json
        cik_padded = cik_no_zero.zfill(10)
        submissions_url = f"{self.base_api}/submissions/CIK{cik_padded}.json"
        submissions = self._fetch_json(submissions_url)
        if not submissions:
            print(f"Failed to fetch submissions for CIK{cik_padded}")
            return None

        recent = submissions.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        filing_dates = recent.get("filingDate", [])
        accession_numbers = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        company_name = submissions.get("name", ticker)

        results = []
        for i, f in enumerate(forms):
            if f.upper() == form_type.upper() and len(results) < count:
                results.append({
                    "form": f,
                    "filing_date": filing_dates[i],
                    "accession_number": accession_numbers[i],
                    "primary_document": primary_docs[i],
                    "company": company_name,
                    "cik": cik_no_zero,         # unpadded CIK for Archive path
                    "cik_padded": cik_padded    # padded for submissions
                })
        return results

    def download_filing_text(self, cik: str, accession_number: str, primary_document: str, save_path: str = None):
        """
        Download a filing from the EDGAR Archives.
        IMPORTANT: use the unpadded integer CIK in the Archives path.
        """
        time.sleep(self.sleep)

        accession_clean = accession_number.replace("-", "")
        # Ensure cik has no leading zeros for Archive path
        cik_archive = str(int(cik))

        doc_url = f"{self.base_www}/Archives/edgar/data/{cik_archive}/{accession_clean}/{primary_document}"

        # Debug: show constructed URL before requesting
        print(f"[DEBUG] Downloading: {doc_url}")
        r = self.session.get(doc_url, timeout=60)
        if r.status_code != 200:
            print(f"Failed to download document: {r.status_code} -> {doc_url}")
            # helpful fallback: try the accession text version (sometimes .txt exists)
            alt_txt = f"{self.base_www}/Archives/edgar/data/{cik_archive}/{accession_clean}/{accession_number}.txt"
            print(f"[DEBUG] Trying alternate text URL: {alt_txt}")
            r2 = self.session.get(alt_txt, timeout=60)
            if r2.status_code == 200:
                r = r2
            else:
                print(f"[DEBUG] Alternate also failed: {r2.status_code}")
                return None

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(r.text)
            print(f"Saved to: {save_path}")

        return r.text


def setup_demo_data():
    fetcher = SECDataFetcher(sleep_between_requests=0.25)
    demo_companies = ["AAPL", "MSFT", "TSLA", "GOOGL"]
    Path("demo_data").mkdir(exist_ok=True)

    for ticker in demo_companies:
        print(f"\nDownloading data for {ticker}...")
        filings = fetcher.get_company_filings(ticker, "10-K", 1)
        if not filings:
            print(f"No filings found or error for {ticker}")
            continue
        filing = filings[0]
        filename = f"demo_data/{ticker}_10K_{filing['filing_date']}.html"
        content = fetcher.download_filing_text(
            filing["cik"],
            filing["accession_number"],
            filing["primary_document"],
            filename
        )
        if content:
            print(f"✅ Successfully downloaded {ticker} filing")
        else:
            print(f"❌ Failed to download {ticker} filing")


if __name__ == "__main__":
    setup_demo_data()
