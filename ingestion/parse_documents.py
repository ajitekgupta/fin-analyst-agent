import json
import os
from pathlib import Path
from dotenv import load_dotenv
from edgar import Company, set_identity
from contracts import TICKERS

load_dotenv()

identity = os.getenv("EDGAR_IDENTITY")
if not identity:
    raise ValueError("Missing EDGAR_IDENTITY in .env file!")
set_identity(identity)

OUTPUT_PATH = Path("data/processed/chunks.json")


def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 300) -> list[str]:
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 100]


def parse_company_10ks(ticker: str, limit: int = 2) -> list[dict]:
    print(f"Fetching last {limit} 10-K filings for {ticker}...")
    company = Company(ticker)
    filings = company.get_filings(form="10-K").head(limit)
    records = []

    for filing in filings:
        try:
            tenk = filing.obj()
            period_end = str(tenk.period_of_report)
            fiscal_year = int(period_end[:4])

            sections = {
                "Item 1A": getattr(tenk, "risk_factors", None),
                "Item 7": getattr(tenk, "management_discussion", None),
            }

            for section_name, section_text in sections.items():
                if not section_text:
                    continue
                for idx, piece in enumerate(chunk_text(str(section_text))):
                    records.append({
                        "chunk_id": f"{ticker}_{fiscal_year}_10K_{section_name.replace(' ', '')}_{idx}",
                        "ticker": ticker,
                        "fiscal_year": fiscal_year,
                        "fiscal_quarter": "FY",
                        "doc_type": "10-K",
                        "section": section_name,
                        "text": piece,
                    })
        except Exception as e:
            print(f"  Skipping filing {filing.accession_no} for {ticker}: {e}")

    return records


def main():
    all_chunks = []
    for ticker in TICKERS:
        all_chunks.extend(parse_company_10ks(ticker, limit=2))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(all_chunks, indent=2), encoding="utf-8")
    print(f"\nDone! Saved {len(all_chunks)} chunks to {OUTPUT_PATH}.")


if __name__ == "__main__":
    main()