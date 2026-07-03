"""
client.py — Document-Aware MCP Client + Flask API Server
=========================================================
Flow:
  1. User uploads 1-N raw financial documents (PDF, images, DOCX, XLSX, etc.)
  2. Gemini 2.0 Flash reads ALL documents simultaneously and extracts the
     27 financial fields required by the MCP tool.
  3. The extracted fields are passed to the MCP tool (calculations.py via stdio).
  4. Gemini 2.0 Flash produces a full credit analysis using the computed metrics.
  5. Everything is returned to the HTML frontend as JSON.
"""

import asyncio
import base64
import io
import json
import os
import sys
import tempfile
import re

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

# MCP client libraries
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Google Generative AI (new SDK)
from google import genai
# pyrefly: ignore [missing-import]
from google.genai import types

# AWS S3 (document storage)
import boto3
from botocore.exceptions import BotoCoreError, ClientError

# ─── Environment ──────────────────────────────────────────────────────────────
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    print("[WARNING] GEMINI_API_KEY not found in .env")

AWS_ACCESS_KEY_ID = os.getenv("access_key", "")
AWS_SECRET_ACCESS_KEY = os.getenv("secret_access_key", "")
AWS_REGION = os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
S3_BUCKET_NAME = os.getenv("bucket_name", "")
if not S3_BUCKET_NAME:
    print("[WARNING] S3_BUCKET_NAME not found in .env — S3 document storage endpoints will error until configured")

# ─── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=".")
CORS(app)

MCP_SERVER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calculations.py")
PYTHON_EXEC = sys.executable


def _get_s3_client():
    """Build a boto3 S3 client from env-configured credentials.

    If AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY aren't set, falls back to boto3's
    default credential chain (shared config file, IAM role, etc).
    """
    if not S3_BUCKET_NAME:
        raise RuntimeError("S3_BUCKET_NAME is not configured in backend/.env")
    kwargs = {"region_name": AWS_REGION}
    if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
        kwargs["aws_access_key_id"] = AWS_ACCESS_KEY_ID
        kwargs["aws_secret_access_key"] = AWS_SECRET_ACCESS_KEY
    return boto3.client("s3", **kwargs)

# ── MIME type map ──────────────────────────────────────────────────────────────
MIME_MAP = {
    ".pdf":  "application/pdf",
    ".png":  "image/png",
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tiff": "image/tiff",
    ".tif":  "image/tiff",
    ".webp": "image/webp",
    ".gif":  "image/gif",
    ".bmp":  "image/bmp",
}

# 27 fields the MCP tool expects
EXPECTED_FIELDS = [
    "revenue", "cogs", "net_income", "interest_expense", "tax_expense",
    "depreciation_and_amortization", "cash_and_equivalents", "accounts_receivable",
    "inventory", "prepaid_expenses", "total_current_assets", "total_assets",
    "accounts_payable", "current_portion_lt_debt", "long_term_debt",
    "short_term_borrowings", "total_current_liabilities", "total_liabilities",
    "total_equity", "intangible_assets", "cash_flow_from_operations",
    "capital_expenditures", "dividends_paid", "principal_repayments",
    "new_loan_amount", "new_loan_interest_rate", "new_loan_term_years",
]


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT → GEMINI PART CONVERSION
# ══════════════════════════════════════════════════════════════════════════════

def _docx_to_text(content: bytes) -> str:
    """Extract text from a .docx Word document."""
    import docx
    doc = docx.Document(io.BytesIO(content))
    lines = []
    for para in doc.paragraphs:
        if para.text.strip():
            lines.append(para.text)
    # Also extract tables
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _xlsx_to_text(content: bytes) -> str:
    """Convert Excel workbook to a readable text table."""
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(content), data_only=True)
    parts = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        parts.append(f"=== Sheet: {sheet_name} ===")
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) if c is not None else "" for c in row]
            if any(c.strip() for c in cells):
                parts.append("\t".join(cells))
    return "\n".join(parts)


def _csv_to_text(content: bytes) -> str:
    """Return CSV as plain text (Gemini can read it directly)."""
    return content.decode("utf-8-sig", errors="replace")


def prepare_document_parts(files: list) -> list:
    """
    Convert uploaded Flask file objects into a list of Gemini content parts.
    Each entry in `files` is a (filename, file_bytes) tuple.
    Returns a list of (types.Part, label_str) tuples.
    """
    parts_with_labels = []

    for filename, content in files:
        ext = os.path.splitext(filename)[1].lower()
        label = f"[Document: {filename}]"

        if ext in MIME_MAP:
            # Native Gemini vision — PDF or image
            mime = MIME_MAP[ext]
            part = types.Part.from_bytes(data=content, mime_type=mime)
            parts_with_labels.append((part, label))

        elif ext == ".docx":
            text = _docx_to_text(content)
            part = types.Part.from_text(text=f"{label}\n{text}")
            parts_with_labels.append((part, label))

        elif ext in (".xlsx", ".xls"):
            text = _xlsx_to_text(content)
            part = types.Part.from_text(text=f"{label}\n{text}")
            parts_with_labels.append((part, label))

        elif ext in (".txt", ".csv"):
            text = _csv_to_text(content)
            part = types.Part.from_text(text=f"{label}\n{text}")
            parts_with_labels.append((part, label))

        else:
            # Try as plain text fallback
            try:
                text = content.decode("utf-8", errors="replace")
                part = types.Part.from_text(text=f"{label}\n{text}")
                parts_with_labels.append((part, label))
            except Exception:
                pass  # skip unreadable files

    return parts_with_labels


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — GEMINI: EXTRACT FINANCIAL FIELDS FROM DOCUMENTS
# ══════════════════════════════════════════════════════════════════════════════

EXTRACTION_PROMPT = """You are a specialized financial data extraction AI trained on corporate finance documents.

You have been provided with one or more financial documents which may include any combination of:
- IRS Form 1120 (U.S. Corporate Income Tax Return)
- Bank statements
- Profit & Loss (P&L) statements
- Income statements
- Balance sheets
- Cash flow statements
- Other financial records

YOUR TASK: Extract ONLY the following 27 specific financial values from ALL provided documents combined.
Cross-reference across documents to find the most accurate and complete picture.
Use the most recent fiscal year's data if multiple years appear (e.g., use FY2025 if FY2023-FY2025 are present).

FIELD DEFINITIONS (where to find each value):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INCOME STATEMENT fields:
• revenue               — Total revenue / net sales / turnover (Form 1120 Line 1c; top of P&L)
• cogs                  — Cost of goods sold / cost of sales (Form 1120 Line 2; P&L)
• net_income            — Net income / net profit after tax (Form 1120 Line 30; P&L bottom)
• interest_expense      — Interest expense paid on debt (Form 1120 Line 18; P&L)
• tax_expense           — Income tax expense / taxes (Form 1120 Line 31; P&L)
• depreciation_and_amortization — D&A / depreciation expense (Form 1120 Line 20; cash flow add-back)

BALANCE SHEET — Current Assets:
• cash_and_equivalents  — Cash & cash equivalents (Balance sheet; bank statement ending balance)
• accounts_receivable   — Accounts receivable / trade receivables (Balance sheet)
• inventory             — Inventory / stock (Balance sheet)
• prepaid_expenses      — Prepaid expenses / prepaid items (Balance sheet)
• total_current_assets  — Total current assets subtotal (Balance sheet)

BALANCE SHEET — Total:
• total_assets          — Total assets (Balance sheet footer; Form 1120 Schedule L)

BALANCE SHEET — Current Liabilities:
• accounts_payable      — Accounts payable / trade payables (Balance sheet)
• current_portion_lt_debt — Current portion of long-term debt (Balance sheet)
• short_term_borrowings — Short-term loans / revolving credit / line of credit (Balance sheet)
• total_current_liabilities — Total current liabilities subtotal (Balance sheet)

BALANCE SHEET — Long-Term & Totals:
• long_term_debt        — Long-term debt / notes payable LT / mortgage (Balance sheet)
• total_liabilities     — Total liabilities (Balance sheet)
• total_equity          — Total equity / stockholders equity / net worth (Balance sheet)
• intangible_assets     — Goodwill + intangible assets (Balance sheet non-current assets)

CASH FLOW STATEMENT:
• cash_flow_from_operations — Net cash from operating activities (Cash flow statement)
• capital_expenditures  — CapEx / purchase of property & equipment (Cash flow investing)
• dividends_paid        — Dividends paid / distributions (Cash flow financing; Form 1120)
• principal_repayments  — Principal repayments on debt (Cash flow financing; bank statements)

PROPOSED LOAN (if mentioned in any document, otherwise 0):
• new_loan_amount       — Proposed new loan / requested loan amount
• new_loan_interest_rate — Proposed interest rate as a decimal (e.g., 6.5% → 0.065)
• new_loan_term_years   — Proposed loan term in years

CRITICAL EXTRACTION RULES:
1. STRICT LITERAL EXTRACTION: Extract the numbers EXACTLY as they appear on the page. 
2. DO NOT RECALCULATE TOTALS: Do NOT perform any math to make the balance sheet tie out. If "Total Current Assets" is printed as 87,708, extract 87708, even if adding the individual lines results in a different number. Trust the printed text.
3. BEWARE OF ADJACENT PERCENTAGES: Do not conflate dollar amounts with adjacent percentage assumptions (e.g., do not mistake an "Inventory % of COGS" percentage for the actual Inventory dollar amount).
4. All monetary values must be plain numbers in USD (NO $, commas, or % symbols).
5. Interest rates must be decimals (6.5% → 0.065).
6. If a value is genuinely not found in ANY document, use exactly 0.
7. NEVER invent, estimate, or interpolate values not explicitly stated in the documents. Verify highly hallucinated fields like 'Inventory' and 'Total Current Liabilities' twice before outputting.

CRITICAL: Return ONLY the following JSON object. No explanation, no markdown fences, no other text:
{
  "fields": {
    "revenue": 0,
    "cogs": 0,
    "net_income": 0,
    "interest_expense": 0,
    "tax_expense": 0,
    "depreciation_and_amortization": 0,
    "cash_and_equivalents": 0,
    "accounts_receivable": 0,
    "inventory": 0,
    "prepaid_expenses": 0,
    "total_current_assets": 0,
    "total_assets": 0,
    "accounts_payable": 0,
    "current_portion_lt_debt": 0,
    "long_term_debt": 0,
    "short_term_borrowings": 0,
    "total_current_liabilities": 0,
    "total_liabilities": 0,
    "total_equity": 0,
    "intangible_assets": 0,
    "cash_flow_from_operations": 0,
    "capital_expenditures": 0,
    "dividends_paid": 0,
    "principal_repayments": 0,
    "new_loan_amount": 0,
    "new_loan_interest_rate": 0,
    "new_loan_term_years": 0
  },
  "notes": "Brief description of what was found in each document and any decisions made during extraction",
  "document_summary": "List each document type identified (e.g., Form 1120 tax return, 3 months bank statements, P&L statement)"
}"""

def extract_fields_from_documents(parts_with_labels: list, loan_overrides: dict) -> dict:
    """
    Send all document parts to Gemini and ask it to extract the 27 financial fields.
    Returns { fields, notes, document_summary }
    """
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not configured")

    gemini = genai.Client(api_key=GEMINI_API_KEY)

    # Build the content list: all document parts first, then the extraction prompt
    contents = []
    for part, _ in parts_with_labels:
        contents.append(part)
    contents.append(types.Part.from_text(text=EXTRACTION_PROMPT))

    response = gemini.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.0,  # deterministic extraction
            response_mime_type="application/json",
        ),
    )

    raw_text = response.text.strip()

    # Strip markdown fences if Gemini adds them despite instruction
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```[a-zA-Z]*\n?", "", raw_text)
        raw_text = re.sub(r"\n?```$", "", raw_text.rstrip())

    parsed = json.loads(raw_text)

    # Validate and ensure all 27 fields exist, apply loan overrides
    fields = parsed.get("fields", {})
    clean = {}
    for f in EXPECTED_FIELDS:
        val = fields.get(f, 0)
        try:
            clean[f] = float(val)
        except (TypeError, ValueError):
            clean[f] = 0.0

    # Apply user-provided loan term overrides (UI inputs take priority)
    for key in ("new_loan_amount", "new_loan_interest_rate", "new_loan_term_years"):
        if key in loan_overrides and loan_overrides[key] not in (None, "", 0, "0"):
            try:
                clean[key] = float(loan_overrides[key])
            except (TypeError, ValueError):
                pass

    return {
        "fields": clean,
        "notes": parsed.get("notes", ""),
        "document_summary": parsed.get("document_summary", ""),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — MCP TOOL: compute financial metrics
# ══════════════════════════════════════════════════════════════════════════════

async def _call_mcp_tool(tool_params: dict) -> dict:
    server_params = StdioServerParameters(
        command=PYTHON_EXEC,
        args=[MCP_SERVER_SCRIPT],
        env=None,
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            tool_names = [t.name for t in tools.tools]
            if "calculate_financial_metrics" not in tool_names:
                raise RuntimeError(f"MCP tool not found. Available: {tool_names}")
            result = await session.call_tool(
                name="calculate_financial_metrics",
                arguments=tool_params,
            )
            if result.content:
                item = result.content[0]
                if hasattr(item, "text"):
                    return json.loads(item.text)
    return {}


def run_mcp_tool_sync(tool_params: dict) -> dict:
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_call_mcp_tool(tool_params))
    finally:
        loop.close()


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — GEMINI: Credit analysis on computed metrics
# ══════════════════════════════════════════════════════════════════════════════

def analyze_with_gemini(metrics: dict, extracted: dict, doc_summary: str) -> str:
    """
    Send the computed financial metrics + document context to Gemini
    for a full credit underwriting analysis.
    """
    if not GEMINI_API_KEY:
        return "AI analysis unavailable — GEMINI_API_KEY not configured."

    try:
        gemini = genai.Client(api_key=GEMINI_API_KEY)

        prompt = f"""You are a senior credit analyst at a commercial bank writing the Financial Analysis section of a Credit Approval Memo (CAM).

## Documents Analyzed
{doc_summary}

## Extraction Notes
{extracted.get('notes', 'N/A')}

## Extracted Financial Data
{json.dumps(extracted.get('fields', {}), indent=2)}

## Computed Financial Metrics
{json.dumps(metrics, indent=2)}

YOUR TASK: Write a concise, professional financial summary narrative based strictly on the provided data. 
Format your output EXACTLY with these 5 inline headers (bolded), followed by your analysis. Do not include a main title, introductory, or concluding paragraphs. 

**Earnings & trends.** [Evaluate revenue, gross margin, EBITDA, and profitability trends]
**Cash flow quality.** [Evaluate operating cash flow, capex, distributions, and working capital cycle]
**Balance sheet.** [Evaluate leverage (debt-to-worth, debt-to-EBITDA) and liquidity (current ratio, cash position)]
**Repayment capacity.** [Evaluate historical DSCR, pro forma DSCR after new loan, and FCCR. Mention if policies are met]
**Risks to monitor.** [List 2-3 specific financial risks identified from the data]
"""
        response = gemini.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text

    except Exception as e:
        return f"AI analysis error: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
#  FLASK ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/extract", methods=["POST"])
def extract():
    """Step 1: Upload documents and extract raw fields"""
    uploaded = request.files.getlist("files[]")
    if not uploaded:
        single = request.files.get("file")
        if single: uploaded = [single]

    if not uploaded: return jsonify({"error": "No files uploaded."}), 400

    file_list = [(f.filename, f.read()) for f in uploaded if f.filename]
    if not file_list: return jsonify({"error": "Uploaded files are empty."}), 400

    loan_overrides = {
        "new_loan_amount": request.form.get("new_loan_amount", 0),
        "new_loan_interest_rate": request.form.get("new_loan_rate", 0),
        "new_loan_term_years": request.form.get("new_loan_years", 0),
    }

    try:
        parts_with_labels = prepare_document_parts(file_list)
        extracted = extract_fields_from_documents(parts_with_labels, loan_overrides)
        
        return jsonify({
            "fields": extracted["fields"],
            "extraction_notes": extracted.get("notes", ""),
            "document_summary": extracted.get("document_summary", ""),
            "files_processed": [fn for fn, _ in file_list]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analyze_financials", methods=["POST"])
def analyze_financials():
    """Step 2: Take edited fields, run MCP, and generate CAM narrative"""
    data = request.json
    tool_params = data.get("fields", {})
    extracted_context = {
        "fields": tool_params,
        "notes": data.get("extraction_notes", ""),
        "document_summary": data.get("document_summary", "")
    }

    try:
        metrics = run_mcp_tool_sync(tool_params)
        ai_analysis = analyze_with_gemini(
            metrics,
            extracted_context,
            extracted_context["document_summary"]
        )
        return jsonify({
            "metrics": metrics,
            "ai_analysis": ai_analysis
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/s3/folders", methods=["GET"])
def s3_folders():
    """Step 1 of the S3 browser: list top-level 'folders' (common prefixes) in the bucket."""
    try:
        s3 = _get_s3_client()
        paginator = s3.get_paginator("list_objects_v2")
        folders = []
        for page in paginator.paginate(Bucket=S3_BUCKET_NAME, Delimiter="/"):
            for cp in page.get("CommonPrefixes", []):
                prefix = cp["Prefix"]
                folders.append({"name": prefix.rstrip("/").split("/")[-1], "prefix": prefix})
        return jsonify({"bucket": S3_BUCKET_NAME, "folders": folders})
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 400
    except (BotoCoreError, ClientError) as e:
        return jsonify({"error": f"Could not list S3 folders: {e}"}), 502


@app.route("/s3/files", methods=["GET"])
def s3_files():
    """Step 2 of the S3 browser: list the files inside a chosen folder (prefix)."""
    prefix = request.args.get("prefix", "")
    if not prefix:
        return jsonify({"error": "Missing 'prefix' query parameter."}), 400

    try:
        s3 = _get_s3_client()
        paginator = s3.get_paginator("list_objects_v2")
        files = []
        for page in paginator.paginate(Bucket=S3_BUCKET_NAME, Prefix=prefix, Delimiter="/"):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key == prefix or key.endswith("/"):
                    continue  # skip the folder marker itself and nested sub-folder markers
                files.append({
                    "key": key,
                    "name": key.split("/")[-1],
                    "size": obj["Size"],
                    "last_modified": obj["LastModified"].isoformat(),
                })
        return jsonify({"prefix": prefix, "files": files})
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 400
    except (BotoCoreError, ClientError) as e:
        return jsonify({"error": f"Could not list S3 files: {e}"}), 502


@app.route("/s3/download", methods=["POST"])
def s3_download():
    """Step 3 of the S3 browser: fetch the user-selected files so the frontend can
    hand them into the existing upload flow (addUploadedFiles -> /extract) unchanged."""
    data = request.json or {}
    keys = data.get("keys", [])
    if not keys:
        return jsonify({"error": "No S3 object keys provided."}), 400

    try:
        s3 = _get_s3_client()
        files = []
        for key in keys:
            obj = s3.get_object(Bucket=S3_BUCKET_NAME, Key=key)
            content = obj["Body"].read()
            name = key.split("/")[-1]
            ext = os.path.splitext(name)[1].lower()
            mime_type = MIME_MAP.get(ext, obj.get("ContentType") or "application/octet-stream")
            files.append({
                "name": name,
                "key": key,
                "mime_type": mime_type,
                "content_base64": base64.b64encode(content).decode("ascii"),
            })
        return jsonify({"files": files})
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 400
    except (BotoCoreError, ClientError) as e:
        return jsonify({"error": f"Could not download S3 files: {e}"}), 502


@app.route("/health")
def health():
    return jsonify({"status": "ok", "mcp_server": MCP_SERVER_SCRIPT})


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  FinSight AI — Document-Aware MCP Client")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False)