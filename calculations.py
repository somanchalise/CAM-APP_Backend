from typing import Any, Dict, Optional
from mcp.server.fastmcp import FastMCP

# Initialize the MCP Server
mcp = FastMCP("Financial Metrics Calculator")

def safe_div(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    """
    Safely divides two numbers. Returns None if denominator is zero or if either input is None.
    """
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator

def calculate_pmt(principal: float, annual_rate: float, years: float) -> float:
    """
    Calculates the standard amortization payment (PMT).
    """
    if principal <= 0 or years <= 0:
        return 0.0
    if annual_rate <= 0:
        return principal / years
    try:
        return (principal * annual_rate) / (1 - (1 + annual_rate) ** -years)
    except (ZeroDivisionError, OverflowError):
        return 0.0

@mcp.tool()
def calculate_financial_metrics(
    # Income Statement Raw Inputs
    revenue: float = 0.0,
    cogs: float = 0.0,
    net_income: float = 0.0,
    interest_expense: float = 0.0,
    tax_expense: float = 0.0,
    depreciation_and_amortization: float = 0.0,
    
    # Balance Sheet Raw Inputs
    cash_and_equivalents: float = 0.0,
    accounts_receivable: float = 0.0,
    inventory: float = 0.0,
    prepaid_expenses: float = 0.0,
    total_current_assets: float = 0.0,
    total_assets: float = 0.0,
    accounts_payable: float = 0.0,
    current_portion_lt_debt: float = 0.0,
    long_term_debt: float = 0.0,
    short_term_borrowings: float = 0.0,
    total_current_liabilities: float = 0.0,
    total_liabilities: float = 0.0,
    total_equity: float = 0.0,
    intangible_assets: float = 0.0,
    
    # Cash Flow Raw Inputs
    cash_flow_from_operations: float = 0.0,
    capital_expenditures: float = 0.0,
    dividends_paid: float = 0.0,
    principal_repayments: float = 0.0,
    
    # Proposed Loan Terms
    new_loan_amount: float = 0.0,
    new_loan_interest_rate: float = 0.0,
    new_loan_term_years: float = 0.0
) -> Dict[str, Any]:
    """
    Calculates intermediate financial metrics and final ratios for underwriting and credit analysis.
    Values that cannot be calculated due to division by zero are returned as null (None).
    """

    # --- 1. BASE METRICS ---
    ebitda = net_income + interest_expense + tax_expense + depreciation_and_amortization
    total_debt = current_portion_lt_debt + long_term_debt + short_term_borrowings
    net_debt = total_debt - cash_and_equivalents
    tangible_net_worth = total_equity - intangible_assets
    historical_debt_service = interest_expense + principal_repayments
    
    new_loan_pmt = calculate_pmt(new_loan_amount, new_loan_interest_rate, new_loan_term_years)
    pro_forma_debt_service = historical_debt_service + new_loan_pmt
    pro_forma_total_debt = total_debt + new_loan_amount

    # --- 2. FINAL METRICS & FORMULAS ---

    # A. Profitability & Margins
    gross_profit = revenue - cogs
    
    gross_margin_pct = safe_div(gross_profit, revenue)
    if gross_margin_pct is not None:
        gross_margin_pct *= 100

    ebitda_margin_pct = safe_div(ebitda, revenue)
    if ebitda_margin_pct is not None:
        ebitda_margin_pct *= 100

    net_margin_pct = safe_div(net_income, revenue)
    if net_margin_pct is not None:
        net_margin_pct *= 100

    roa_pct = safe_div(net_income, total_assets)
    if roa_pct is not None:
        roa_pct *= 100

    roe_pct = safe_div(net_income, total_equity)
    if roe_pct is not None:
        roe_pct *= 100

    # B. Working Capital Cycle
    dso_days = safe_div(accounts_receivable, revenue)
    if dso_days is not None:
        dso_days *= 365

    dio_days = safe_div(inventory, cogs)
    if dio_days is not None:
        dio_days *= 365

    dpo_days = safe_div(accounts_payable, cogs)
    if dpo_days is not None:
        dpo_days *= 365

    if dso_days is not None and dio_days is not None and dpo_days is not None:
        cash_conversion_cycle_days = dso_days + dio_days - dpo_days
    else:
        cash_conversion_cycle_days = None

    # C. Leverage & Liquidity
    current_ratio = safe_div(total_current_assets, total_current_liabilities)
    
    quick_ratio_numerator = total_current_assets - inventory - prepaid_expenses
    quick_ratio = safe_div(quick_ratio_numerator, total_current_liabilities)
    
    debt_to_equity = safe_div(total_debt, total_equity)
    debt_to_ebitda = safe_div(total_debt, ebitda)
    net_debt_to_ebitda = safe_div(net_debt, ebitda)
    total_liabilities_to_tnw = safe_div(total_liabilities, tangible_net_worth)

    # D. Debt Coverage
    historical_dscr = safe_div(ebitda, historical_debt_service)
    
    fccr_numerator = ebitda - tax_expense - capital_expenditures - dividends_paid
    fccr = safe_div(fccr_numerator, historical_debt_service)
    
    ocf_coverage = safe_div(cash_flow_from_operations, historical_debt_service)
    pro_forma_dscr = safe_div(ebitda, pro_forma_debt_service)
    pro_forma_debt_to_ebitda = safe_div(pro_forma_total_debt, ebitda)

    # Return structured output
    return {
        "base_metrics": {
            "ebitda": ebitda,
            "total_debt": total_debt,
            "net_debt": net_debt,
            "tangible_net_worth": tangible_net_worth,
            "historical_debt_service": historical_debt_service,
            "new_loan_pmt": new_loan_pmt,
            "pro_forma_debt_service": pro_forma_debt_service,
            "pro_forma_total_debt": pro_forma_total_debt
        },
        "profitability_and_margins": {
            "gross_profit": gross_profit,
            "gross_margin_pct": gross_margin_pct,
            "ebitda_margin_pct": ebitda_margin_pct,
            "net_margin_pct": net_margin_pct,
            "roa_pct": roa_pct,
            "roe_pct": roe_pct
        },
        "working_capital_cycle": {
            "dso_days": dso_days,
            "dio_days": dio_days,
            "dpo_days": dpo_days,
            "cash_conversion_cycle_days": cash_conversion_cycle_days
        },
        "leverage_and_liquidity": {
            "current_ratio": current_ratio,
            "quick_ratio": quick_ratio,
            "debt_to_equity": debt_to_equity,
            "debt_to_ebitda": debt_to_ebitda,
            "net_debt_to_ebitda": net_debt_to_ebitda,
            "total_liabilities_to_tnw": total_liabilities_to_tnw
        },
        "debt_coverage": {
            "historical_dscr": historical_dscr,
            "fccr": fccr,
            "ocf_coverage": ocf_coverage,
            "pro_forma_dscr": pro_forma_dscr,
            "pro_forma_debt_to_ebitda": pro_forma_debt_to_ebitda
        }
    }

if __name__ == "__main__":
    # Start the FastMCP server (supports stdio interface by default)
    mcp.run()

    