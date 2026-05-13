"""Rule-based AI insight generator for Parcl AI."""

import pandas as pd
import numpy as np


def generate_insights(clients: pd.DataFrame, props: pd.DataFrame = None) -> list[dict]:
    insights = []

    # Loan insights
    loan_pct = clients["loan_applied"].eq("Yes").mean() * 100
    insights.append({
        "icon": "💳",
        "color": "#00e5ff",
        "title": "Loan Dependency",
        "text": f"{loan_pct:.1f}% of buyers applied for a loan — financing is a critical conversion lever.",
    })

    # Top country
    top_country = clients["country"].value_counts().idxmax()
    top_pct = clients["country"].value_counts().iloc[0] / len(clients) * 100
    insights.append({
        "icon": "🌍",
        "color": "#a855f7",
        "title": "Geographic Concentration",
        "text": f"{top_country} dominates buyer origin at {top_pct:.1f}% — consider localised campaigns.",
    })

    # Investment vs home
    inv_pct = clients["acquisition_purpose"].eq("Investment").mean() * 100
    insights.append({
        "icon": "📈",
        "color": "#f59e0b",
        "title": "Investment Intent",
        "text": f"{inv_pct:.1f}% of clients are investment-focused — high-yield property bundles can increase deal size.",
    })

    # Satisfaction
    avg_sat = clients["satisfaction_score"].mean()
    insights.append({
        "icon": "⭐",
        "color": "#ec4899",
        "title": "Satisfaction Index",
        "text": f"Average satisfaction is {avg_sat:.2f}/5. {'Top performers drive referrals — activate reward programs.' if avg_sat >= 3.5 else 'Below-average satisfaction signals a need for post-sale support improvement.'}",
    })

    # Corporate
    corp_pct = clients["client_type"].eq("Corporate").mean() * 100
    insights.append({
        "icon": "🏢",
        "color": "#10b981",
        "title": "Corporate Segment",
        "text": f"Corporate clients represent {corp_pct:.1f}% of the buyer base — a targeted B2B sales channel could unlock bulk deals.",
    })

    # Gender
    male_pct = clients["gender"].eq("M").mean() * 100
    insights.append({
        "icon": "👥",
        "color": "#3b82f6",
        "title": "Gender Split",
        "text": f"Male buyers account for {male_pct:.1f}%. {'Balanced targeting recommended.' if 40 < male_pct < 60 else 'Skewed ratio — tailor creative assets accordingly.'}",
    })

    # Referral
    top_ref = clients["referral_channel"].value_counts().idxmax()
    ref_pct = clients["referral_channel"].value_counts().iloc[0] / len(clients) * 100
    insights.append({
        "icon": "📣",
        "color": "#f97316",
        "title": "Top Referral Channel",
        "text": f"'{top_ref}' drives {ref_pct:.1f}% of leads — double down on this channel for CAC efficiency.",
    })

    # Top region
    top_region = clients["region"].value_counts().idxmax()
    insights.append({
        "icon": "📍",
        "color": "#8b5cf6",
        "title": "Hottest Region",
        "text": f"{top_region} leads in buyer concentration. Geographic expansion adjacently could capture untapped demand.",
    })

    if props is not None:
        try:
            avg_price = props["sale_price_num"].mean()
            insights.append({
                "icon": "🏠",
                "color": "#00e5ff",
                "title": "Average Transaction Value",
                "text": f"Mean property transaction is ${avg_price:,.0f}. Premium inventory mix could push ATV upward.",
            })
        except:
            pass

    return insights


def segment_recommendations(segment_name: str) -> dict:
    recs = {
        "First-Time Buyers": {
            "marketing": "Run first-home educational webinars; partner with mortgage brokers for bundled offers.",
            "product": "Prioritise affordable starter units with flexible payment plans.",
            "risk": "High loan dependency — robust pre-qualification reduces default risk.",
        },
        "Global Investors": {
            "marketing": "Target via LinkedIn, international property expos, and premium finance publications.",
            "product": "Showcase multi-unit investment packages with strong rental yield projections.",
            "risk": "Currency risk exposure — offer FX-hedged financing options.",
        },
        "Corporate Buyers": {
            "marketing": "Dedicated B2B account managers; quarterly portfolio review sessions.",
            "product": "Office and mixed-use units with corporate lease structures.",
            "risk": "Concentration risk — avoid over-exposure to single corporate clients.",
        },
        "Luxury Investors": {
            "marketing": "Exclusive pre-sale events; high-touch white-glove service model.",
            "product": "Penthouses and signature units with bespoke interior packages.",
            "risk": "Cyclical sensitivity — liquidity management is key during downturns.",
        },
        "Loan-Dependent Buyers": {
            "marketing": "In-app financing calculators; co-marketing with lender partners.",
            "product": "Entry-level to mid-tier units with long loan tenures.",
            "risk": "Interest rate sensitivity — proactive refinancing advisory reduces churn.",
        },
    }
    default = {
        "marketing": "Targeted digital campaigns with personalised property recommendations.",
        "product": "Diversified portfolio offering across unit types.",
        "risk": "Standard due-diligence and KYC protocols apply.",
    }
    return recs.get(segment_name, default)
