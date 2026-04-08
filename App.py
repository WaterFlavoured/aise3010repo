"""
RBC Credit Card Eligibility  Inference App (Gradio)
======================================================
Run AFTER training:
    python app.py

The model is loaded ONCE at startup. No re-training occurs here.
"""

import json
import os
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).parent
CKPT_DIR = ROOT / "checkpoints"

NUMERIC_FEATURES = [
    "minimum_annual_income",
    "minimum_household_income",
    "max_days_past_due",
]
BINARY_FEATURES = [
    "housing_municipal",
    "housing_coop",
    "housing_office",
    "is_high_risk",
    "student_option",
]

TIER_LABELS = {
    0: "Elite / Infinite Privilege",
    1: "Premium Infinite / World Elite",
    2: "Mid-Tier Platinum / Gold",
    3: "Standard / No Annual Fee",
    4: "Entry Level / Student",
}

# Full card data: description, rewards, benefits, and which applicant factors drive the score
CARD_DATA = {
    "Avion Visa Infinite Privilege": {
        "desc": "RBC's top-tier travel rewards card for high-income earners. The highest-tier Avion card available.",
        "rewards": [
            "1.25 Avion points per $1 spent on all purchases",
            "2 Avion points per $1 on travel booked through RBC",
            "Points transfer to major airline loyalty programs (British Airways, WestJet, and more)",
        ],
        "benefits": [
            "Airport lounge access (Visa Airport Companion Program)",
            "Comprehensive travel insurance including emergency medical, trip cancellation, and flight delay",
            "Mobile device insurance",
            "Rental car collision coverage",
            "Concierge service",
        ],
        "score_factors": [
            "Requires personal income of $200,000+ or household income of $200,000+",
            "High-risk applicants are not eligible for this tier",
            "Strong credit history (low or zero days past due) significantly improves score",
            "Standard housing type (not municipal or co-op) correlates with higher score",
        ],
    },
    "Avion Visa Infinite": {
        "desc": "A premium travel rewards card with strong Avion point earning and broad travel insurance.",
        "rewards": [
            "1 Avion point per $1 on all purchases",
            "1.5 Avion points per $1 on eligible travel purchases",
            "Points transferable to airline partners",
        ],
        "benefits": [
            "Comprehensive travel insurance (emergency medical, trip cancellation, baggage delay)",
            "Mobile device insurance",
            "Rental car collision coverage",
            "Visa Infinite dining and concierge benefits",
        ],
        "score_factors": [
            "Requires personal income of $60,000+ or household income of $100,000+",
            "Low days past due improves score",
            "Non-student applicants with strong income profile score highest",
        ],
    },
    "British Airways Visa Infinite": {
        "desc": "Earn Avios points redeemable on British Airways, Iberia, and partner airlines.",
        "rewards": [
            "1 Avios per $1 spent on all purchases",
            "2 Avios per $1 on British Airways purchases",
            "Avios transfer to British Airways Executive Club",
        ],
        "benefits": [
            "Travel insurance including emergency medical and trip cancellation",
            "Rental car collision coverage",
            "Visa Infinite concierge service",
        ],
        "score_factors": [
            "Requires personal income of $60,000+ or household income of $100,000+",
            "Similar income profile to Avion Visa Infinite,model scores these together",
            "Low days past due improves score",
        ],
    },
    "Cathay Pacific Visa Platinum": {
        "desc": "Earn Asia Miles redeemable on Cathay Pacific and over 40 airline partners.",
        "rewards": [
            "1 Asia Mile per $1 spent",
            "Bonus Asia Miles on Cathay Pacific purchases",
            "Asia Miles redeemable for flights, upgrades, and hotel stays",
        ],
        "benefits": [
            "Travel accident insurance",
            "Flight delay and baggage insurance",
            "Rental car collision coverage",
        ],
        "score_factors": [
            "Requires personal income of $60,000+ or household income of $100,000+",
            "Suited to applicants who frequently fly Cathay Pacific routes",
            "Low days past due improves score",
        ],
    },
    "CB Preferred World Elite": {
        "desc": "A cash back card with World Elite Mastercard status and elevated earning on everyday spending.",
        "rewards": [
            "1.5% cash back on all purchases",
            "2% cash back on grocery and gas purchases at eligible retailers",
            "Cash back applied as statement credit annually",
        ],
        "benefits": [
            "World Elite Mastercard benefits including travel and lifestyle perks",
            "Travel accident and trip cancellation insurance",
            "Mobile device insurance",
            "Rental car collision coverage",
        ],
        "score_factors": [
            "Requires personal income of $80,000+ or household income of $150,000+",
            "Strong income profile relative to other mid-premium cards drives higher score",
            "Low days past due improves score",
        ],
    },
    "More Rewards Visa Infinite": {
        "desc": "Best for grocery shoppers. Earn More Rewards points at Sobeys, IGA, Safeway, FreshCo and partner stores.",
        "rewards": [
            "5 More Rewards points per $1 at Sobeys-banner grocery stores",
            "1 More Rewards point per $1 on all other purchases",
            "Points redeemable for free groceries",
        ],
        "benefits": [
            "Travel insurance including emergency medical",
            "Mobile device insurance",
            "Visa Infinite concierge service",
        ],
        "score_factors": [
            "Requires personal income of $60,000+ or household income of $100,000+",
            "Applicants with moderate-to-high income and clean credit history score well",
        ],
    },
    "WestJet RBC World Elite": {
        "desc": "The top WestJet card. Earn WestJet dollars and receive a companion voucher every year.",
        "rewards": [
            "2% back in WestJet dollars on WestJet purchases",
            "1.5% back in WestJet dollars on all other purchases",
            "Annual round-trip companion voucher (starting from $99)",
        ],
        "benefits": [
            "First checked bag free for you and up to 8 travel companions",
            "Travel insurance including emergency medical and trip cancellation",
            "Lounge access through Visa Airport Companion",
        ],
        "score_factors": [
            "Requires personal income of $80,000+ or household income of $150,000+",
            "Higher income threshold than standard Infinite cards",
            "Low days past due and non-high-risk profile improves score",
        ],
    },
    "Avion Visa Platinum": {
        "desc": "Earn Avion points without the premium annual fee of the Infinite tier.",
        "rewards": [
            "1 Avion point per $1 on all purchases",
            "Points transferable to airline partners",
        ],
        "benefits": [
            "Travel accident insurance",
            "Purchase protection and extended warranty",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Scores higher when income is present but below Infinite thresholds",
            "Moderate days past due still acceptable",
        ],
    },
    "ION+ Visa": {
        "desc": "Earn Avion points on everyday spending categories with no annual fee.",
        "rewards": [
            "3 Avion points per $1 on groceries, gas, streaming, and rides",
            "1 Avion point per $1 on all other purchases",
            "No annual fee",
        ],
        "benefits": [
            "Purchase protection",
            "Extended warranty",
            "Mobile device insurance",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Mid-range days past due still acceptable",
            "Scores well for applicants with some credit history but no premium income",
        ],
    },
    "U.S. Dollar Visa Gold": {
        "desc": "A USD-denominated card that eliminates foreign exchange fees on US dollar transactions.",
        "rewards": [
            "No points program,benefit is avoiding currency conversion fees",
            "Holds a USD balance so you pay in US dollars directly",
        ],
        "benefits": [
            "No foreign transaction fees on USD purchases",
            "Travel accident insurance",
            "Purchase protection",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Non-student card,no student option",
            "Suited to applicants who regularly spend or travel in the US",
            "Days past due up to 3 still acceptable",
        ],
    },
    "Cash Back Mastercard": {
        "desc": "Simple flat-rate cash back with no annual fee.",
        "rewards": [
            "2% cash back on gas and grocery purchases",
            "1% cash back on all other purchases",
            "No annual fee",
        ],
        "benefits": [
            "Purchase protection",
            "Extended warranty",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Accessible to applicants with moderate credit history",
        ],
    },
    "ION Visa": {
        "desc": "An entry-level Avion points card with no income requirement and no annual fee.",
        "rewards": [
            "1.5 Avion points per $1 on groceries, gas, streaming, and rides",
            "1 Avion point per $1 on all other purchases",
            "No annual fee",
        ],
        "benefits": [
            "Purchase protection",
            "Extended warranty",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Designed for applicants building or starting their credit history",
        ],
    },
    "WestJet RBC Mastercard": {
        "desc": "Earn WestJet dollars on everyday spending with no annual fee.",
        "rewards": [
            "1.5% back in WestJet dollars on WestJet purchases",
            "1% back in WestJet dollars on all other purchases",
            "No annual fee",
        ],
        "benefits": [
            "Travel accident insurance",
            "Purchase protection",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Accessible entry point into the WestJet rewards ecosystem",
        ],
    },
    "More Rewards RBC Visa": {
        "desc": "Earn More Rewards points at Sobeys-banner stores with no annual fee.",
        "rewards": [
            "3 More Rewards points per $1 at Sobeys, IGA, Safeway and partners",
            "1 More Rewards point per $1 on all other purchases",
            "No annual fee",
        ],
        "benefits": [
            "Purchase protection",
            "Extended warranty",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Good fit for regular grocery shoppers at Sobeys-banner stores",
        ],
    },
    "RBC Visa Platinum (No Fee)": {
        "desc": "A classic no-fee card with basic RBC rewards and standard features.",
        "rewards": [
            "1 RBC Rewards point per $1 on eligible purchases",
            "Points redeemable for merchandise, gift cards, or travel",
            "No annual fee",
        ],
        "benefits": [
            "Purchase protection",
            "Extended warranty",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Broad eligibility,suits a wide range of credit profiles",
        ],
    },
    "RateAdvantage Visa": {
        "desc": "A low variable interest rate card. Best if you occasionally carry a balance.",
        "rewards": [
            "No rewards program",
            "Benefit is a lower interest rate, reducing cost of carrying a balance",
        ],
        "benefits": [
            "Low variable purchase interest rate",
            "Purchase protection",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Suited to applicants who may not always pay their full balance each month",
        ],
    },
    "Rewards+ Visa": {
        "desc": "Earn RBC Rewards points on everyday purchases with no annual fee.",
        "rewards": [
            "1 RBC Rewards point per $1 on eligible purchases",
            "Bonus points on select categories",
            "No annual fee",
        ],
        "benefits": [
            "Purchase protection",
            "Extended warranty",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Broad eligibility across most credit profiles",
        ],
    },
    "Visa Classic Low Rate": {
        "desc": "A low fixed interest rate card for applicants who regularly carry a balance month to month.",
        "rewards": [
            "No rewards program",
            "Core benefit is a fixed low interest rate to minimize interest charges",
        ],
        "benefits": [
            "Low fixed purchase interest rate",
            "Purchase protection",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Best suited to applicants managing existing debt or building credit",
        ],
    },
    "moi RBC Visa": {
        "desc": "Earn moi loyalty points at Metro, Jean Coutu, and participating partners.",
        "rewards": [
            "Earn moi points at Metro grocery stores and Jean Coutu pharmacies",
            "Points redeemable for discounts on groceries and pharmacy purchases",
            "No annual fee",
        ],
        "benefits": [
            "Purchase protection",
            "Extended warranty",
        ],
        "score_factors": [
            "No minimum income requirement",
            "Student applicants are eligible",
            "Best for applicants who regularly shop at Metro or Jean Coutu",
        ],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Model definition (must match train.py exactly)
# ─────────────────────────────────────────────────────────────────────────────
class TabTransformerBackbone(nn.Module):
    def __init__(self, n_numeric, n_binary, cfg):
        super().__init__()
        ed = cfg["embed_dim"]
        self.num_proj = nn.Sequential(
            nn.Linear(n_numeric, ed), nn.LayerNorm(ed), nn.ReLU()
        )
        self.bin_embeds = nn.ModuleList(
            [nn.Embedding(2, ed) for _ in range(n_binary)]
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=ed,
            nhead=cfg["num_heads"],
            dim_feedforward=cfg["ff_dim"],
            dropout=0.0,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg["num_layers"])
        self.norm = nn.LayerNorm(ed)
        self.out_dim = ed * (1 + n_binary)

    def forward(self, x):
        n_num = 3
        x_num = x[:, :n_num]
        x_bin = x[:, n_num:].long().clamp(0, 1)
        num_tok = self.num_proj(x_num).unsqueeze(1)
        bin_toks = [emb(x_bin[:, i]).unsqueeze(1) for i, emb in enumerate(self.bin_embeds)]
        tokens = torch.cat([num_tok] + bin_toks, dim=1)
        out = self.transformer(tokens)
        return self.norm(out).flatten(1)


class CreditCardClassifier(nn.Module):
    def __init__(self, n_numeric, n_binary, n_classes, cfg):
        super().__init__()
        self.backbone = TabTransformerBackbone(n_numeric, n_binary, cfg)
        feat_dim = self.backbone.out_dim
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


# ─────────────────────────────────────────────────────────────────────────────
# Load model once at startup
# ─────────────────────────────────────────────────────────────────────────────
def load_model():
    ckpt = torch.load(CKPT_DIR / "best_model.pt", map_location="cpu")
    cfg = ckpt["cfg"]
    model = CreditCardClassifier(
        ckpt["n_numeric"], ckpt["n_binary"], ckpt["n_classes"], cfg
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scaler = joblib.load(CKPT_DIR / "scaler.pkl")
    le = joblib.load(CKPT_DIR / "label_encoder.pkl")
    with open(CKPT_DIR / "card_meta.json") as f:
        card_meta = json.load(f)
    return model, scaler, le, card_meta


try:
    MODEL, SCALER, LE, CARD_META = load_model()
    MODEL_LOADED = True
    LOAD_ERROR = ""
except Exception as e:
    MODEL_LOADED = False
    LOAD_ERROR = str(e)


# ─────────────────────────────────────────────────────────────────────────────
# Inference logic
# ─────────────────────────────────────────────────────────────────────────────
def predict(
    annual_income,
    household_income,
    max_dpd,
    housing_type,
    is_high_risk,
    is_student,
    top_k,
    confidence_threshold,
):
    if not MODEL_LOADED:
        return f"Model not loaded. Please run `python train.py` first.\nError: {LOAD_ERROR}", "", ""

    housing_municipal = 1 if housing_type == "Municipal / Social Housing" else 0
    housing_coop      = 1 if housing_type == "Co-operative Housing" else 0
    housing_office    = 1 if housing_type == "Employer / Company Housing" else 0

    x_num = np.array([[annual_income, household_income, max_dpd]], dtype=np.float32)
    x_num_scaled = SCALER.transform(x_num)
    x_bin = np.array(
        [[housing_municipal, housing_coop, housing_office,
          int(is_high_risk), int(is_student)]],
        dtype=np.float32,
    )
    X = np.concatenate([x_num_scaled, x_bin], axis=1).astype(np.float32)

    with torch.no_grad():
        logits = MODEL(torch.tensor(X))
        probs = torch.softmax(logits, dim=1).squeeze().numpy()

    sorted_idx = np.argsort(probs)[::-1]
    cards = LE.classes_

    approved = []
    denied = []

    for idx in sorted_idx:
        card = cards[idx]
        prob = float(probs[idx])
        meta = CARD_META.get(card, {})
        tier = meta.get("tier", -1)
        student_ok = meta.get("student_option", False)

        reasons = []
        eligible = True

        if annual_income < _get_min_income(card) and not student_ok:
            eligible = False
            reasons.append(f"Personal income below required minimum of ${_get_min_income(card):,}")
        if household_income < _get_min_household(card) and not student_ok:
            eligible = False
            reasons.append(f"Household income below required minimum of ${_get_min_household(card):,}")
        if is_high_risk and tier == 0:
            eligible = False
            reasons.append("High-risk applicants are not eligible for Privilege-tier cards")

        card_info  = CARD_DATA.get(card, {})
        entry = {
            "card": card,
            "prob": prob,
            "tier": tier,
            "tier_label": TIER_LABELS.get(tier, ""),
            "desc": card_info.get("desc", ""),
            "rewards": card_info.get("rewards", []),
            "benefits": card_info.get("benefits", []),
            "score_factors": card_info.get("score_factors", []),
            "reasons": reasons,
            "eligible": eligible,
        }

        if eligible and prob >= confidence_threshold:
            approved.append(entry)
        else:
            denied.append(entry)

    approved_subset = approved[:int(top_k)]
    denied_subset   = denied[:int(top_k)]

    # Normalize each list independently so the best card in each = 100%
    def normalize(entries):
        if not entries:
            return entries
        best = max(e["prob"] for e in entries)
        if best == 0:
            return entries
        for e in entries:
            e["prob"] = e["prob"] / best
        return entries

    approved_subset = normalize(approved_subset)
    denied_subset   = normalize(denied_subset)

    approved_md = _format_approved(approved_subset)
    denied_md   = _format_denied(denied_subset)
    summary     = _format_summary(approved_subset, annual_income, is_student, is_high_risk)

    return summary, approved_md, denied_md


def _get_min_income(card):
    return {
        "Avion Visa Infinite Privilege": 200000,
        "Avion Visa Infinite": 60000,
        "British Airways Visa Infinite": 60000,
        "Cathay Pacific Visa Platinum": 60000,
        "More Rewards Visa Infinite": 60000,
        "CB Preferred World Elite": 80000,
        "WestJet RBC World Elite": 80000,
    }.get(card, 0)


def _get_min_household(card):
    return {
        "Avion Visa Infinite Privilege": 200000,
        "Avion Visa Infinite": 100000,
        "British Airways Visa Infinite": 100000,
        "Cathay Pacific Visa Platinum": 100000,
        "More Rewards Visa Infinite": 100000,
        "CB Preferred World Elite": 150000,
        "WestJet RBC World Elite": 150000,
    }.get(card, 0)


def _format_approved(entries):
    if not entries:
        return "No eligible cards found for the current profile.\n\nTry lowering the minimum match score slider or adjusting your inputs."
    lines = ["## Eligible Cards\n"]
    for e in entries:
        pct = e["prob"] * 100
        rewards_str  = "\n".join(f"  - {r}" for r in e["rewards"])  if e["rewards"]  else "  - Not available"
        benefits_str = "\n".join(f"  - {b}" for b in e["benefits"]) if e["benefits"] else "  - Not available"
        factors_str  = "  " + " / ".join(e["score_factors"]) if e["score_factors"] else "  General eligibility"
        lines.append(
            f"### {e['card']}\n"
            f"**Category:** {e['tier_label']} | Match score: {pct:.1f}%  \n"
            f"**Score notes:** {factors_str}  \n\n"
            f"**About:** {e['desc']}\n\n"
            f"**Rewards:**\n{rewards_str}\n\n"
            f"**Benefits:**\n{benefits_str}\n"
        )
    return "\n---\n".join(lines)


def _format_denied(entries):
    if not entries:
        return "No ineligible cards to display."
    lines = ["## Cards You Do Not Currently Qualify For\n"]
    for e in entries:
        pct = e["prob"] * 100
        reason_str = "; ".join(e["reasons"]) if e["reasons"] else "Below match threshold"
        lines.append(f"**{e['card']}**,{pct:.1f}%,{reason_str}")
    return "\n\n".join(lines)


def _format_summary(approved, income, is_student, is_high_risk):
    n    = len(approved)
    best = approved[0]["card"] if approved else "None"
    tags = []
    if is_student:   tags.append("Student")
    if is_high_risk: tags.append("High-Risk Flag")
    profile = ", ".join(tags) if tags else "Standard"
    return (
        f"## Your Results\n\n"
        f"**Applicant type:** {profile}  \n"
        f"**Annual personal income:** ${income:,.0f}  \n"
        f"**Cards you qualify for:** {n}  \n"
        f"**Best match:** {best}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# CSS,Arial only, clean layout
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
* { font-family: Arial, sans-serif !important; }
h1, h2, h3, h4, label, button, p, span, div { font-family: Arial, sans-serif !important; }
.gr-button-primary { background-color: #003da5 !important; border-radius: 6px !important; }
"""

# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
with gr.Blocks(css=CSS, title="RBC Credit Card Eligibility Checker") as demo:

    gr.Markdown(
        """
        # RBC Credit Card Eligibility Checker
        Enter your financial profile below and click **Check My Eligibility**.
        The model runs locally,your information is not sent anywhere.
        """
    )

    with gr.Row():

        with gr.Column(scale=1, min_width=340):

            gr.Markdown("### Income")

            annual_income = gr.Number(
                label="Annual Personal Income ($)",
                info="Your gross personal income before taxes, per year. Used to check minimum income requirements on premium cards.",
                value=65000,
                minimum=0,
                maximum=1000000,
            )
            household_income = gr.Number(
                label="Annual Household Income ($)",
                info="The combined gross income of all people in your household. Some cards use this number rather than personal income alone.",
                value=110000,
                minimum=0,
                maximum=2000000,
            )

            gr.Markdown("### Credit History")

            max_dpd = gr.Slider(
                label="Longest overdue payment (days)",
                info="The most days you have ever been late on any bill or payment. 0 means you always pay on time. This is sometimes called Days Past Due (DPD) on credit reports.",
                minimum=0,
                maximum=10,
                step=1,
                value=0,
            )

            gr.Markdown("### Profile")

            housing_type = gr.Radio(
                label="Current housing situation",
                info="Select the type of housing you live in. The majority of applicants select the first option.",
                choices=[
                    "None (private rental or owned home)",
                    "Municipal / Social Housing",
                    "Co-operative Housing",
                    "Employer / Company Housing",
                ],
                value="None (private rental or owned home)",
            )

            is_high_risk = gr.Checkbox(
                label="Flagged as high-risk by a lender or credit bureau",
                info="Check this if you have been informed of elevated credit risk,for example due to a recent bankruptcy, collections account, or fraud alert on your file.",
                value=False,
            )
            is_student = gr.Checkbox(
                label="Current student",
                info="Check this if you are enrolled as a full-time or part-time student. Student cards have no income requirement.",
                value=False,
            )

            gr.Markdown("### Display Options")

            top_k = gr.Slider(
                label="Max cards to show per section",
                info="How many cards to display in each results tab.",
                minimum=1, maximum=19, step=1, value=5,
            )
            confidence_threshold = gr.Slider(
                label="Minimum match score",
                info="A score from 0 to 1 showing how closely your profile matches a card. 0 shows all cards. 0.05 means at least a 5% match. 1.0 would mean a perfect match,rarely reached since the model spreads scores across multiple cards.",
                minimum=0.0, maximum=1.0, step=0.01, value=0.02,
            )

            submit_btn = gr.Button("Check My Eligibility", variant="primary", size="lg")

        with gr.Column(scale=2):
            summary_out = gr.Markdown(
                value="Your results will appear here after you click **Check My Eligibility**."
            )
            with gr.Tabs():
                with gr.Tab("Cards You Qualify For"):
                    approved_out = gr.Markdown()
                with gr.Tab("Cards You Do Not Qualify For"):
                    denied_out = gr.Markdown()

    submit_btn.click(
        fn=predict,
        inputs=[
            annual_income, household_income, max_dpd,
            housing_type, is_high_risk, is_student,
            top_k, confidence_threshold,
        ],
        outputs=[summary_out, approved_out, denied_out],
    )

    gr.Markdown("---\n### Quick Examples")
    gr.Examples(
        examples=[
            [220000, 220000, 0, "None (private rental or owned home)", False, False, 5, 0.02],
            [65000,  110000, 1, "None (private rental or owned home)", False, False, 5, 0.02],
            [25000,  45000,  0, "Municipal / Social Housing",          False, True,  5, 0.02],
            [0,      0,      3, "Co-operative Housing",                True,  True,  5, 0.01],
        ],
        inputs=[
            annual_income, household_income, max_dpd,
            housing_type, is_high_risk, is_student,
            top_k, confidence_threshold,
        ],
        label=None,
    )

    gr.Markdown(
        """
        ---
        **What does the match score mean?**
        The model assigns each card a score between 0 and 1.
        A score of 1.0 would mean the model is certain your profile fits that card perfectly.
        In practice, scores are spread across multiple cards, so individual scores stay low even for strong matches.
        The score reflects how well your profile compares to typical applicants,it is not a guarantee of approval.
        RBC's hard income minimums are enforced separately on top of the score.
        """
    )

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    demo.launch(share=False, server_name="0.0.0.0", server_port=port)