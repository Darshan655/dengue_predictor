import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

doc = docx.Document()

# Page setup: 1 inch margins
sections = doc.sections
for section in sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

# Color palette
PRIMARY_HEX = "1A365D"   # Deep Navy
SECONDARY_HEX = "2B6CB0" # Slate Blue
DARK_HEX = "2D3748"      # Off-black body
LIGHT_BG = "F7FAFC"      # Light grey for tables
BORDER_HEX = "E2E8F0"

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def add_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(24)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)

def add_subtitle(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(18)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(13)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)

def add_h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(16)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)

def add_h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(13)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x2B, 0x6C, 0xB0)

def add_body(text, bold_prefix=""):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(11)
        r_pre.font.bold = True
        r_pre.font.color.rgb = RGBColor(0x2D, 0x37, 0x48)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x2D, 0x37, 0x48)

def add_bullet(text, bold_prefix=""):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(11)
        r_pre.font.bold = True
        r_pre.font.color.rgb = RGBColor(0x2D, 0x37, 0x48)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x2D, 0x37, 0x48)

def add_image_if_exists(filename, width_in_inches=6.0, caption=""):
    if os.path.exists(filename):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(filename, width=Inches(width_in_inches))
        if caption:
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_after = Pt(10)
            r = p_cap.add_run(caption)
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)
            r.font.italic = True
            r.font.color.rgb = RGBColor(0x71, 0x80, 0x96)

def add_styled_table(headers, rows_data):
    tbl = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Format Header
    hdr_cells = tbl.rows[0].cells
    for i, h_text in enumerate(headers):
        hdr_cells[i].text = h_text
        set_cell_background(hdr_cells[i], PRIMARY_HEX)
        set_cell_margins(hdr_cells[i], 120, 120, 140, 140)
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in p.runs:
            run.font.name = "Calibri"
            run.font.bold = True
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            
    # Format Body Rows
    for r_idx, row in enumerate(rows_data):
        cells = tbl.rows[r_idx + 1].cells
        bg = LIGHT_BG if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cells[c_idx].text = str(val)
            set_cell_background(cells[c_idx], bg)
            set_cell_margins(cells[c_idx], 80, 80, 120, 120)
            p = cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.name = "Calibri"
                run.font.size = Pt(9.5)
                run.font.color.rgb = RGBColor(0x2D, 0x37, 0x48)
    doc.add_paragraph().paragraph_format.space_after = Pt(8)

# ==================== DOCUMENT CONTENT ====================
add_title("Predicting Dengue Outbreaks from Weather Patterns")
add_subtitle("Machine Learning Class Project Report | Assignment: How Weather Affects People's Health")

add_h1("1. Project Overview & Motivation")
add_body("Dengue fever is an acute mosquito-borne viral disease caused by four related dengue viruses (DENV 1-4) and transmitted primarily by female Aedes aegypti mosquitoes. It represents an urgent global public health priority, causing an estimated 390 million infections per year across tropical and sub-tropical regions.")
add_body("The biological motivation for linking weather to dengue incidence rests on three established scientific factors:")
add_bullet(" Vector Proliferation: Mosquito reproduction, aquatic larval development, and adult survival depend on temperature and precipitation puddles.", "1.")
add_bullet(" Extrinsic Incubation Period (EIP): The replication kinetics of the dengue virus inside mosquito salivary glands accelerate exponentially in higher temperatures.", "2.")
add_bullet(" Temporal Lag Delay: Because larval emergence, mosquito feeding, viral incubation, human symptom onset, and clinical reporting take consecutive biological steps, weather patterns lead reported dengue outbreaks by 4 to 12 weeks.", "3.")

add_h1("2. Dataset Exploration & Statistical Analysis")
add_body("This project utilizes historical ecological and epidemiological data from DrivenData's benchmark competition ('DengAI: Predicting Disease Spread'), originally recorded by NOAA and the CDC. It features weekly surveillance from two geographically and climatologically contrasting study sites:")
add_bullet(" San Juan, Puerto Rico (sj): A Caribbean island municipality (936 weeks, 1990-2008) characterized by coastal maritime tropical weather, high humidity, and steady trade winds.", "•")
add_bullet(" Iquitos, Peru (iq): An inland Amazonian river basin city (520 weeks, 2000-2010) with an equatorial rainforest climate, year-round rainfall, and distinct diurnal temperature swings.", "•")

add_styled_table(
    ["City", "Data Weeks", "Mean Cases", "Median Cases", "Std Dev", "Max Spike", "Zero-Case Weeks"],
    [
        ["San Juan (sj)", "936 weeks", "34.18", "19.00", "51.38", "461 cases", "0.0%"],
        ["Iquitos (iq)", "520 weeks", "7.56", "5.00", "10.77", "116 cases", "14.8%"]
    ]
)

add_image_if_exists("dengue_eda_overview.png", 6.2, "Figure 1: Exploratory Data Analysis: (Top Left) Longitudinal timeline; (Top Right) Heavy right-skewed case distributions; (Bottom Left) Annual seasonal cycles; (Bottom Right) Pearson correlation coefficients with climate indicators.")

add_h1("3. Feature Engineering & Preprocessing")
add_body("To translate raw weekly measurements into predictive indicators without data leakage:")
add_bullet(" Temporal Forward/Backward Imputation: Missing values in environmental stations and satellite vegetative indexes were imputed strictly within each city sequence using forward fill followed by backward fill.", "1. Imputation:")
add_bullet(" Multi-Scale Lagged Variables: Added 1, 2, 4, 8, and 12-week lags for temperature, precipitation, humidity, and dew point to capture the biological delay between mosquito egg hatching and outbreak peaks.", "2. Lag Engineering:")
add_bullet(" Rolling Window Cumulative Means: Computed 4-week and 8-week moving averages to represent persistent hydrological and thermal habitats.", "3. Rolling Averages:")
add_bullet(" Cyclical Harmonic Encoding: Transformed week-of-year (1-53) into continuous coordinates sin(2*pi*w/52) and cos(2*pi*w/52) to eliminate artificial boundary discontinuities between December and January.", "4. Seasonality:")

add_h1("4. Modeling Strategy & Experimental Results")
add_body("To prevent lookahead leakage in time series forecasting, a strict 80/20 chronological split was used (first 80% of weeks for training, final 20% held out for evaluation). Models were scored on Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).")

add_h2("4.1 Initial Baseline Starter Experiment (Raw Target)")
add_body("Initial runs with naive models using standard squared error loss revealed a classic machine learning pathology: standard models failed to beat the simple median baseline.")

add_styled_table(
    ["City", "Model", "Test MAE", "Test RMSE", "Performance vs Baseline"],
    [
        ["Iquitos (iq)", "Median Baseline", "7.06", "12.33", "Reference Benchmark"],
        ["Iquitos (iq)", "Ridge Regression", "7.63", "12.20", "Underperformed (+8.1% error)"],
        ["Iquitos (iq)", "Random Forest (raw)", "7.80", "12.14", "Underperformed (+10.5% error)"],
        ["Iquitos (iq)", "XGBoost (raw)", "7.73", "12.35", "Underperformed (+9.5% error)"],
        ["San Juan (sj)", "Median Baseline", "20.26", "31.45", "Reference Benchmark"],
        ["San Juan (sj)", "Ridge Regression", "25.73", "34.06", "Underperformed (+27.0% error)"],
        ["San Juan (sj)", "Random Forest (raw)", "23.62", "32.86", "Underperformed (+16.6% error)"],
        ["San Juan (sj)", "XGBoost (raw)", "23.09", "37.87", "Underperformed (+14.0% error)"]
    ]
)

add_body("Root Cause: Because dengue outbreaks produce sudden, severe peaks (up to 461 cases), MSE-minimizing algorithms over-predict normal weeks to hedge against massive squared penalties during spikes. During the majority non-outbreak weeks, this inflates MAE.")

add_h2("4.2 Tuned Ensembles & Log-Transformed Regression")
add_body("By applying a logarithmic transformation ln(1 + y) to the target, the models optimize relative multiplicative risk, naturally compressing extreme tail variations.")

add_styled_table(
    ["City", "Model", "Test MAE", "Test RMSE", "Improvement vs Baseline"],
    [
        ["Iquitos (iq)", "Median Baseline", "7.11", "12.39", "Reference"],
        ["Iquitos (iq)", "Ridge (log-target)", "6.89", "12.22", "-3.1% error"],
        ["Iquitos (iq)", "Tuned Random Forest", "6.99", "12.61", "-1.7% error"],
        ["Iquitos (iq)", "Tuned XGBoost", "6.89", "12.56", "-3.1% error"],
        ["San Juan (sj)", "Median Baseline", "20.32", "31.53", "Reference"],
        ["San Juan (sj)", "Ridge (log-target)", "17.52", "30.22", "-13.8% error"],
        ["San Juan (sj)", "Tuned Random Forest", "16.62", "29.31", "-18.2% error"],
        ["San Juan (sj)", "Tuned XGBoost", "16.47", "30.28", "-18.9% error (Best Tabular)"]
    ]
)

add_image_if_exists("tuned_forecast_sj.png", 6.2, "Figure 2: San Juan Out-of-Sample Test Forecast: Tuned Random Forest and XGBoost track the actual epidemic trajectory significantly closer than the median baseline.")
add_image_if_exists("tuned_forecast_iq.png", 6.2, "Figure 3: Iquitos Out-of-Sample Test Forecast across the held-out evaluation window.")

add_h2("4.3 Deep Learning Extension: Recurrent Neural Network (LSTM)")
add_body("To compare feature engineering against representation learning, a 2-layer Long Short-Term Memory (LSTM) network with 56,641 parameters was constructed in PyTorch. The LSTM ingests a 12-week sliding window of raw weather indicators directly, learning internal temporal dependencies under Huber loss.")

add_styled_table(
    ["City", "Model Architecture", "Test MAE", "Test RMSE", "Overall Standing"],
    [
        ["Iquitos (iq)", "Median Baseline", "7.21", "12.68", "Naive Benchmark"],
        ["Iquitos (iq)", "2-Layer PyTorch LSTM", "6.45", "11.91", "Best Overall (-10.6% MAE, Lowest RMSE)"],
        ["San Juan (sj)", "Median Baseline", "19.65", "31.39", "Naive Benchmark"],
        ["San Juan (sj)", "2-Layer PyTorch LSTM", "16.34", "28.43", "Best Overall (-16.8% MAE, Lowest RMSE)"]
    ]
)

add_image_if_exists("lstm_forecast_sj.png", 6.0, "Figure 4: LSTM Forecast vs Actuals in San Juan, Puerto Rico.")
add_image_if_exists("lstm_training_curves.png", 6.0, "Figure 5: Training and Validation Huber Loss Curves demonstrating smooth convergence with early stopping.")

add_h1("5. Feature Importance & Epidemiological Insights")
add_body("Analysis of Gini impurity reduction from Random Forest models yields key biological findings:")
add_bullet(" Specific Humidity and Dew Point: In San Juan, 4-week and 8-week rolling specific humidity and dew point are the strongest predictors. Aedes aegypti mosquitoes require sustained humidity to prevent dehydration; adult vector survival rates increase dramatically above 75% relative humidity.", "1. Moisture Dominance:")
add_bullet(" The 4 to 12 Week Window: Features with lags of 4 to 8 weeks routinely outrank instantaneous (1-week) weather. This corresponds directly to mosquito breeding (1-2 weeks), viral incubation (8-12 days), and human incubation/reporting delays (2-3 weeks).", "2. Temporal Delay:")
add_bullet(" Diurnal Temperature Fluctuations: In Iquitos, daily temperature range proved highly influential, reflecting the thermal stress that wide temperature drops place on viral replication kinetics.", "3. Temperature Range:")

add_image_if_exists("tuned_feature_importance_sj.png", 5.8, "Figure 6: Top 12 Most Predictive Weather Features in San Juan, PR.")
add_image_if_exists("tuned_feature_importance_iq.png", 5.8, "Figure 7: Top 12 Most Predictive Weather Features in Iquitos, Peru.")

add_h1("6. Limitations & Threats to Validity")
add_bullet(" Weather is Permissive, Not Causative: Favorable weather creates the biological habitat for mosquitoes to breed, but transmission requires infected hosts and circulating viral serotypes.", "1. Ecological Fallacy:")
add_bullet(" Unobserved Serotype Immunity: Dengue features 4 distinct serotypes. Primary infection creates lifelong immunity to that serotype, but cross-reactive antibodies can trigger severe disease (Antibody-Dependent Enhancement) in subsequent infections. Population herd immunity is not captured in weather records.", "2. Missing Immunity Data:")
add_bullet(" Public Health Interventions: Vector control activities (fogging, larviciding, cleanup campaigns) disrupt mosquito populations independently of meteorological patterns.", "3. Human Intervention:")
add_bullet(" Healthcare Reporting Delays: Cases reflect clinical reports with varying diagnostic delays and under-reporting of asymptomatic cases (which comprise up to 70% of infections).", "4. Surveillance Noise:")

add_h1("7. Conclusion & Code Reproduction")
add_body("This project demonstrates that machine learning models incorporating lagged environmental variables, target log-transformations, and cyclical harmonics effectively forecast dengue fever dynamics, significantly outperforming naive baselines. The PyTorch LSTM network delivered the lowest overall error (MAE 16.34 in San Juan, 6.45 in Iquitos).")
add_body("To reproduce the complete pipeline with a single command:")
add_bullet(" python run_all.py (Executes EDA, baseline models, tuned ensembles, and LSTM sequentially)", "•")
add_bullet(" Complete interactive notebook available: dengue_complete_project.ipynb", "•")

doc.save("Dengue_Outbreak_Prediction_Report.docx")
print("Successfully generated Dengue_Outbreak_Prediction_Report.docx")
