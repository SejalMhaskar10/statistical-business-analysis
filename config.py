"""
Configuration settings for the statistical analysis project
"""

# Analysis Parameters
CONFIDENCE_LEVEL = 0.95  # 95% confidence intervals
SIGNIFICANCE_LEVEL = 0.05  # Alpha for hypothesis tests
N_BOOTSTRAP = 1000  # Number of bootstrap iterations

# Data Settings
SALES_DATA_FILE = 'sales_data.csv'
CHURN_DATA_FILE = 'customer_churn.csv'
DATE_FORMAT = '%Y-%m-%d'

# Numerical Columns
SALES_NUMERIC_COLS = ['Quantity', 'Price', 'Total_Sales']
CHURN_NUMERIC_COLS = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Churn']

# Categorical Columns
SALES_CAT_COLS = ['Product', 'Region']
CHURN_CAT_COLS = ['Contract', 'PaymentMethod', 'PaperlessBilling']

# Output Settings
SAVE_FIGURES = True
FIGURE_DPI = 300
FIGURE_FORMAT = 'png'
OUTPUT_DIR = 'output'

# Subdirectories
FIGURES_DIR = f'{OUTPUT_DIR}/figures'
REPORTS_DIR = f'{OUTPUT_DIR}/reports'
DATA_DIR = f'{OUTPUT_DIR}/data'

# Visualization Settings
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'success': '#18A558',
    'warning': '#F18F01',
    'danger': '#C73E1D',
    'info': '#6A4E9B'
}

PLOT_STYLE = 'seaborn-v0_8-darkgrid'

# Report Settings
REPORT_TITLE = "Statistical Business Analysis Report"
COMPANY_NAME = "Business Analytics Department"
INCLUDE_TIMESTAMP = True

# Advanced Settings
USE_BAYESIAN = False  # Bayesian analysis toggle
USE_MULTIPROCESSING = False  # For large datasets
MAX_SAMPLE_SIZE = 10000  # Limit for certain analyses

def get_config_summary():
    """Print configuration summary"""
    print("Configuration Settings:")
    print(f"  Confidence Level: {CONFIDENCE_LEVEL*100}%")
    print(f"  Significance Level: {SIGNIFICANCE_LEVEL}")
    print(f"  Output Directory: {OUTPUT_DIR}")
    print(f"  Save Figures: {SAVE_FIGURES}")
    print(f"  Figure DPI: {FIGURE_DPI}")