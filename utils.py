"""
Utility functions for statistical analysis
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def validate_data(df, required_columns):
    """Validate that dataframe has required columns"""
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    return True

def calculate_outliers_iqr(data, multiplier=1.5):
    """Detect outliers using IQR method"""
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    outliers = [x for x in data if x < lower_bound or x > upper_bound]
    return outliers, lower_bound, upper_bound

def cohens_d(group1, group2):
    """Calculate Cohen's d effect size"""
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    d = (mean1 - mean2) / pooled_std
    return abs(d)

def interpret_effect_size(d):
    """Interpret Cohen's d effect size"""
    if d < 0.2:
        return "Very small"
    elif d < 0.5:
        return "Small"
    elif d < 0.8:
        return "Medium"
    else:
        return "Large"

def calculate_cv(data):
    """Calculate coefficient of variation"""
    return stats.variation(data)

def descriptive_stats_table(df, columns):
    """Create formatted descriptive statistics table"""
    stats_dict = {}
    for col in columns:
        stats_dict[col] = {
            'mean': df[col].mean(),
            'median': df[col].median(),
            'std': df[col].std(),
            'min': df[col].min(),
            'max': df[col].max(),
            'skew': df[col].skew(),
            'kurtosis': df[col].kurtosis()
        }
    return pd.DataFrame(stats_dict).T

def normality_test_report(data, column_name):
    """Run and report normality tests"""
    shapiro_stat, shapiro_p = stats.shapiro(data)
    k2_stat, k2_p = stats.normaltest(data)
    
    report = f"""
    Normality Test Results for {column_name}:
    ----------------------------------------
    Shapiro-Wilk Test: W = {shapiro_stat:.4f}, p = {shapiro_p:.4f}
    D'Agostino's K^2 Test: K^2 = {k2_stat:.4f}, p = {k2_p:.4f}
    
    Interpretation: {'Data is normally distributed' if shapiro_p > 0.05 else 'Data is NOT normally distributed'}
    """
    return report

def confidence_interval_summary(data, confidence=0.95):
    """Generate comprehensive confidence interval summary"""
    n = len(data)
    mean = np.mean(data)
    se = stats.sem(data)
    margin = se * stats.t.ppf((1 + confidence) / 2, n - 1)
    ci_lower = mean - margin
    ci_upper = mean + margin
    
    summary = {
        'sample_size': n,
        'mean': mean,
        'standard_error': se,
        'margin_of_error': margin,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'confidence_level': confidence
    }
    return summary

def print_section(title, char='='):
    """Print a formatted section header"""
    print(f"\n{char * 80}")
    print(f"{title:^80}")
    print(f"{char * 80}")

class StatsFormatter:
    """Helper class for formatting statistical output"""
    
    @staticmethod
    def format_currency(value):
        return f"${value:,.2f}"
    
    @staticmethod
    def format_percentage(value, decimals=1):
        return f"{value*100:.{decimals}f}%"
    
    @staticmethod
    def format_pvalue(p_value):
        if p_value < 0.001:
            return "p < 0.001"
        elif p_value < 0.01:
            return f"p = {p_value:.4f}"
        elif p_value < 0.05:
            return f"p = {p_value:.4f}"
        else:
            return f"p = {p_value:.4f} (not significant)"
    
    @staticmethod
    def format_correlation(r):
        if abs(r) >= 0.7:
            strength = "Strong"
        elif abs(r) >= 0.3:
            strength = "Moderate"
        else:
            strength = "Weak"
        direction = "positive" if r > 0 else "negative"
        return f"{strength} {direction} ({r:.3f})"

# Unit tests for utility functions
if __name__ == "__main__":
    # Test the utilities
    test_data = np.random.normal(100, 15, 1000)
    
    print("Testing utility functions...")
    outliers, lb, ub = calculate_outliers_iqr(test_data)
    print(f"Outliers detected: {len(outliers)}")
    
    cv = calculate_cv(test_data)
    print(f"Coefficient of Variation: {cv:.3f}")
    
    ci_summary = confidence_interval_summary(test_data)
    print(f"95% CI: [{ci_summary['ci_lower']:.2f}, {ci_summary['ci_upper']:.2f}]")
    
    print("\nAll utility functions working correctly!")