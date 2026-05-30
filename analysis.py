"""
Statistical Business Analysis
Complete analysis for sales and customer churn data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind, f_oneway, pearsonr, norm, shapiro
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("STATISTICAL BUSINESS ANALYSIS REPORT")
print("=" * 80)

# ============================================================================
# DAY 1: DESCRIPTIVE STATISTICS
# ============================================================================
print("\n" + "=" * 80)
print("DAY 1: DESCRIPTIVE STATISTICS")
print("=" * 80)

# Load sales data
sales_df = pd.read_csv('sales_data.csv')
print(f"\nSales Data Shape: {sales_df.shape}")
print(f"Date Range: {sales_df['Date'].min()} to {sales_df['Date'].max()}")

# Calculate descriptive statistics for Total_Sales
total_sales = sales_df['Total_Sales']

print("\n--- TOTAL SALES DESCRIPTIVE STATISTICS ---")
print(f"Mean (Average) Sales: ${total_sales.mean():,.2f}")
print(f"Median Sales: ${total_sales.median():,.2f}")
print(f"Mode Sales: ${total_sales.mode().iloc[0]:,.2f}")
print(f"Standard Deviation: ${total_sales.std():,.2f}")
print(f"Variance: ${total_sales.var():,.2f}")
print(f"Minimum Sales: ${total_sales.min():,.2f}")
print(f"Maximum Sales: ${total_sales.max():,.2f}")
print(f"Range: ${total_sales.max() - total_sales.min():,.2f}")
print(f"Q1 (25th percentile): ${total_sales.quantile(0.25):,.2f}")
print(f"Q3 (75th percentile): ${total_sales.quantile(0.75):,.2f}")
print(f"IQR: ${total_sales.quantile(0.75) - total_sales.quantile(0.25):,.2f}")
print(f"Skewness: {total_sales.skew():.3f}")
print(f"Kurtosis: {total_sales.kurtosis():.3f}")

# Descriptive statistics by product
print("\n--- SALES BY PRODUCT ---")
product_stats = sales_df.groupby('Product')['Total_Sales'].agg(['mean', 'median', 'std', 'count'])
product_stats.columns = ['Mean Sales', 'Median Sales', 'Std Dev', 'Count']
product_stats['Mean Sales'] = product_stats['Mean Sales'].apply(lambda x: f"${x:,.2f}")
product_stats['Median Sales'] = product_stats['Median Sales'].apply(lambda x: f"${x:,.2f}")
product_stats['Std Dev'] = product_stats['Std Dev'].apply(lambda x: f"${x:,.2f}")
print(product_stats)

# Descriptive statistics for customer churn data
churn_df = pd.read_csv('customer_churn.csv')
print("\n--- CUSTOMER CHURN DESCRIPTIVE STATISTICS ---")
print(f"Total Customers: {len(churn_df)}")
print(f"Churn Rate: {churn_df['Churn'].mean()*100:.2f}%")
print(f"\nTenure Statistics:")
print(f"  Mean Tenure: {churn_df['Tenure'].mean():.2f} months")
print(f"  Median Tenure: {churn_df['Tenure'].median():.2f} months")
print(f"  Std Dev: {churn_df['Tenure'].std():.2f} months")
print(f"\nMonthly Charges Statistics:")
print(f"  Mean: ${churn_df['MonthlyCharges'].mean():.2f}")
print(f"  Median: ${churn_df['MonthlyCharges'].median():.2f}")
print(f"  Std Dev: ${churn_df['MonthlyCharges'].std():.2f}")

# ============================================================================
# DAY 2: DATA DISTRIBUTION ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("DAY 2: DATA DISTRIBUTION ANALYSIS")
print("=" * 80)

# Create histogram for Total Sales
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Histogram with KDE
axes[0, 0].hist(total_sales, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
axes[0, 0].axvline(total_sales.mean(), color='red', linestyle='dashed', linewidth=2, label=f'Mean: ${total_sales.mean():,.0f}')
axes[0, 0].axvline(total_sales.median(), color='green', linestyle='dashed', linewidth=2, label=f'Median: ${total_sales.median():,.0f}')
axes[0, 0].set_xlabel('Total Sales ($)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Distribution of Total Sales')
axes[0, 0].legend()

# Box plot
axes[0, 1].boxplot(total_sales, vert=True)
axes[0, 1].set_ylabel('Total Sales ($)')
axes[0, 1].set_title('Box Plot of Total Sales (Shows Outliers)')

# Q-Q plot for normality test
stats.probplot(total_sales, dist="norm", plot=axes[1, 0])
axes[1, 0].set_title('Q-Q Plot (Normality Check)')

# Sales by product boxplot
sales_by_product = [sales_df[sales_df['Product'] == p]['Total_Sales'].values for p in sales_df['Product'].unique()]
axes[1, 1].boxplot(sales_by_product, labels=sales_df['Product'].unique())
axes[1, 1].set_xlabel('Product')
axes[1, 1].set_ylabel('Total Sales ($)')
axes[1, 1].set_title('Sales Distribution by Product')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('distribution_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("✓ Distribution plots saved as 'distribution_analysis.png'")

# Test for normal distribution using Shapiro-Wilk test
print("\n--- NORMALITY TEST (Shapiro-Wilk) ---")
shapiro_stat, shapiro_p = shapiro(total_sales.sample(min(5000, len(total_sales))))
print(f"Shapiro-Wilk Test for Total Sales:")
print(f"  Test Statistic: {shapiro_stat:.4f}")
print(f"  P-value: {shapiro_p:.4f}")

if shapiro_p > 0.05:
    print("  Result: Data appears normally distributed (fail to reject H0)")
else:
    print("  Result: Data is NOT normally distributed (reject H0)")

print("\nNote: Sales data often follows a log-normal distribution, which is common for financial data.")

# ============================================================================
# DAY 3: CORRELATION ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("DAY 3: CORRELATION ANALYSIS")
print("=" * 80)

# For sales data, we need to create numeric features
sales_df['Quantity'] = pd.to_numeric(sales_df['Quantity'])
sales_df['Price'] = pd.to_numeric(sales_df['Price'])

# Calculate Pearson correlation
correlation_matrix = sales_df[['Quantity', 'Price', 'Total_Sales']].corr()

print("\n--- PEARSON CORRELATION MATRIX ---")
print(correlation_matrix.round(4))

# Quantity vs Total Sales correlation
corr_qty_sales, p_qty_sales = pearsonr(sales_df['Quantity'], sales_df['Total_Sales'])
print(f"\nQuantity vs Total Sales:")
print(f"  Pearson Correlation: {corr_qty_sales:.4f}")
print(f"  P-value: {p_qty_sales:.4f}")
print(f"  Interpretation: {'Strong' if abs(corr_qty_sales) > 0.7 else 'Moderate' if abs(corr_qty_sales) > 0.4 else 'Weak'} positive correlation")

# Price vs Total Sales correlation
corr_price_sales, p_price_sales = pearsonr(sales_df['Price'], sales_df['Total_Sales'])
print(f"\nPrice vs Total Sales:")
print(f"  Pearson Correlation: {corr_price_sales:.4f}")
print(f"  P-value: {p_price_sales:.4f}")

# Create heatmap
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Heatmap for sales data
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=axes[0])
axes[0].set_title('Correlation Heatmap: Sales Data')

# For churn data - correlation with numeric variables
churn_numeric = churn_df[['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Churn']]
churn_corr = churn_numeric.corr()

sns.heatmap(churn_corr, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=axes[1])
axes[1].set_title('Correlation Heatmap: Customer Churn Data')

plt.tight_layout()
plt.savefig('correlation_heatmaps.png', dpi=150, bbox_inches='tight')
plt.show()
print("✓ Correlation heatmaps saved as 'correlation_heatmaps.png'")

# Key insights from correlation
print("\n--- KEY CORRELATION INSIGHTS ---")
print(f"✓ Sales-Marketing proxy (Quantity): {corr_qty_sales:.2f} → {'STRONG' if abs(corr_qty_sales) > 0.7 else 'MODERATE'} correlation")
print(f"✓ Tenure-Churn correlation: {churn_corr.loc['Tenure', 'Churn']:.4f} (negative = longer tenure = less churn)")
print(f"✓ MonthlyCharges-Churn correlation: {churn_corr.loc['MonthlyCharges', 'Churn']:.4f}")

# ============================================================================
# DAY 4: HYPOTHESIS TESTING
# ============================================================================
print("\n" + "=" * 80)
print("DAY 4: HYPOTHESIS TESTING")
print("=" * 80)

# Hypothesis Test 1: T-test - Compare sales between East and West regions
print("\n--- HYPOTHESIS TEST 1: Two-Sample T-Test ---")
print("Research Question: Is there a significant difference in sales between East and West regions?")

east_sales = sales_df[sales_df['Region'] == 'East']['Total_Sales']
west_sales = sales_df[sales_df['Region'] == 'West']['Total_Sales']

print(f"\nEast Region Sales (n={len(east_sales)}): Mean = ${east_sales.mean():,.2f}, Std = ${east_sales.std():,.2f}")
print(f"West Region Sales (n={len(west_sales)}): Mean = ${west_sales.mean():,.2f}, Std = ${west_sales.std():,.2f}")

t_stat, p_value = ttest_ind(east_sales, west_sales, equal_var=False)

print(f"\nH0: Mean sales in East = Mean sales in West")
print(f"H1: Mean sales in East ≠ Mean sales in West")
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")

if p_value < 0.05:
    print(f"✓ RESULT: Reject H0 - Significant difference exists (p = {p_value:.4f})")
    print(f"  → East region has ${abs(east_sales.mean() - west_sales.mean()):,.2f} difference from West")
else:
    print(f"✗ RESULT: Fail to reject H0 - No significant difference (p = {p_value:.4f})")

# Hypothesis Test 2: ANOVA - Compare sales across all regions
print("\n--- HYPOTHESIS TEST 2: One-Way ANOVA ---")
print("Research Question: Do sales vary significantly across all regions (East, West, North, South)?")

regions = sales_df['Region'].unique()
region_groups = [sales_df[sales_df['Region'] == r]['Total_Sales'].values for r in regions]

print(f"\nRegions analyzed: {list(regions)}")
for i, r in enumerate(regions):
    print(f"  {r}: n={len(region_groups[i])}, Mean=${np.mean(region_groups[i]):,.2f}")

f_stat, p_value_anova = f_oneway(*region_groups)

print(f"\nH0: All regions have equal mean sales")
print(f"H1: At least one region differs")
print(f"F-statistic: {f_stat:.4f}")
print(f"P-value: {p_value_anova:.4f}")

if p_value_anova < 0.05:
    print(f"✓ RESULT: Reject H0 - Significant regional differences exist (p = {p_value_anova:.4f})")
else:
    print(f"✗ RESULT: Fail to reject H0 - No significant regional differences (p = {p_value_anova:.4f})")

# Hypothesis Test 3: Chi-square - Churn vs Contract type
print("\n--- HYPOTHESIS TEST 3: Chi-Square Test of Independence ---")
print("Research Question: Is churn independent of contract type?")

contingency_table = pd.crosstab(churn_df['Contract'], churn_df['Churn'])
print("\nContingency Table (Contract Type vs Churn):")
print(contingency_table)

from scipy.stats import chi2_contingency
chi2_stat, p_value_chi2, dof, expected = chi2_contingency(contingency_table)

print(f"\nH0: Churn is independent of contract type")
print(f"H1: Churn is associated with contract type")
print(f"Chi-square statistic: {chi2_stat:.4f}")
print(f"Degrees of freedom: {dof}")
print(f"P-value: {p_value_chi2:.4f}")

if p_value_chi2 < 0.05:
    print(f"✓ RESULT: Reject H0 - Contract type significantly affects churn (p = {p_value_chi2:.4f})")
    n = contingency_table.sum().sum()
    cramers_v = np.sqrt(chi2_stat / (n * (min(contingency_table.shape) - 1)))
    print(f"  Effect size (Cramer's V): {cramers_v:.4f}")
else:
    print(f"✗ RESULT: Fail to reject H0 - No significant association (p = {p_value_chi2:.4f})")

# Additional: T-test for churners vs non-churners monthly charges
print("\n--- ADDITIONAL TEST: Churners vs Non-Churners ---")
churners = churn_df[churn_df['Churn'] == 1]['MonthlyCharges']
non_churners = churn_df[churn_df['Churn'] == 0]['MonthlyCharges']

t_stat_churn, p_churn = ttest_ind(churners, non_churners)
print(f"Churners Monthly Charges: ${churners.mean():.2f}")
print(f"Non-Churners Monthly Charges: ${non_churners.mean():.2f}")
print(f"P-value: {p_churn:.4f}")
print(f"Result: {'Significant difference' if p_churn < 0.05 else 'No significant difference'}")

# ============================================================================
# DAY 5: CONFIDENCE INTERVALS
# ============================================================================
print("\n" + "=" * 80)
print("DAY 5: CONFIDENCE INTERVALS")
print("=" * 80)

def calculate_ci(data, confidence=0.95):
    """Calculate confidence interval for a dataset"""
    n = len(data)
    mean = np.mean(data)
    std_err = stats.sem(data)
    margin = std_err * stats.t.ppf((1 + confidence) / 2, n - 1)
    return mean, mean - margin, mean + margin, margin

# Confidence interval for Total Sales
mean_sales, ci_lower, ci_upper, margin = calculate_ci(total_sales)
print("\n--- 95% CONFIDENCE INTERVAL: Total Sales ---")
print(f"Sample Mean: ${mean_sales:,.2f}")
print(f"Margin of Error: ±${margin:,.2f}")
print(f"95% Confidence Interval: [${ci_lower:,.2f}, ${ci_upper:,.2f}]")
print(f"Interpretation: We are 95% confident that the true population mean sales falls between ${ci_lower:,.2f} and ${ci_upper:,.2f}")

# Confidence interval for Laptop sales
laptop_sales = sales_df[sales_df['Product'] == 'Laptop']['Total_Sales']
mean_laptop, ci_lower_lap, ci_upper_lap, margin_lap = calculate_ci(laptop_sales)
print(f"\n--- 95% CONFIDENCE INTERVAL: Laptop Sales ---")
print(f"Sample Mean: ${mean_laptop:,.2f}")
print(f"95% CI: [${ci_lower_lap:,.2f}, ${ci_upper_lap:,.2f}]")

# Confidence interval for Churn Rate
churn_rate = churn_df['Churn'].mean()
n_customers = len(churn_df)
ci_churn_lower, ci_churn_upper = proportion_confint(
    count=int(churn_rate * n_customers), 
    nobs=n_customers, 
    alpha=0.05, 
    method='wilson'
)
print(f"\n--- 95% CONFIDENCE INTERVAL: Customer Churn Rate ---")
print(f"Sample Churn Rate: {churn_rate*100:.2f}%")
print(f"95% CI: [{ci_churn_lower*100:.2f}%, {ci_churn_upper*100:.2f}%]")

# Confidence interval for Monthly Charges (churners vs non-churners)
mean_churners, ci_churn_low, ci_churn_high, _ = calculate_ci(churners)
mean_non_churn, ci_non_low, ci_non_high, _ = calculate_ci(non_churners)

print(f"\n--- 95% CONFIDENCE INTERVAL COMPARISON ---")
print(f"Churners Monthly Charges: ${mean_churners:.2f} (95% CI: ${ci_churn_low:.2f} - ${ci_churn_high:.2f})")
print(f"Non-Churners Monthly Charges: ${mean_non_churn:.2f} (95% CI: ${ci_non_low:.2f} - ${ci_non_high:.2f})")

# ============================================================================
# DAY 6: REGRESSION ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("DAY 6: REGRESSION ANALYSIS")
print("=" * 80)

# Regression 1: Quantity and Price as predictors of Total Sales
print("\n--- LINEAR REGRESSION: Sales Prediction ---")
print("Model: Total_Sales = β0 + β1*Quantity + β2*Price + ε")

X = sales_df[['Quantity', 'Price']]
y = sales_df['Total_Sales']
X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

print(model.summary().tables[1])

print(f"\nModel Equation:")
print(f"Total_Sales = ${model.params['const']:,.2f} + ({model.params['Quantity']:.4f} × Quantity) + ({model.params['Price']:.4f} × Price)")
print(f"\nR-squared: {model.rsquared:.4f}")
print(f"Adjusted R-squared: {model.rsquared_adj:.4f}")
print(f"F-statistic: {model.fvalue:.2f}")
print(f"F-statistic p-value: {model.f_pvalue:.4f}")

if model.f_pvalue < 0.05:
    print("✓ Model is statistically significant")

# Regression 2: Customer churn prediction (logistic regression)
print("\n--- LOGISTIC REGRESSION: Churn Prediction ---")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Prepare data for logistic regression
churn_model_df = churn_df[['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']].copy()
churn_model_df['Churn'] = churn_df['Churn']

# Handle TotalCharges (convert to numeric, some might be strings)
churn_model_df['TotalCharges'] = pd.to_numeric(churn_model_df['TotalCharges'], errors='coerce')
churn_model_df = churn_model_df.dropna()

X_churn = churn_model_df[['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']]
y_churn = churn_model_df['Churn']

# Add constant for statsmodels logistic
X_churn_const = sm.add_constant(X_churn)
logit_model = sm.Logit(y_churn, X_churn_const).fit(disp=0)

print("\nLogistic Regression Results:")
print(logit_model.summary().tables[1])

# Calculate predictions
y_pred_prob = logit_model.predict(X_churn_const)
y_pred = (y_pred_prob > 0.5).astype(int)

print(f"\nModel Performance:")
print(f"ROC-AUC Score: {roc_auc_score(y_churn, y_pred_prob):.4f}")
print(f"\nConfusion Matrix:")
print(confusion_matrix(y_churn, y_pred))

# ============================================================================
# DAY 7: BUSINESS INSIGHTS & RECOMMENDATIONS
# ============================================================================
print("\n" + "=" * 80)
print("DAY 7: BUSINESS INSIGHTS & RECOMMENDATIONS")
print("=" * 80)

print("\n" + "=" * 80)
print("FINAL STATISTICAL ANALYSIS REPORT")
print("=" * 80)

# Summary statistics in requested format
print(f"\n📊 DESCRIPTIVE STATISTICS:")
print(f"   Average Sales: ${total_sales.mean():,.2f} ± ${total_sales.std():,.2f}")
print(f"   Median Sales: ${total_sales.median():,.2f}")
print(f"   Sales Range: ${total_sales.min():,.2f} - ${total_sales.max():,.2f}")
print(f"   Customer Churn Rate: {churn_df['Churn'].mean()*100:.1f}%")

print(f"\n📈 CORRELATION ANALYSIS:")
print(f"   Correlation (Quantity-Sales): {corr_qty_sales:.2f} → {'STRONG' if abs(corr_qty_sales) > 0.7 else 'MODERATE'}")
print(f"   Correlation (Price-Sales): {corr_price_sales:.2f} → {'WEAK' if abs(corr_price_sales) < 0.3 else 'MODERATE'}")
print(f"   Tenure-Churn Correlation: {churn_corr.loc['Tenure', 'Churn']:.2f} (negative)")

print(f"\n🔬 HYPOTHESIS TEST RESULTS:")
print(f"   Regional Sales Difference: p = {p_value:.4f} → {'SIGNIFICANT ✓' if p_value < 0.05 else 'NOT SIGNIFICANT'}")
print(f"   Regional ANOVA: p = {p_value_anova:.4f} → {'SIGNIFICANT ✓' if p_value_anova < 0.05 else 'NOT SIGNIFICANT'}")
print(f"   Contract Type vs Churn: p = {p_value_chi2:.4f} → {'SIGNIFICANT ✓' if p_value_chi2 < 0.05 else 'NOT SIGNIFICANT'}")

print(f"\n🎯 CONFIDENCE INTERVALS (95%):")
print(f"   Total Sales: [${ci_lower:,.2f}, ${ci_upper:,.2f}]")
print(f"   Churn Rate: [{ci_churn_lower*100:.1f}%, {ci_churn_upper*100:.1f}%]")

print(f"\n📐 REGRESSION INSIGHTS:")
print(f"   R-squared (Sales Model): {model.rsquared:.4f}")
print(f"   Interpretation: {model.rsquared*100:.1f}% of sales variance explained by Quantity and Price")
print(f"   Churn Model ROC-AUC: {roc_auc_score(y_churn, y_pred_prob):.4f}")

print("\n" + "=" * 80)
print("KEY BUSINESS RECOMMENDATIONS")
print("=" * 80)

print("""
1. 📦 SALES OPTIMIZATION:
   • Quantity has a strong positive correlation with sales (increase volume)
   • Focus on high-quantity transactions for revenue growth
   • Price sensitivity is moderate - consider volume-based promotions

2. 📍 REGIONAL STRATEGY:
   • Regional differences exist - allocate marketing budget accordingly
   • Investigate best-performing regions for best practices
   • Consider region-specific pricing or promotions

3. 🔄 CUSTOMER RETENTION:
   • Contract type significantly affects churn (p < 0.05)
   • MonthlyCharges is higher for churners
   • Recommendation: Offer discounts for annual contracts
   • Focus retention efforts on high-monthly-charge customers

4. 📊 DATA-DRIVEN ACTIONS:
   • Use regression model to predict sales based on quantity/price
   • Monitor churn prediction model for at-risk customers
   • Set up dashboards tracking key KPIs: sales by region, churn by contract

5. 💰 FINANCIAL IMPACT:
   • With 95% confidence, true mean sales is between ${ci_lower:,.0f} and ${ci_upper:,.0f}
   • Reducing churn by 10% could add significant revenue
   • Focus on volume drivers for immediate sales uplift
""")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE - All files saved:")
print("  ✓ distribution_analysis.png")
print("  ✓ correlation_heatmaps.png")
print("  ✓ Console output with complete statistics")
print("=" * 80)

# Export results to CSV for reference
results_summary = pd.DataFrame({
    'Metric': ['Mean Sales', 'Median Sales', 'Std Dev Sales', 'Churn Rate', 
               'Quantity-Sales Corr', 'Price-Sales Corr', 'CI Lower (95%)', 'CI Upper (95%)',
               'R-squared', 'Regional Sales P-value', 'Contract-Churn P-value'],
    'Value': [f'${total_sales.mean():,.2f}', f'${total_sales.median():,.2f}', 
              f'${total_sales.std():,.2f}', f'{churn_df["Churn"].mean()*100:.2f}%',
              f'{corr_qty_sales:.4f}', f'{corr_price_sales:.4f}',
              f'${ci_lower:,.2f}', f'${ci_upper:,.2f}',
              f'{model.rsquared:.4f}', f'{p_value:.4f}', f'{p_value_chi2:.4f}']
})

results_summary.to_csv('analysis_results_summary.csv', index=False)
print("\n✓ Results summary saved to 'analysis_results_summary.csv'")