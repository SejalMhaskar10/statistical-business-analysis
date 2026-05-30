"""
Interactive Visualization Dashboard - FIXED VERSION
Creates comprehensive visualizations for business insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class BusinessDashboard:
    def __init__(self, sales_df, churn_df):
        self.sales_df = sales_df
        self.churn_df = churn_df
        self.setup_style()
        
    def setup_style(self):
        """Setup professional visualization style"""
        plt.style.use('seaborn-v0_8-darkgrid')
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'success': '#18A558',
            'warning': '#F18F01',
            'danger': '#C73E1D',
            'info': '#6A4E9B'
        }
        sns.set_palette([self.colors['primary'], self.colors['secondary'], 
                         self.colors['info'], self.colors['warning']])
    
    def create_sales_dashboard(self):
        """Create comprehensive sales dashboard"""
        print("\n📊 Creating Sales Dashboard...")
        
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Sales by Product (Bar Chart)
        ax1 = plt.subplot(3, 3, 1)
        product_sales = self.sales_df.groupby('Product')['Total_Sales'].sum().sort_values(ascending=False)
        ax1.bar(product_sales.index, product_sales.values, color=self.colors['primary'])
        ax1.set_title('Total Sales by Product', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Product')
        ax1.set_ylabel('Total Sales ($)')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Sales by Region
        ax2 = plt.subplot(3, 3, 2)
        region_sales = self.sales_df.groupby('Region')['Total_Sales'].sum()
        wedges, texts, autotexts = ax2.pie(region_sales.values, labels=region_sales.index, 
                                            autopct='%1.1f%%', startangle=90)
        ax2.set_title('Sales Distribution by Region', fontsize=12, fontweight='bold')
        
        # 3. Top 10 Transactions
        ax3 = plt.subplot(3, 3, 3)
        top_transactions = self.sales_df.nlargest(10, 'Total_Sales')[['Product', 'Total_Sales', 'Region']]
        bars = ax3.barh(range(len(top_transactions)), top_transactions['Total_Sales'].values, 
                       color=self.colors['secondary'])
        ax3.set_yticks(range(len(top_transactions)))
        ax3.set_yticklabels([f"{p} ({r})" for p, r in zip(top_transactions['Product'], top_transactions['Region'])])
        ax3.set_xlabel('Total Sales ($)')
        ax3.set_title('Top 10 Transactions', fontsize=12, fontweight='bold')
        
        # 4. Sales Distribution Box Plot
        ax4 = plt.subplot(3, 3, 4)
        region_data = [self.sales_df[self.sales_df['Region'] == r]['Total_Sales'] for r in self.sales_df['Region'].unique()]
        bp = ax4.boxplot(region_data, labels=self.sales_df['Region'].unique(), patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor(self.colors['info'])
        ax4.set_ylabel('Total Sales ($)')
        ax4.set_title('Sales Distribution by Region', fontsize=12, fontweight='bold')
        
        # 5. Price vs Quantity Scatter
        ax5 = plt.subplot(3, 3, 5)
        scatter = ax5.scatter(self.sales_df['Quantity'], self.sales_df['Price'], 
                            c=self.sales_df['Total_Sales'], cmap='viridis', 
                            s=50, alpha=0.6)
        ax5.set_xlabel('Quantity')
        ax5.set_ylabel('Price ($)')
        ax5.set_title('Price vs Quantity (Color = Total Sales)', fontsize=12, fontweight='bold')
        plt.colorbar(scatter, ax=ax5, label='Total Sales ($)')
        
        # 6. Product Performance
        ax6 = plt.subplot(3, 3, 6)
        product_stats = self.sales_df.groupby('Product').agg({
            'Quantity': 'sum',
            'Total_Sales': 'sum',
            'Price': 'mean'
        }).round(2)
        
        sizes = product_stats['Total_Sales'] / product_stats['Total_Sales'].max() * 1000
        ax6.scatter(product_stats['Quantity'], product_stats['Price'], 
                   s=sizes, alpha=0.6, c=range(len(product_stats)), cmap='plasma')
        
        for idx, product in enumerate(product_stats.index):
            ax6.annotate(product, (product_stats['Quantity'].iloc[idx], 
                                  product_stats['Price'].iloc[idx]))
        ax6.set_xlabel('Total Quantity Sold')
        ax6.set_ylabel('Average Price ($)')
        ax6.set_title('Product Performance Matrix\n(Bubble size = Total Sales)', fontsize=12, fontweight='bold')
        
        # 7. Sales Trend Over Time
        ax7 = plt.subplot(3, 3, 7)
        sales_df_copy = self.sales_df.copy()
        sales_df_copy['Date'] = pd.to_datetime(sales_df_copy['Date'])
        daily_sales = sales_df_copy.groupby('Date')['Total_Sales'].sum()
        ax7.plot(daily_sales.index, daily_sales.values, marker='o', linewidth=2, 
                color=self.colors['primary'], markersize=4)
        ax7.set_title('Daily Sales Trend', fontsize=12, fontweight='bold')
        ax7.set_xlabel('Date')
        ax7.set_ylabel('Total Sales ($)')
        ax7.tick_params(axis='x', rotation=45)
        
        # 8. Average Sales by Product
        ax8 = plt.subplot(3, 3, 8)
        avg_product_sales = self.sales_df.groupby('Product')['Total_Sales'].mean().sort_values()
        ax8.barh(avg_product_sales.index, avg_product_sales.values, color=self.colors['warning'])
        ax8.set_xlabel('Average Sales ($)')
        ax8.set_title('Average Sales by Product', fontsize=12, fontweight='bold')
        
        # 9. Summary Stats
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')
        stats_text = f"""
        SALES SUMMARY STATISTICS
        
        • Total Transactions: {len(self.sales_df):,}
        • Total Revenue: ${self.sales_df['Total_Sales'].sum():,.2f}
        • Average Sale: ${self.sales_df['Total_Sales'].mean():,.2f}
        • Median Sale: ${self.sales_df['Total_Sales'].median():,.2f}
        • Best Product: {product_sales.index[0]}
        • Best Region: {region_sales.idxmax()}
        """
        ax9.text(0.1, 0.5, stats_text, transform=ax9.transAxes, fontsize=10,
                verticalalignment='center', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax9.set_title('Key Metrics Summary', fontsize=12, fontweight='bold')
        
        plt.suptitle('SALES DASHBOARD', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('output/sales_dashboard.png', dpi=200, bbox_inches='tight')
        plt.show()
        print("✓ Sales dashboard saved to 'output/sales_dashboard.png'")
        
    def create_churn_dashboard(self):
        """Create customer churn analysis dashboard - FIXED VERSION"""
        print("\n📊 Creating Churn Dashboard...")
        
        fig = plt.figure(figsize=(16, 12))
        
        # Check churn column name (might be 'Churn' or 'churn')
        churn_col = 'Churn' if 'Churn' in self.churn_df.columns else 'churn' if 'churn' in self.churn_df.columns else None
        
        if churn_col is None:
            print("⚠ Warning: 'Churn' column not found. Creating limited dashboard.")
            # Create a simple dashboard without churn data
            ax1 = plt.subplot(1, 1, 1)
            ax1.text(0.5, 0.5, "Churn column not found in data\nPlease check column names", 
                    ha='center', va='center', fontsize=14)
            ax1.set_title("Churn Data Unavailable", fontsize=14)
            plt.savefig('output/churn_dashboard.png', dpi=200, bbox_inches='tight')
            plt.show()
            return
        
        # Ensure churn is numeric
        self.churn_df[churn_col] = pd.to_numeric(self.churn_df[churn_col], errors='coerce')
        
        # 1. Churn Rate Overview
        ax1 = plt.subplot(3, 3, 1)
        churn_counts = self.churn_df[churn_col].value_counts()
        colors_churn = [self.colors['success'], self.colors['danger']]
        labels = ['Retained', 'Churned']
        wedges, texts, autotexts = ax1.pie(churn_counts.values, labels=labels[:len(churn_counts)],
                                           autopct='%1.1f%%', colors=colors_churn[:len(churn_counts)], startangle=90)
        ax1.set_title('Overall Churn Rate', fontsize=12, fontweight='bold')
        
        # 2. Tenure Distribution by Churn Status
        ax2 = plt.subplot(3, 3, 2)
        churned_tenure = self.churn_df[self.churn_df[churn_col] == 1]['Tenure']
        retained_tenure = self.churn_df[self.churn_df[churn_col] == 0]['Tenure']
        
        if len(churned_tenure) > 0 and len(retained_tenure) > 0:
            ax2.hist([retained_tenure, churned_tenure], bins=20, label=['Retained', 'Churned'],
                    alpha=0.7, color=[self.colors['success'], self.colors['danger']])
            ax2.set_xlabel('Tenure (months)')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Tenure Distribution by Churn Status', fontsize=12, fontweight='bold')
            ax2.legend()
        
        # 3. Monthly Charges Comparison
        ax3 = plt.subplot(3, 3, 3)
        churn_charges = [self.churn_df[self.churn_df[churn_col] == 0]['MonthlyCharges'],
                        self.churn_df[self.churn_df[churn_col] == 1]['MonthlyCharges']]
        bp = ax3.boxplot(churn_charges, labels=['Retained', 'Churned'], patch_artist=True)
        for patch, color in zip(bp['boxes'], [self.colors['success'], self.colors['danger']]):
            patch.set_facecolor(color)
        ax3.set_ylabel('Monthly Charges ($)')
        ax3.set_title('Monthly Charges: Retained vs Churned', fontsize=12, fontweight='bold')
        
        # 4. Contract Type Analysis
        ax4 = plt.subplot(3, 3, 4)
        if 'Contract' in self.churn_df.columns:
            contract_churn = pd.crosstab(self.churn_df['Contract'], self.churn_df[churn_col], normalize='index')
            contract_churn.plot(kind='bar', ax=ax4, color=[self.colors['success'], self.colors['danger']])
            ax4.set_xlabel('Contract Type')
            ax4.set_ylabel('Proportion')
            ax4.set_title('Churn Rate by Contract Type', fontsize=12, fontweight='bold')
            ax4.legend(['Retained', 'Churned'])
            ax4.tick_params(axis='x', rotation=45)
        
        # 5. Payment Method Analysis
        ax5 = plt.subplot(3, 3, 5)
        if 'PaymentMethod' in self.churn_df.columns:
            payment_churn = pd.crosstab(self.churn_df['PaymentMethod'], self.churn_df[churn_col], normalize='index')
            payment_churn.plot(kind='bar', ax=ax5, color=[self.colors['success'], self.colors['danger']])
            ax5.set_xlabel('Payment Method')
            ax5.set_ylabel('Proportion')
            ax5.set_title('Churn Rate by Payment Method', fontsize=12, fontweight='bold')
            ax5.legend(['Retained', 'Churned'])
            ax5.tick_params(axis='x', rotation=45)
        
        # 6. Senior Citizen Analysis
        ax6 = plt.subplot(3, 3, 6)
        if 'SeniorCitizen' in self.churn_df.columns:
            senior_churn = pd.crosstab(self.churn_df['SeniorCitizen'], self.churn_df[churn_col], normalize='index')
            senior_churn.plot(kind='bar', ax=ax6, color=[self.colors['success'], self.colors['danger']])
            ax6.set_xlabel('Senior Citizen')
            ax6.set_ylabel('Proportion')
            ax6.set_title('Churn Rate: Senior Citizens', fontsize=12, fontweight='bold')
            ax6.set_xticklabels(['No', 'Yes'])
            ax6.legend(['Retained', 'Churned'])
        
        # 7. Paperless Billing Impact
        ax7 = plt.subplot(3, 3, 7)
        if 'PaperlessBilling' in self.churn_df.columns:
            paperless_churn = pd.crosstab(self.churn_df['PaperlessBilling'], self.churn_df[churn_col], normalize='index')
            paperless_churn.plot(kind='bar', ax=ax7, color=[self.colors['success'], self.colors['danger']])
            ax7.set_xlabel('Paperless Billing')
            ax7.set_ylabel('Proportion')
            ax7.set_title('Impact of Paperless Billing', fontsize=12, fontweight='bold')
            ax7.set_xticklabels(['No', 'Yes'])
            ax7.legend(['Retained', 'Churned'])
        
        # 8. Risk Score Distribution
        ax8 = plt.subplot(3, 3, 8)
        # Create a simple risk score
        self.churn_df['Risk_Score'] = (
            self.churn_df['MonthlyCharges'].rank(pct=True) * 0.4 +
            (1 - self.churn_df['Tenure'].rank(pct=True)) * 0.4
        )
        if 'SeniorCitizen' in self.churn_df.columns:
            self.churn_df['Risk_Score'] += self.churn_df['SeniorCitizen'] * 0.2
        
        risk_by_churn = [self.churn_df[self.churn_df[churn_col] == 0]['Risk_Score'],
                        self.churn_df[self.churn_df[churn_col] == 1]['Risk_Score']]
        ax8.hist(risk_by_churn, bins=20, label=['Retained', 'Churned'], alpha=0.7,
                color=[self.colors['success'], self.colors['danger']])
        ax8.set_xlabel('Risk Score (0-1)')
        ax8.set_ylabel('Frequency')
        ax8.set_title('Risk Score Distribution', fontsize=12, fontweight='bold')
        ax8.legend()
        
        # 9. Summary Metrics
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')
        
        churn_rate = self.churn_df[churn_col].mean()
        
        metrics_text = f"""
        CHURN SUMMARY STATISTICS
        
        • Total Customers: {len(self.churn_df):,}
        • Churned Customers: {int(self.churn_df[churn_col].sum()):,}
        • Churn Rate: {churn_rate*100:.1f}%
        
        • Avg Tenure (Retained): {retained_tenure.mean():.1f} months
        • Avg Tenure (Churned): {churned_tenure.mean():.1f} months
        
        • Avg Monthly Charges (Retained): ${retained_tenure.mean():.1f}
        • Avg Monthly Charges (Churned): ${churned_tenure.mean():.1f}
        """
        
        if 'Contract' in self.churn_df.columns and churn_col in self.churn_df.columns:
            contract_churn = pd.crosstab(self.churn_df['Contract'], self.churn_df[churn_col], normalize='index')
            if 1 in contract_churn.columns:
                metrics_text += f"\n• Highest Churn Contract: {contract_churn[1].idxmax()}"
                metrics_text += f"\n• Lowest Churn Contract: {contract_churn[1].idxmin()}"
        
        ax9.text(0.1, 0.5, metrics_text, transform=ax9.transAxes, fontsize=10,
                verticalalignment='center', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax9.set_title('Key Metrics Summary', fontsize=12, fontweight='bold')
        
        plt.suptitle('CUSTOMER CHURN ANALYSIS DASHBOARD', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('output/churn_dashboard.png', dpi=200, bbox_inches='tight')
        plt.show()
        print("✓ Churn dashboard saved to 'output/churn_dashboard.png'")
    
    def run_all_dashboards(self):
        """Generate all dashboards"""
        print("\n" + "="*80)
        print("GENERATING BUSINESS DASHBOARDS")
        print("="*80)
        
        # Create output directory if it doesn't exist
        import os
        os.makedirs('output', exist_ok=True)
        
        self.create_sales_dashboard()
        self.create_churn_dashboard()
        
        print("\n✓ All dashboards saved to 'output/' directory:")

# Run if executed directly
if __name__ == "__main__":
    print("\n" + "="*80)
    print("BUSINESS DASHBOARD GENERATOR")
    print("="*80)
    
    # Load data
    sales_df = pd.read_csv('sales_data.csv')
    churn_df = pd.read_csv('customer_churn.csv')
    
    # Convert to numeric
    sales_df['Quantity'] = pd.to_numeric(sales_df['Quantity'])
    sales_df['Price'] = pd.to_numeric(sales_df['Price'])
    sales_df['Total_Sales'] = pd.to_numeric(sales_df['Total_Sales'])
    
    # Check churn column name
    print(f"\nChurn data columns: {churn_df.columns.tolist()}")
    
    dashboard = BusinessDashboard(sales_df, churn_df)
    dashboard.run_all_dashboards()
    
    print("\n" + "="*80)
    print("DASHBOARD GENERATION COMPLETE!")
    print("="*80)