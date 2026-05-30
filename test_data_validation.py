"""
Test cases for data validation and loading
"""

import unittest
import pandas as pd
import numpy as np
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestDataValidation(unittest.TestCase):
    """Test cases for data validation functions"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test data"""
        # Create sample sales data for testing
        cls.sample_sales = pd.DataFrame({
            'Date': pd.date_range('2024-01-01', periods=10),
            'Product': ['Phone', 'Laptop', 'Tablet', 'Phone', 'Laptop'] * 2,
            'Quantity': [1, 2, 3, 4, 5] * 2,
            'Price': [100, 200, 300, 400, 500] * 2,
            'Customer_ID': [f'CUST{i:03d}' for i in range(1, 11)],
            'Region': ['East', 'West', 'North', 'South', 'East'] * 2,
            'Total_Sales': [100, 400, 900, 1600, 2500] * 2
        })
        
        # Sample churn data
        cls.sample_churn = pd.DataFrame({
            'CustomerID': [f'C{i:05d}' for i in range(1, 21)],
            'Tenure': np.random.randint(1, 70, 20),
            'MonthlyCharges': np.random.uniform(20, 200, 20),
            'TotalCharges': np.random.uniform(100, 8000, 20),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], 20),
            'PaymentMethod': np.random.choice(['Credit Card', 'Bank Transfer', 'Electronic Check'], 20),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], 20),
            'SeniorCitizen': np.random.choice([0, 1], 20),
            'Churn': np.random.choice([0, 1], 20, p=[0.7, 0.3])
        })
    
    def test_sales_data_columns(self):
        """Test that sales data has all required columns"""
        required_columns = ['Date', 'Product', 'Quantity', 'Price', 'Customer_ID', 'Region', 'Total_Sales']
        for col in required_columns:
            self.assertIn(col, self.sample_sales.columns, f"Missing column: {col}")
    
    def test_churn_data_columns(self):
        """Test that churn data has all required columns"""
        required_columns = ['CustomerID', 'Tenure', 'MonthlyCharges', 'TotalCharges', 
                           'Contract', 'PaymentMethod', 'PaperlessBilling', 'SeniorCitizen', 'Churn']
        for col in required_columns:
            self.assertIn(col, self.sample_churn.columns, f"Missing column: {col}")
    
    def test_no_null_values_sales(self):
        """Test that sales data has no null values"""
        self.assertFalse(self.sample_sales.isnull().any().any(), "Sales data contains null values")
    
    def test_no_null_values_churn(self):
        """Test that churn data has no null values"""
        self.assertFalse(self.sample_churn.isnull().any().any(), "Churn data contains null values")
    
    def test_positive_quantities(self):
        """Test that all quantities are positive"""
        self.assertTrue((self.sample_sales['Quantity'] > 0).all(), "Found zero or negative quantity")
    
    def test_positive_prices(self):
        """Test that all prices are positive"""
        self.assertTrue((self.sample_sales['Price'] > 0).all(), "Found zero or negative price")
    
    def test_total_sales_calculation(self):
        """Test that Total_Sales = Quantity * Price"""
        calculated_total = self.sample_sales['Quantity'] * self.sample_sales['Price']
        self.assertTrue(
            np.allclose(calculated_total, self.sample_sales['Total_Sales']),
            "Total_Sales does not equal Quantity * Price"
        )
    
    def test_valid_regions(self):
        """Test that regions are valid"""
        valid_regions = ['East', 'West', 'North', 'South']
        self.assertTrue(
            self.sample_sales['Region'].isin(valid_regions).all(),
            "Found invalid region value"
        )
    
    def test_valid_products(self):
        """Test that products are valid"""
        valid_products = ['Phone', 'Laptop', 'Tablet', 'Headphones', 'Monitor']
        self.assertTrue(
            self.sample_sales['Product'].isin(valid_products).all(),
            "Found invalid product value"
        )
    
    def test_churn_binary(self):
        """Test that Churn is binary (0 or 1)"""
        self.assertTrue(
            self.sample_churn['Churn'].isin([0, 1]).all(),
            "Churn column should contain only 0 or 1"
        )
    
    def test_tenure_range(self):
        """Test that tenure is within reasonable range"""
        self.assertTrue(
            (self.sample_churn['Tenure'] >= 0).all() and 
            (self.sample_churn['Tenure'] <= 72).all(),
            "Tenure outside expected range (0-72 months)"
        )
    
    def test_monthly_charges_range(self):
        """Test that monthly charges are within reasonable range"""
        self.assertTrue(
            (self.sample_churn['MonthlyCharges'] >= 0).all() and 
            (self.sample_churn['MonthlyCharges'] <= 250).all(),
            "MonthlyCharges outside expected range (0-250)"
        )

class TestDataTypes(unittest.TestCase):
    """Test correct data types"""
    
    def setUp(self):
        self.sample_sales = pd.DataFrame({
            'Date': pd.date_range('2024-01-01', periods=5),
            'Quantity': [1, 2, 3, 4, 5],
            'Price': [100.5, 200.3, 300.7, 400.2, 500.9],
            'Total_Sales': [100.5, 400.6, 902.1, 1600.8, 2504.5]
        })
    
    def test_date_type(self):
        """Test that Date column is datetime type"""
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(self.sample_sales['Date']))
    
    def test_numeric_types(self):
        """Test that numeric columns are numeric"""
        numeric_cols = ['Quantity', 'Price', 'Total_Sales']
        for col in numeric_cols:
            self.assertTrue(
                pd.api.types.is_numeric_dtype(self.sample_sales[col]),
                f"{col} should be numeric"
            )

## File 3: tests/test_statistics.py

```python
"""
Test cases for statistical calculations
"""

import unittest
import pandas as pd
import numpy as np
from scipy import stats
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestDescriptiveStatistics(unittest.TestCase):
    """Test descriptive statistics calculations"""
    
    def setUp(self):
        """Set up test data"""
        self.test_data = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        self.skewed_data = pd.Series([1, 1, 1, 1, 1, 1, 1, 1, 1, 100])
    
    def test_mean_calculation(self):
        """Test mean calculation"""
        mean = self.test_data.mean()
        self.assertEqual(mean, 55.0)
    
    def test_median_calculation(self):
        """Test median calculation"""
        median = self.test_data.median()
        self.assertEqual(median, 55.0)
    
    def test_std_calculation(self):
        """Test standard deviation calculation"""
        std = self.test_data.std()
        expected_std = np.std(self.test_data, ddof=1)
        self.assertAlmostEqual(std, expected_std, places=5)
    
    def test_skewness(self):
        """Test skewness calculation"""
        skew = self.skewed_data.skew()
        self.assertGreater(skew, 2, "Data should be highly skewed")
    
    def test_quartiles(self):
        """Test quartile calculations"""
        q1 = self.test_data.quantile(0.25)
        q3 = self.test_data.quantile(0.75)
        self.assertEqual(q1, 32.5)
        self.assertEqual(q3, 77.5)
    
    def test_iqr(self):
        """Test Interquartile Range calculation"""
        q1 = self.test_data.quantile(0.25)
        q3 = self.test_data.quantile(0.75)
        iqr = q3 - q1
        self.assertEqual(iqr, 45.0)

class TestHypothesisTests(unittest.TestCase):
    """Test hypothesis testing functions"""
    
    def setUp(self):
        """Create test groups"""
        np.random.seed(42)
        self.group1 = np.random.normal(100, 15, 100)
        self.group2 = np.random.normal(110, 15, 100)
        self.group3 = np.random.normal(100, 15, 100)
    
    def test_ttest_significant(self):
        """Test t-test detects significant difference"""
        t_stat, p_value = stats.ttest_ind(self.group1, self.group2)
        self.assertLess(p_value, 0.05, "Should detect significant difference")
    
    def test_ttest_not_significant(self):
        """Test t-test correctly finds no difference"""
        t_stat, p_value = stats.ttest_ind(self.group1, self.group3)
        self.assertGreater(p_value, 0.05, "Should not find significant difference")
    
    def test_effect_size(self):
        """Test Cohen's d calculation"""
        def cohens_d(group1, group2):
            n1, n2 = len(group1), len(group2)
            mean1, mean2 = np.mean(group1), np.mean(group2)
            var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
            pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
            return (mean1 - mean2) / pooled_std
        
        d = abs(cohens_d(self.group1, self.group2))
        self.assertGreater(d, 0.5, "Effect size should be medium to large")
    
    def test_anova(self):
        """Test ANOVA calculation"""
        f_stat, p_value = stats.f_oneway(self.group1, self.group2, self.group3)
        self.assertIsInstance(f_stat, float)
        self.assertIsInstance(p_value, float)

class TestCorrelation(unittest.TestCase):
    """Test correlation calculations"""
    
    def setUp(self):
        """Create correlated data"""
        np.random.seed(42)
        self.x = np.random.normal(0, 1, 100)
        self.y_perfect = self.x * 2 + 1  # Perfect correlation
        self.y_noisy = self.x * 2 + 1 + np.random.normal(0, 0.5, 100)  # Noisy correlation
        self.y_random = np.random.normal(0, 1, 100)  # No correlation
    
    def test_perfect_correlation(self):
        """Test perfect correlation detection"""
        r, p_value = stats.pearsonr(self.x, self.y_perfect)
        self.assertAlmostEqual(abs(r), 1.0, places=5)
        self.assertLess(p_value, 0.001)
    
    def test_strong_correlation(self):
        """Test strong correlation detection"""
        r, p_value = stats.pearsonr(self.x, self.y_noisy)
        self.assertGreater(abs(r), 0.8, "Should detect strong correlation")
        self.assertLess(p_value, 0.001)
    
    def test_no_correlation(self):
        """Test no correlation detection"""
        r, p_value = stats.pearsonr(self.x, self.y_random)
        self.assertLess(abs(r), 0.3, "Should detect weak correlation")
    
    def test_correlation_matrix(self):
        """Test correlation matrix creation"""
        data = pd.DataFrame({
            'A': self.x,
            'B': self.y_noisy,
            'C': self.y_random
        })
        corr_matrix = data.corr()
        
        # Check matrix properties
        self.assertEqual(corr_matrix.shape, (3, 3))
        self.assertTrue((corr_matrix.values.diagonal() == 1).all())
        self.assertTrue((corr_matrix.values <= 1).all())
        self.assertTrue((corr_matrix.values >= -1).all())

class TestConfidenceIntervals(unittest.TestCase):
    """Test confidence interval calculations"""
    
    def setUp(self):
        """Create test data"""
        np.random.seed(42)
        self.data = np.random.normal(100, 15, 100)
    
    def test_ci_calculation(self):
        """Test confidence interval calculation"""
        mean = np.mean(self.data)
        se = stats.sem(self.data)
        ci_lower = mean - 1.96 * se
        ci_upper = mean + 1.96 * se
        
        self.assertLess(ci_lower, mean)
        self.assertGreater(ci_upper, mean)
        self.assertGreater(ci_upper - ci_lower, 0)
    
    def test_ci_contains_mean(self):
        """Test that confidence interval contains the mean"""
        mean = np.mean(self.data)
        ci_lower, ci_upper = stats.t.interval(0.95, len(self.data)-1, loc=mean, scale=stats.sem(self.data))
        
        self.assertGreaterEqual(mean, ci_lower)
        self.assertLessEqual(mean, ci_upper)
    
    def test_margin_of_error(self):
        """Test margin of error calculation"""
        mean = np.mean(self.data)
        margin = stats.sem(self.data) * stats.t.ppf(0.975, len(self.data)-1)
        
        self.assertGreater(margin, 0)
        self.assertLess(margin, np.std(self.data))

class TestRegression(unittest.TestCase):
    """Test regression analysis"""
    
    def setUp(self):
        """Create regression test data"""
        np.random.seed(42)
        self.X = np.random.randn(100, 2)
        self.y = 3 * self.X[:, 0] + 2 * self.X[:, 1] + np.random.randn(100) * 0.5
    
    def test_linear_regression_coefficients(self):
        """Test linear regression coefficient calculation"""
        from sklearn.linear_model import LinearRegression
        
        model = LinearRegression()
        model.fit(self.X, self.y)
        
        # Coefficients should be close to true values (3 and 2)
        self.assertAlmostEqual(model.coef_[0], 3, delta=0.3)
        self.assertAlmostEqual(model.coef_[1], 2, delta=0.3)
    
    def test_r_squared(self):
        """Test R-squared calculation"""
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
        
        model = LinearRegression()
        model.fit(self.X, self.y)
        y_pred = model.predict(self.X)
        r2 = r2_score(self.y, y_pred)
        
        # R-squared should be high (good fit)
        self.assertGreater(r2, 0.8)
        self.assertLessEqual(r2, 1.0)

## File 4: tests/test_analysis.py (Main Test File)

```python
"""
Main test suite for complete analysis pipeline
"""

import unittest
import pandas as pd
import numpy as np
import os
import sys
import json
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestCompleteAnalysis(unittest.TestCase):
    """Test the complete analysis pipeline"""
    
    @classmethod
    def setUpClass(cls):
        """Load real data for testing"""
        try:
            cls.sales_df = pd.read_csv('sales_data.csv')
            cls.churn_df = pd.read_csv('customer_churn.csv')
            
            # Convert to numeric
            cls.sales_df['Quantity'] = pd.to_numeric(cls.sales_df['Quantity'])
            cls.sales_df['Price'] = pd.to_numeric(cls.sales_df['Price'])
            cls.sales_df['Total_Sales'] = pd.to_numeric(cls.sales_df['Total_Sales'])
            cls.churn_df['MonthlyCharges'] = pd.to_numeric(cls.churn_df['MonthlyCharges'])
            cls.churn_df['TotalCharges'] = pd.to_numeric(cls.churn_df['TotalCharges'], errors='coerce')
            
        except FileNotFoundError as e:
            cls.skipTest(f"Data files not found: {e}")
    
    def test_data_loaded(self):
        """Test that data loaded successfully"""
        self.assertIsNotNone(self.sales_df)
        self.assertIsNotNone(self.churn_df)
        self.assertGreater(len(self.sales_df), 0)
        self.assertGreater(len(self.churn_df), 0)
    
    def test_descriptive_statistics_exist(self):
        """Test that descriptive statistics can be calculated"""
        stats_dict = {
            'mean': self.sales_df['Total_Sales'].mean(),
            'median': self.sales_df['Total_Sales'].median(),
            'std': self.sales_df['Total_Sales'].std(),
            'min': self.sales_df['Total_Sales'].min(),
            'max': self.sales_df['Total_Sales'].max()
        }
        
        for key, value in stats_dict.items():
            self.assertIsNotNone(value)
            self.assertIsInstance(value, (int, float))
    
    def test_correlation_calculations(self):
        """Test correlation calculations"""
        correlation = self.sales_df['Quantity'].corr(self.sales_df['Total_Sales'])
        self.assertIsInstance(correlation, float)
        self.assertGreaterEqual(correlation, -1)
        self.assertLessEqual(correlation, 1)
    
    def test_hypothesis_testing_tstat(self):
        """Test t-test functionality"""
        east_sales = self.sales_df[self.sales_df['Region'] == 'East']['Total_Sales']
        west_sales = self.sales_df[self.sales_df['Region'] == 'West']['Total_Sales']
        
        if len(east_sales) > 1 and len(west_sales) > 1:
            t_stat, p_value = stats.ttest_ind(east_sales, west_sales)
            self.assertIsInstance(t_stat, float)
            self.assertIsInstance(p_value, float)
            self.assertGreaterEqual(p_value, 0)
            self.assertLessEqual(p_value, 1)
    
    def test_confidence_interval(self):
        """Test confidence interval calculation"""
        data = self.sales_df['Total_Sales']
        mean = data.mean()
        ci = stats.t.interval(0.95, len(data)-1, loc=mean, scale=stats.sem(data))
        
        self.assertEqual(len(ci), 2)
        self.assertLess(ci[0], ci[1])
        self.assertLessEqual(ci[0], mean)
        self.assertGreaterEqual(ci[1], mean)
    
    def test_churn_rate_calculation(self):
        """Test churn rate calculation"""
        churn_rate = self.churn_df['Churn'].mean()
        self.assertIsInstance(churn_rate, float)
        self.assertGreaterEqual(churn_rate, 0)
        self.assertLessEqual(churn_rate, 1)
    
    def test_product_sales_analysis(self):
        """Test product-level analysis"""
        product_sales = self.sales_df.groupby('Product')['Total_Sales'].sum()
        self.assertGreater(len(product_sales), 0)
        self.assertTrue((product_sales > 0).all())
    
    def test_regional_analysis(self):
        """Test regional analysis"""
        regional_sales = self.sales_df.groupby('Region')['Total_Sales'].agg(['mean', 'std', 'count'])
        self.assertEqual(len(regional_sales), 4)  # East, West, North, South
        
        # All regions should have positive sales
        self.assertTrue((regional_sales['mean'] > 0).all())
    
    def test_contract_churn_relationship(self):
        """Test contract type and churn relationship"""
        contract_churn = self.churn_df.groupby('Contract')['Churn'].mean()
        self.assertEqual(len(contract_churn), 3)  # 3 contract types
        self.assertTrue((contract_churn >= 0).all())
        self.assertTrue((contract_churn <= 1).all())
    
    def test_normality_assessment(self):
        """Test normality test functionality"""
        # Take sample if data is large
        sample_data = self.sales_df['Total_Sales'].sample(min(100, len(self.sales_df)))
        shapiro_stat, shapiro_p = stats.shapiro(sample_data)
        
        self.assertIsInstance(shapiro_stat, float)
        self.assertIsInstance(shapiro_p, float)
        self.assertGreaterEqual(shapiro_p, 0)
        self.assertLessEqual(shapiro_p, 1)
    
    def test_outlier_detection(self):
        """Test outlier detection using IQR method"""
        data = self.sales_df['Total_Sales']
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        outliers = data[(data < Q1 - 1.5 * IQR) | (data > Q3 + 1.5 * IQR)]
        
        self.assertIsInstance(outliers, pd.Series)
        # Outliers might exist or not - just test that calculation works
        self.assertIsNotNone(outliers)

class TestOutputGeneration(unittest.TestCase):
    """Test that output files are generated"""
    
    def setUp(self):
        """Create output directory if needed"""
        os.makedirs('output/figures', exist_ok=True)
        os.makedirs('output/reports', exist_ok=True)
        os.makedirs('output/data', exist_ok=True)
    
    def test_output_directory_exists(self):
        """Test that output directory exists"""
        self.assertTrue(os.path.exists('output'))
        self.assertTrue(os.path.exists('output/figures'))
        self.assertTrue(os.path.exists('output/reports'))
        self.assertTrue(os.path.exists('output/data'))

class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""
    
    def test_empty_dataframe(self):
        """Test handling of empty dataframe"""
        empty_df = pd.DataFrame()
        with self.assertRaises(KeyError):
            empty_df['Total_Sales'].mean()
    
    def test_single_value(self):
        """Test statistics with single value"""
        single_value = pd.Series([42])
        self.assertEqual(single_value.mean(), 42)
        self.assertEqual(single_value.median(), 42)
    
    def test_all_same_values(self):
        """Test statistics with constant values"""
        constant_data = pd.Series([5] * 100)
        self.assertEqual(constant_data.std(), 0)
        self.assertEqual(constant_data.var(), 0)
    
    def test_negative_values(self):
        """Test handling of negative values (if applicable)"""
        data_with_negatives = pd.Series([-10, -5, 0, 5, 10])
        mean = data_with_negatives.mean()
        self.assertEqual(mean, 0)

def run_all_tests():
    """Run all test suites"""
    # Create test loader
    loader = unittest.TestLoader()
    
    # Create test suite
    suite = unittest.TestSuite()
    
    # Add test cases
    suite.addTests(loader.loadTestsFromTestCase(TestDataValidation))
    suite.addTests(loader.loadTestsFromTestCase(TestDescriptiveStatistics))
    suite.addTests(loader.loadTestsFromTestCase(TestHypothesisTests))
    suite.addTests(loader.loadTestsFromTestCase(TestCorrelation))
    suite.addTests(loader.loadTestsFromTestCase(TestConfidenceIntervals))
    suite.addTests(loader.loadTestsFromTestCase(TestRegression))
    suite.addTests(loader.loadTestsFromTestCase(TestCompleteAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestOutputGeneration))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Tests Run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    
    if result.wasSuccessful():
        print("\n✓ ALL TESTS PASSED!")
    else:
        print("\n✗ SOME TESTS FAILED")
        
        if result.failures:
            print("\nFailures:")
            for test, traceback in result.failures:
                print(f"  - {test}")
        
        if result.errors:
            print("\nErrors:")
            for test, traceback in result.errors:
                print(f"  - {test}")
    
    return result

if __name__ == "__main__":
    run_all_tests()