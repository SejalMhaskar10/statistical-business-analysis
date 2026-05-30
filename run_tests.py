#!/usr/bin/env python
"""
Simple test runner for the Statistical Business Analysis project
Run this file to execute all tests
"""

import unittest
import sys
import os

def main():
    """Run all tests"""
    print("\n" + "="*70)
    print(" STATISTICAL BUSINESS ANALYSIS - TEST SUITE")
    print("="*70)
    
    # Discover and run tests
    test_loader = unittest.TestLoader()
    test_suite = test_loader.discover('tests', pattern='test_*.py')
    
    test_runner = unittest.TextTestRunner(verbosity=2)
    result = test_runner.run(test_suite)
    
    # Return exit code
    sys.exit(0 if result.wasSuccessful() else 1)

if __name__ == "__main__":
    main()