#!/usr/bin/env python3
"""
Setup script for migrating StockPredictor to GitHub repository.
"""

import os
import subprocess
import sys
from pathlib import Path

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def setup_git_repo():
    """Setup the Git repository for GitHub migration."""
    
    print("🚀 Setting up StockPredictor for GitHub migration...")
    
    # Check if we're in a git repository
    if not os.path.exists('.git'):
        print("📁 Initializing Git repository...")
        if not run_command("git init", "Initialize Git repository"):
            return False
    
    # Add remote origin
    remote_url = "https://github.com/onjoroge1/predictive_stock_analysis.git"
    print(f"🔗 Adding remote origin: {remote_url}")
    if not run_command(f"git remote add origin {remote_url}", "Add remote origin"):
        # If remote already exists, update it
        run_command(f"git remote set-url origin {remote_url}", "Update remote origin")
    
    # Add all files
    print("📦 Adding files to Git...")
    if not run_command("git add .", "Add all files"):
        return False
    
    # Create initial commit
    print("💾 Creating initial commit...")
    if not run_command('git commit -m "Initial commit: StockPredictor AI-powered stock prediction system"', "Create initial commit"):
        return False
    
    # Set default branch to main
    print("🌿 Setting default branch to main...")
    run_command("git branch -M main", "Set default branch")
    
    # Push to GitHub
    print("🚀 Pushing to GitHub...")
    if not run_command("git push -u origin main", "Push to GitHub"):
        print("⚠️  Push failed. You may need to authenticate or the repository might not exist yet.")
        print("   Please ensure the GitHub repository exists and you have push access.")
        return False
    
    print("🎉 Successfully migrated to GitHub!")
    print(f"   Repository: {remote_url}")
    print("   Next steps:")
    print("   1. Verify the repository on GitHub")
    print("   2. Set up GitHub Actions for CI/CD")
    print("   3. Configure branch protection rules")
    print("   4. Add collaborators if needed")
    
    return True

def create_github_actions():
    """Create GitHub Actions workflow for CI/CD."""
    
    os.makedirs('.github/workflows', exist_ok=True)
    
    workflow_content = """name: StockPredictor CI/CD

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: [3.9, 3.10, 3.11]

    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python ${{ matrix.python-version }}
      uses: actions/setup-python@v4
      with:
        python-version: ${{ matrix.python-version }}
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        pip install -r requirements-scheduler.txt
    
    - name: Run tests
      run: |
        python test_critical_fixes.py
        python test_probability_fixes.py
        python test_log_return_fix.py
    
    - name: Check code quality
      run: |
        pip install flake8
        flake8 src/ --count --select=E9,F63,F7,F82 --show-source --statistics

  daily-refresh:
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.11'
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        pip install -r requirements-scheduler.txt
    
    - name: Run daily refresh
      env:
        TWELVE_DATA_API_KEY: ${{ secrets.TWELVE_DATA_API_KEY }}
      run: |
        python daily_data_refresh.py --run-now
"""
    
    with open('.github/workflows/ci.yml', 'w') as f:
        f.write(workflow_content)
    
    print("✅ Created GitHub Actions workflow")

def main():
    """Main setup function."""
    print("🎯 StockPredictor GitHub Migration Setup")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists('src/prediction_service.py'):
        print("❌ Error: Please run this script from the StockPredictor root directory")
        sys.exit(1)
    
    # Setup Git repository
    if setup_git_repo():
        # Create GitHub Actions
        create_github_actions()
        
        # Add GitHub Actions to Git
        run_command("git add .github/", "Add GitHub Actions")
        run_command('git commit -m "Add GitHub Actions CI/CD workflow"', "Commit GitHub Actions")
        run_command("git push", "Push GitHub Actions")
        
        print("\n🎉 Migration complete!")
        print("📋 Next steps:")
        print("1. Go to https://github.com/onjoroge1/predictive_stock_analysis")
        print("2. Add your API keys as repository secrets")
        print("3. Enable GitHub Actions")
        print("4. Set up branch protection rules")
        print("5. Add collaborators if needed")
    else:
        print("❌ Migration failed. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
