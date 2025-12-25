#!/bin/bash
# -*- coding: utf-8 -*-
#
# One-click script to run all visualization tasks
#
# This script executes the complete pipeline:
# 1. Data collection from evaluation results
# 2. Radar chart generation
# 3. Line chart generation
# 4. Bar chart generation
#
# Usage: bash utils/draw/run_all_plots.sh
#

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project root directory
PROJECT_ROOT="/root/autodl-tmp/food"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Food Evaluation Visualization Pipeline${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Step 1: Data Collection
echo -e "${YELLOW}[Step 1/4]${NC} Collecting and organizing evaluation data..."
python3 "${PROJECT_ROOT}/utils/data_collect/collect_stats.py"

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓${NC} Data collection completed successfully"
else
    echo -e "${RED}✗${NC} Data collection failed"
    exit 1
fi

echo ""

# Step 2: Generate Radar Charts
echo -e "${YELLOW}[Step 2/4]${NC} Generating radar charts..."
python3 "${PROJECT_ROOT}/utils/draw/plot_radar.py"

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓${NC} Radar charts generated successfully"
else
    echo -e "${RED}✗${NC} Radar chart generation failed"
    exit 1
fi

echo ""

# Step 3: Generate Line Charts
echo -e "${YELLOW}[Step 3/4]${NC} Generating line charts..."
python3 "${PROJECT_ROOT}/utils/draw/plot_line.py"

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓${NC} Line charts generated successfully"
else
    echo -e "${RED}✗${NC} Line chart generation failed"
    exit 1
fi

echo ""

# Step 4: Generate Bar Charts
echo -e "${YELLOW}[Step 4/4]${NC} Generating bar charts..."
python3 "${PROJECT_ROOT}/utils/draw/plot_bar.py"

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓${NC} Bar charts generated successfully"
else
    echo -e "${RED}✗${NC} Bar chart generation failed"
    exit 1
fi

echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}✓ All visualizations completed!${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "Output locations:"
echo -e "  ${GREEN}•${NC} Organized data:  ${PROJECT_ROOT}/output/sum_up/"
echo -e "  ${GREEN}•${NC} Figures:         ${PROJECT_ROOT}/output/figure/"
echo ""
echo -e "Generated files:"
echo -e "  ${GREEN}•${NC} radar_basic_ability.pdf/png"
echo -e "  ${GREEN}•${NC} radar_estimation_ability.pdf/png"
echo -e "  ${GREEN}•${NC} line_portion_size_vs_variety.pdf/png"
echo -e "  ${GREEN}•${NC} bar_correlations.pdf/png"
echo ""
echo -e "${BLUE}========================================${NC}"

