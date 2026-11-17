# Pipeline Scripts

This folder contains various pipeline scripts for analyzing and screening cryptocurrencies.

## Files

### Main Pipeline Scripts
- **pipeline_v1.py** - Basic pipeline with onchain momentum and fundamental scoring
- **pipeline_v2.py** - Enhanced pipeline with supply dynamics analysis
- **pipeline_v3.py** - Advanced pipeline with technical confirmation signals
- **pipeline_v4.py** - Most advanced pipeline with clustering and peer ranking

### Supporting Scripts
- **ensemble_rl_gmma.py** - Combines RL (Reinforcement Learning) and GMMA models for meta-ensemble predictions
- **concat_data.py** - Utility to concatenate historical and updated Bitcoin data
- **run_pipeline.py** - Orchestrates the full pipeline execution

## Usage

All pipelines should be run from the project root directory using module notation:

```bash
cd /home2/MarketAnalysis
python -m altseason.pipelines.pipeline_v4
```

## Output

All pipeline results are saved to the `Results/` folder at the project root:
- `pipeline_results_v1.csv`
- `pipeline_results_v2.csv`
- `pipeline_results_v3.csv`
- `pipeline_results_v4.csv`

## Data Storage

Pipeline data is stored in:
- Database files: `MarketData/market_analysis_*.duckdb`
- Market data: `MarketData/market_data_*/`
