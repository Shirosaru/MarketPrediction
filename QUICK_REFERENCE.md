# Quick Reference - Cleaned Folder Structure

## ✅ Current Structure (Clean & Organized)

```
MarketAnalysis/
│
├── 📁 AltcoinRL_Modern/          # Reinforcement Learning
│   ├── env.py
│   ├── train.py
│   ├── predict.py
│   └── checkpoints/
│
├── 📁 altseason/                 # Main Prediction Engine
│   ├── 📁 models/               # ✨ GMMA models (19 files)
│   │   ├── gmma_model_0.5m.pkl
│   │   ├── gmma_model_1m.pkl
│   │   └── ... (up to 18m)
│   │
│   ├── 📁 pipelines/            # ✨ All pipeline scripts
│   │   ├── pipeline_v1.py
│   │   ├── pipeline_v2.py
│   │   ├── pipeline_v3.py
│   │   ├── pipeline_v4.py
│   │   ├── ensemble_rl_gmma.py
│   │   ├── concat_data.py
│   │   ├── run_pipeline.py
│   │   └── README.md
│   │
│   ├── screen.py                # Screening tools
│   ├── run_gmma.py              # Single predictions
│   ├── train_gmma.py            # Model training
│   └── features_gmma.py         # Feature engineering
│
├── 📁 foundation/                # Core Infrastructure
│   ├── universe.py              # Universe management
│   ├── fetchers.py              # Data fetching
│   ├── storage.py               # Database layer
│   ├── signals.py               # Signal computation
│   ├── clustering.py            # Token clustering
│   └── normalization.py         # Feature normalization
│
├── 📁 MarketData/                # Data Storage
│   ├── market_analysis.duckdb
│   ├── market_analysis_v2.duckdb
│   ├── market_analysis_v3.duckdb
│   ├── market_analysis_v4.duckdb
│   └── market_data*/            # Raw data folders
│
├── 📁 Results/                   # ✨ All Outputs
│   ├── pipeline_results_v*.csv
│   ├── screen_results_*.csv
│   ├── output*.log
│   └── trend_screener_*.csv
│
├── 📁 archive/                   # Historical Code
│   └── OLD/                     # Archived projects
│
├── 📄 README.md                  # ✨ Project overview
├── 📄 INSTRUCTIONS.md            # ✨ Updated usage guide
├── 📄 CLEANUP_SUMMARY.md         # This cleanup log
├── 📄 SERVER_SETUP.md            # Server config
└── 📄 requirements.txt           # Dependencies
```

## 🎯 Key Locations

### Running Scripts
```bash
# Screen cryptos
python -m altseason.screen --mode focus --models-dir altseason/models

# Run pipeline
python -m altseason.pipelines.pipeline_v4

# Train models
python -m altseason.train_gmma --data [path]
```

### Finding Things
- **Models**: `altseason/models/`
- **Results**: `Results/`
- **Pipelines**: `altseason/pipelines/`
- **Data**: `MarketData/`
- **Old Code**: `archive/OLD/`

## 📊 What Changed

### ✅ Moved to Proper Locations
- ✨ **19 model files** → `altseason/models/`
- ✨ **7 pipeline files** → `altseason/pipelines/`
- ✨ **5 log files** → `Results/`
- ✨ **OLD folder** → `archive/OLD/`

### ✅ Updated Code
- All pipeline import paths fixed
- All database paths use absolute references
- All result paths point to `Results/`
- Documentation updated with new paths

### ✅ Created Documentation
- `README.md` - Project overview
- `altseason/pipelines/README.md` - Pipeline docs
- `CLEANUP_SUMMARY.md` - Detailed changelog

## 🚀 Quick Commands

```bash
# Change to project root
cd /home2/MarketAnalysis

# Screen focus coins
python -m altseason.screen --mode focus --horizons 1,3,6,12,18 --models-dir altseason/models

# Screen top 1000
python -m altseason.screen --mode screen --limit 1000 --horizons 3,6,12 --models-dir altseason/models

# Single coin prediction
python -m altseason.run_gmma --data BTC-USD --horizons 3,6,12 --models-dir altseason/models

# Run advanced pipeline
python -m altseason.pipelines.pipeline_v4

# Check results
ls -lh Results/
```

## 🎉 Benefits

1. **Clean Root** - Only 3 main folders + documentation
2. **Organized Results** - All outputs in one place
3. **Grouped Code** - Related scripts together
4. **Working Imports** - All paths fixed
5. **Better Navigation** - Easy to find things
6. **Preserved History** - Nothing deleted, just organized

## 📝 Notes

- Run all scripts from project root (`/home2/MarketAnalysis`)
- Use `python -m` notation for module imports
- Results automatically save to `Results/` folder
- Models located in `altseason/models/`
- Old code preserved in `archive/` (not deleted)







