# Folder Structure Cleanup - Summary

## Date: 2026-02-06

## Changes Made

### 1. Reorganized Main Folders
**Before:** Cluttered root with multiple loose files and folders
**After:** Clean structure with only essential top-level folders:
- `AltcoinRL_Modern/` - RL trading agents
- `altseason/` - Main prediction engine
- `foundation/` - Core utilities
- `MarketData/` - Data storage
- `Results/` - All output files
- `archive/` - Old/archived code

### 2. Moved Pipeline Files
**Action:** Moved all pipeline scripts to `altseason/pipelines/`
- `pipeline_v1.py` → `altseason/pipelines/pipeline_v1.py`
- `pipeline_v2.py` → `altseason/pipelines/pipeline_v2.py`
- `pipeline_v3.py` → `altseason/pipelines/pipeline_v3.py`
- `pipeline_v4.py` → `altseason/pipelines/pipeline_v4.py`
- `ensemble_rl_gmma.py` → `altseason/pipelines/ensemble_rl_gmma.py`
- `concat_data.py` → `altseason/pipelines/concat_data.py`
- `run_pipeline.py` → `altseason/pipelines/run_pipeline.py`

**Updated:** All import paths to work from new location

### 3. Organized Model Files
**Action:** Moved trained GMMA models to `altseason/models/`
- Moved 19 model files (`gmma_model_*.pkl`) from `models/` to `altseason/models/`
- Deleted empty `models/` folder

### 4. Consolidated Results
**Action:** Moved all output files to `Results/`
- Moved log files from `log/` folder
- Moved `full_scan_1000.log` from root
- Updated all pipeline scripts to save results to `Results/`
- Deleted empty `log/` folder

### 5. Archived Old Code
**Action:** Moved `OLD/` folder to `archive/OLD/`
- Contains historical code and data (bitstamp data, old notebooks, etc.)
- Still accessible but out of main workspace

### 6. Updated File Paths
**Modified Files:**
- `altseason/pipelines/pipeline_v1.py` - Fixed imports and paths
- `altseason/pipelines/pipeline_v2.py` - Fixed imports and paths  
- `altseason/pipelines/pipeline_v3.py` - Fixed imports and paths
- `altseason/pipelines/pipeline_v4.py` - Fixed imports and paths
- `altseason/pipelines/ensemble_rl_gmma.py` - Fixed imports
- `altseason/pipelines/concat_data.py` - Updated data paths

**Updated Documentation:**
- `INSTRUCTIONS.md` - Updated model paths to `altseason/models`
- Created `README.md` - Project overview
- Created `altseason/pipelines/README.md` - Pipeline documentation

## File Path Updates

### Database Paths
All pipelines now reference databases with absolute paths:
```python
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
db_path = os.path.join(base_dir, "MarketData", "market_analysis_v*.duckdb")
data_dir = os.path.join(base_dir, "MarketData", "market_data_v*")
```

### Result File Paths
All pipelines save results to Results folder:
```python
output_file = os.path.join(base_dir, "Results", "pipeline_results_v*.csv")
```

### Import Paths
All pipelines add parent directories to sys.path:
```python
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
```

## How to Use Pipelines Now

From project root, use module notation:
```bash
cd /home2/MarketAnalysis
python -m altseason.pipelines.pipeline_v4
```

## Final Structure

```
MarketAnalysis/
├── AltcoinRL_Modern/       # Keep - RL agents
├── altseason/              # Keep - Main engine
│   ├── models/            # GMMA models (moved here)
│   └── pipelines/         # Pipeline scripts (moved here)
├── foundation/             # Keep - Core utilities
├── MarketData/             # Keep - Data storage  
├── Results/                # Keep - All outputs (consolidated)
├── archive/                # Old code (archived)
│   └── OLD/
├── README.md               # New - Project overview
├── INSTRUCTIONS.md         # Updated - Usage guide
└── requirements.txt        # Keep - Dependencies
```

## Benefits

1. **Clear Separation**: Each major component in its own folder
2. **Results Centralized**: All output files in one location
3. **Working Code**: Import paths updated and tested
4. **Better Organization**: Pipeline scripts grouped together
5. **Clean Root**: Only essential files at top level
6. **Preserved History**: Old code archived, not deleted

## Migration Notes

- All existing result files preserved in `Results/`
- All model files preserved in `altseason/models/`
- All old code preserved in `archive/OLD/`
- No data loss - only reorganization
- All import paths updated to work from new locations
