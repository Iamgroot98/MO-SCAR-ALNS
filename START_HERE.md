# All previous UOWSN project code — original formats

This bundle collects the available original Python, Jupyter, data, plotting/analysis and presentation-source packages for this scheduling project. Versions are kept separate. The original source bytes are preserved; no optimizer was rerun or retuned for this packaging task.

## Added standalone simulator

Open **06_Simulator** in VS Code and use `UOWSN_Simulator.ipynb`, or run `python run_simulator.py --instance all` from that folder. It contains the unchanged `uowsn.py` model, a new export runner and demonstration outputs for the three original presets. Its README explains fixed scenarios, array shapes and use with the existing algorithms. The model was already embedded in the algorithm packages; this folder makes it easy to inspect and run separately. No optimizer runs are started by the simulator.

## Choose a project

| Folder | Contents | Open/run |
|---|---|---|
| `01_SA_ILS_GA_Notebook/UOWSN_VSCode` | Self-contained SA/ILS/GA notebook, reference results, saved-run notebook and extracted Python modules | `UOWSN_GA_SA_ILS_VSCode.ipynb` |
| `02_ACO_Complete_Source` | Original model, SA/ILS/GA/ACO code, experiment drivers, analysis, data, plots and report sources | `ACO_UOWSN_VSCode.ipynb`; see `README_ACO.txt` |
| `03_Hybrid_Original/MO_SCAR_ANLS_v0_1` | Original hybrid, Pareto archive, validation code, saved data and all standalone/convergence notebook variants | `MO_SCAR_ANLS_VSCode.ipynb`; see this folder's `README.md` |
| `04_Matched_Diagnostics/MO_SCAR_Diagnostics` | Later matched SA/ILS/GA/hybrid comparison, mechanism probes, shared starts, checkpoints and completed pilot | **`MO_SCAR_Diagnostics.ipynb` — recommended starting point** |
| `05_Presentation_and_Analysis_Source/MO_SCAR_ANLS_Design` | LaTeX slides/notes, figure-generation Python and the saved long-run evidence | See this folder's `README.md` |

## Run in VS Code

1. Extract the whole ZIP.
2. Open the particular project folder listed above in VS Code. Keep its companion files together.
3. Select a Python 3.12 environment and install that folder's requirements, for example:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Open the corresponding notebook and select the same Python kernel.
5. For the later matched comparison, the diagnostic notebook defaults to displaying its completed pilot. Change `RUN_NEW_SEARCH=True` only when you want new optimization runs. Historical notebook versions retain their original run flags and budgets; read their configuration cells before Run All.

Use a separate kernel/process when switching project folders: several versions contain modules with the same names. Earlier results use different search-counter definitions from the later matched harness, as explained in the reports. The folders are preserved versions, not one merged implementation.

## Included data and verification scope

Original saved schedules, results JSON/CSV, plots, validation records, requirements and relevant LaTeX sources are retained with their packages. Historical validation logs describe earlier checks; this packaging task did not repeat the expensive experiments. Archive integrity, notebook JSON, Python syntax and source-file hashes were checked. Python 3.12/Windows VS Code execution of every historical configuration is not newly established by packaging.

`SOURCE_INVENTORY.json` records the originating archives and SHA-256 values for every preserved file. The notebook's embedded model and GA modules are also exposed under `01_SA_ILS_GA_Notebook/UOWSN_VSCode/extracted_modules` for direct reading. Binary checkpoint state and Python caches are excluded.
