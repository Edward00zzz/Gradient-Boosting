# Publication notes

- Source notebook: `Gradient_boosting(2).ipynb`, supplied by the project author with saved outputs.
- Published notebook: 27 substantive code cells, each labeled with a stable Cell number. Comment-only, installation, environment-export, and empty cells were removed from the analysis sequence. Narrative interpretation was moved to `PROJECT_GUIDE.md`.
- Original source comments were replaced by stable labels. All 27 executable abstract syntax trees match the corresponding source cells. Saved execution counters retain their original values and therefore contain gaps; use the Cell labels for guide references.
- All nine embedded plots and all numeric output tables were preserved. Machine-specific output-folder strings in the final success message were generalized. Figures are original outputs, not re-created results.
- The HTML report was exported from these saved outputs without executing the notebook. Its code sections can be expanded in a browser.
- The seven supplied output artifacts were copied byte-for-byte. Their metadata records the earlier saved artifact run; they were not regenerated during publication. Summary metrics agree with the later notebook to the displayed precision, but no independent claim of identical full-data predictions across reruns is made.
- Dependency versions were supplied by the author. `requirements.txt` is the direct package list; `environment-freeze.txt` is the wider Windows environment snapshot and includes packages not used in the project.
- Checks include Python syntax, cell structure, plot preservation, CV-summary arithmetic, threshold arithmetic, and submission format/probability validity. The model's compressed stream and embedded tree configuration were inspected; it was not unpickled or re-evaluated here. The notebook records the author's successful reload prediction check.
- Raw Kaggle data was not supplied for this publication task, so end-to-end retraining, independent test-ID comparison against the raw file, and model prediction reproduction were not performed here.
