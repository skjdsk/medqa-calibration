# November 29 temperature scaling

Run reproduce.py --output_dir PATH from DL_Final, using a new empty output directory. The two selected checkpoints use separate temperatures fitted on the same 250 MedQA validation IDs. The other 250 validation rows are exploratory diagnostics because checkpoint selection used all 500. The fitted temperatures are applied unchanged to MedQA test, MedMCQA validation, and PubMedQA expert labels. No reporting-set labels are used for fitting. Source CSV files are unchanged. MedQA test IDs are split-qualified in derived outputs to avoid collisions with train-row IDs. comparison.csv contains per-seed metrics; across_seeds.csv contains means and sample standard deviations.


From the repository root:

```powershell
python outputs/dpo_temperature_20261129/reproduce.py --output_dir outputs/dpo_temperature_recheck
```
