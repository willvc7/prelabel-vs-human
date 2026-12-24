# results：notebook 的評估輸出

由 notebook 第 14-5 節產生（test 216 張，last.pt，640 輸入）。每次評估另存一份，檔名是執行時間，**最新、最完整的是 `20261223-132646`**（Kaggle 執行，E0、E1、E2 各 seed 0–4）。`20261217-*` 是 Colab 上只有 seed 0、1 時的評估，其中 E0 seed 0 與 E1 seed 1 之後接續訓練過，數字以最新一份為準。

| 檔案 | 內容 |
|---|---|
| `results_v10_runs_*.csv` | 每次訓練一列：各類別 AP@0.5:0.95 與 recall、是否崩潰、評估用的權重 |
| `results_v10_summary_*.csv` | 各組跨 seed 的平均、最小、最大值 |

- 表中的 `E2` 是刪除 COCO 鴕鳥框後的 E2v3；`v9 ext_auto` 是第一次補測新三類的初版模型。
- `animals4_AP` 是原四類的平均。
- 七類平均與信賴區間由 `analysis/eval_bootstrap.py` 在本機重算，結果在 `analysis/results/bootstrap_ci.json`。兩邊的單類 AP 多數差異在 0.02 以內、最多 0.032（bird），七類平均最多差 0.007，因為本機讀的是 `--save-txt` 匯出、座標已四捨五入的預測檔。

四類動物階段（期末報告 Part 1–4）的早期結果移到 `docs/history/part2_4class_results_summary.csv`，只作紀錄。這份表和期末報告的數字對不上（例如 auto_simfix 0.745 高於完整人工標註 gt_full 0.622，而報告中 0.745 是 auto_manual），可能來自較早的訓練版本，來源未查證；四類的結論以期末報告為準。
