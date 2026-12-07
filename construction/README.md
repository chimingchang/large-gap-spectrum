# construction/ — 構造（Chang–Liu–Ma, arXiv:2609.39930）的實數版本

這個目錄與 `lgs/`（bootstrap 上界求解器）獨立，只用 float64（numpy + numba）。

採用的定義：論文第 2.3、3 節的 band-clearing 初始函數

    F_B^clear = F_MWK + 6 𝒜_B + Repair_B[ −μ_MWK |_{0<E≤B} ]

不做後續的整數離散化。它是模不變的，保留真空，在 0 ≤ E ≤ B 沒有任何譜，B 以上是連續密度。
「實數版構造在 (a, B) 成立」在這裡指這個連續密度逐點非負。

| 檔案 | 內容 |
|---|---|
| `kernel.py` | 規範模完備化的譜核 Q_{J,J'}(E,E')（Kloosterman 和、Ramanujan 和的尾項、Z_{J,J'}(1/2) 的平滑求和）、MWK 密度 |
| `clear.py` | band 算子 P_B = I + R_B 的 Nyström 反演、threshold anchor 𝒜_B、F_B^clear 在 B 以上的密度 |
| `modular_check.py`, `check_clear.py` | 以 F(τ) = F(−1/τ) 驗證譜核與完整的 F_B^clear |
| `scan.py`, `crit_scan.py` | 掃描 B，找密度為負的區域 |
| `inserted.py`, `verify_ins.py`, `run_refine.py`, `run_a1.py` | 帶自旋的 band clearing 加插入能階：LP、細格點驗證與 cutting plane、模不變性檢查 |
| `sol_a*_g*.pkl` | 通過驗證的解（原子位置與權重、band seed） |
| `RESULTS.md` | 結果與結論（第一部分：純 band clearing；第二部分：插入能階） |

執行：`pip install numpy scipy mpmath numba`，然後 `python3 scan.py <a> <B1> <B2> ...`。
第一次執行會計算並快取 Kloosterman 和（`_cache/`，約 2 分鐘）。

限制：band 反演的條件數約為 e^{17.8 B}，與 a 無關。Z_{J,J'}(1/2) 只有約 2×10⁻⁵ 的精度，
所以含 J = ±1 列的 B > 1 目前不可靠；B ≤ 1 只用到純量列，核是精確的 Ramanujan 和。

## 高精度核（2026-12-07）

`kloost.py`、`kernel2.py`、`inserted2.py`、`verify2.py` 取代 `kernel.py`、`inserted.py`、`verify_ins.py`。舊核的 Z_{J,J'}(1/2) 在高自旋對上錯到 10⁻²，舊的 `sol_*.pkl`、`solint_*.pkl` 不可用（見 RESULTS.md 第四部分）。

執行：`python3 verify2.py <a> <g> [--margin 0.02] [--Jmax 13] [--mod] [--small]`。第一次執行要算 168 個自旋對的 Kloosterman 和到 2×10⁵（`_cache/`，四核約 1 小時）。

## 多精度流程（2026-12-07，RESULTS.md 第五部分）

`zfit*.py`、`zconst_build.py`（由模不變性求 Z_{J,±1}(n+1/2)，結果在 `zconst_spin1.json`）、`dd.py`、`kernel3.py`、`inserted3.py`、`fine3.py`。第四部分的 float64 結果已被取代（a = 2 的 1.45 不成立）。

執行：`pip install python-flint mpmath numba scipy`，然後 `python3 fine3.py <a> <g> [--margin 0.02] [--nb 40] [--mod]`（每點約 6 分鐘，僅限 g < 2）。

## 原子範圍掃描（2026-12-07，RESULTS.md 第六部分）

`scan4.py`（`scan2 <a> <Jatom> <g...>` 掃描能量上限與原子間距；`diag <a> <g...>` 依輸出自旋分解；`dump <a> <g>` 存出系統）、`diag2.py`（對偶證書與範圍外原子的約化成本）、`mplp2.py` 與 `mpcut.py`（Arb 單純形法與切平面迴圈，正確但慢）。
