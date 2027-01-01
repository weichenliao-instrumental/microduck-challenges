# 2 公尺短跑實驗 · baseline-v1

**第 1,000 號 checkpoint 表現最佳，5 次都跑完 2 公尺，平均 5.061 秒。** 同一台 Mac 上的官方參考模型為 4.872 秒，相差 0.189 秒。這是本機 Arena 模擬成績，尚未提交排行榜。

[每次完賽結果](scores.csv) · [訓練指標](training.csv) · [任務設定](params/challenge.toml) · [PPO 參數](params/agent.yaml) · [模擬環境參數](params/env.yaml)

## 這次想知道什麼

保留官方預設獎勵，觀察第一個能穩定完賽的存檔出現在哪一輪，再從 5 次都完賽的存檔中選平均時間最短的模型。這次只跑一組訓練種子，結果可供後續實驗比較。

- 第 500 號是第一份 5 次都完賽的存檔，平均 8.474 秒。之後的每份存檔都達到 5/5。
- 第 1,000 號在 0.55 m/s 的指令下，依序跑出 5.115、5.040、5.040、5.080、5.030 秒。第 1,250 號的平均時間只慢了 0.006 秒。
- 從第 1,000 號到最後一份，平均訓練獎勵從 134.48 提升到 140.56，完賽時間卻從 5.061 秒增加到 5.389 秒。依實際完賽表現選用 `model_1000.onnx`，比最後一份快 0.328 秒。

## 13 份存檔的評測

Arena 先用 0.20 到 1.20 m/s 的 21 組速度指令試跑，再將最快的三組分別用種子 1–5 評測，取平均時間最短的一組。指令速度是給模型的目標。跌倒或逾時一律計 50 秒，因此前兩列的 50 秒是罰時。

| 存檔編號 | 指令速度 (m/s) | 完賽次數 | 平均計分時間 (秒) |
| ---: | ---: | ---: | ---: |
| 0 | 0.55 | 0/5 | 50.000 |
| 250 | 0.90 | 0/5 | 50.000 |
| 500 | 0.45 | 5/5 | 8.474 |
| 750 | 0.50 | 5/5 | 5.421 |
| **1000** | 0.55 | 5/5 | **5.061** |
| 1250 | 0.55 | 5/5 | 5.067 |
| 1500 | 0.55 | 5/5 | 5.221 |
| 1750 | 0.50 | 5/5 | 5.550 |
| 2000 | 0.50 | 5/5 | 5.580 |
| 2250 | 0.50 | 5/5 | 5.658 |
| 2500 | 0.55 | 5/5 | 5.573 |
| 2750 | 0.55 | 5/5 | 5.261 |
| 2999 | 0.55 | 5/5 | 5.389 |

`scores.csv` 的五個種子欄位記錄完賽秒數或 `fall`。訓練編號從 0 開始，第 2,999 號即第 3,000 輪。訓練指標擷取自這 13 輪的 TensorBoard 紀錄，終止指標沿用原始數值，單位不是百分比。

## 訓練紀錄

| 項目 | 實際設定 |
| --- | --- |
| 任務 | `Mjlab-Sprint2m-MicroDuck`，平地 2 公尺，從頭訓練 |
| 程式版本 | [5cee942d8](https://github.com/pollen-robotics/microduck-challenges/tree/5cee942d8b434aafd395070facb659034aac3b5e)，訓練時無未提交變更 |
| 環境套件 | [mjlab-microduck 1efd853be](https://github.com/pollen-robotics/microduck_rl/tree/1efd853be9fcdf050da24b5723cb74ada9a731d7)，mjlab 1.3.0，MuJoCo 3.10.0，Warp 1.12.0 |
| 訓練平台 | Hugging Face Jobs，1 張 NVIDIA L4，Python 3.12.13，PyTorch 2.9.1，rsl-rl-lib 5.0.1 |
| 時間 | 2026-12-31 05:33 UTC 開始訓練，訓練迴圈耗時 2 小時 4 分 7 秒 |
| 訓練量 | seed 1，4,096 個環境 × 每輪 24 步 × 3,000 輪，共 294,912,000 步 |
| 三項可調獎勵 | 追蹤前進速度 2.0、保持直立 2.0、雙腳滯空時間 3.0 |
| PPO | Actor 與 Critic 隱藏層均為 512、256、128，ELU，開啟觀測正規化。初始學習率 0.001，自適應調整 |
| 存檔 | 每 250 輪以及最後一輪，模型權重與原始 TensorBoard 檔另存於私人庫 |
| 評測 | Microduck Arena 0.7.0，runner 5，macOS arm64，控制頻率 50 Hz，61 維輸入、14 維輸出 |

訓練前的 62 項共用設定、致動器及套件檢查和兩次 CPU 短訓練均通過。全套測試在 macOS 和 Linux 各通過 181/182 項，唯一未通過的是另一個項目 6 m Sock Heist 的步行距離測試。Sprint 訓練全程沒有記錄到 NaN 終止。

## 重現與核對

在上方程式版本的 checkout 使用其 `uv.lock`。訓練指令需要 NVIDIA GPU，以下為實際在訓練機執行的參數。GPU 訓練即使使用相同種子也可能產生不同模型。

```sh
uv sync --frozen --group workshop
uv run --no-sync train Mjlab-Sprint2m-MicroDuck \
  --env.scene.num-envs 4096 --agent.max-iterations 3000 \
  --agent.seed 1 --agent.logger tensorboard --agent.run-name baseline-v1
```

有最佳模型檔時，可在同版本環境執行 `uv run --no-sync arena score model_1000.onnx --event sprint-2m`。不同 CPU 的模擬成績可能有些微差異。

最佳 ONNX 的 SHA-256 為 `37813c462d1cf547d5f4f83d18ccb5aacf0a7173b9f4d8b7667227e092642e43`。參數檔供查閱，`env.yaml` 略去一處未啟用的診斷輸出路徑。
