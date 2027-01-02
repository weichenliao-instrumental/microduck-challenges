# 2 公尺短跑實驗 · speed-v2

**第 750 號 checkpoint 在 0.70 m/s 指令下 5 次全數完賽，平均 3.512 秒。** 相較 [baseline-v1](../baseline-v1/) 的最佳成績 5.061 秒，時間縮短 1.549 秒（30.61%）。同機官方參考模型為 4.872 秒。以下是本機 Arena 模擬結果，未提交排行榜。

[每次完賽結果](scores.csv) · [訓練指標](training.csv) · [任務設定](params/challenge.toml) · [PPO 參數](params/agent.yaml) · [模擬環境參數](params/env.yaml)

## 實驗設計與結果

將 `forward_reward`（`track_linear_velocity` 的權重）從 2.0 提高到 3.0，觀察小鴨能否在維持 5/5 完賽的前提下縮短時間。除了實驗名稱，其餘設定與 baseline-v1 相同。兩版各用 seed 1 從頭訓練一次，仍需換訓練種子驗證結果。

- 第 250 號首次 5 次全數完賽，平均 8.771 秒。第 500 號只完賽一次，另外四次跌倒。
- 第 750 號依序跑出 3.525、3.535、3.510、3.490、3.500 秒。從這一份起，連續 10 份存檔全數完賽，平均時間都短於基準最佳成績。
- 兩版各有 11/13 份存檔達到 5/5。新版第 2999 號平均 3.935 秒，較基準最後一份 5.389 秒縮短 1.454 秒。第 750 號比新版最後一份快 0.423 秒，選用 `model_750.onnx`。

## 13 份存檔的評測

Arena 先用 0.20 到 1.20 m/s 的 21 組速度指令試跑，再將最快的三組分別用種子 1–5 評測，取平均時間最短的一組。指令速度是給模型的目標。跌倒或逾時一律計 50 秒，因此第 500 號的計分平均包含四次罰時。

| 存檔編號 | 指令速度 (m/s) | 完賽次數 | 平均計分時間 (秒) |
| ---: | ---: | ---: | ---: |
| 0 | 0.55 | 0/5 | 50.000 |
| 250 | 0.30 | 5/5 | 8.771 |
| 500 | 0.80 | 1/5 | 40.899 |
| **750** | 0.70 | 5/5 | **3.512** |
| 1000 | 0.80 | 5/5 | 3.652 |
| 1250 | 0.70 | 5/5 | 3.693 |
| 1500 | 0.70 | 5/5 | 3.652 |
| 1750 | 0.70 | 5/5 | 4.321 |
| 2000 | 0.70 | 5/5 | 4.017 |
| 2250 | 0.70 | 5/5 | 4.014 |
| 2500 | 0.75 | 5/5 | 4.410 |
| 2750 | 0.70 | 5/5 | 3.893 |
| 2999 | 0.70 | 5/5 | 3.935 |

`scores.csv` 的五個種子欄位記錄完賽秒數或 `fall`。訓練編號從 0 開始，第 2,999 號即第 3,000 輪。訓練指標擷取自這 13 輪的 TensorBoard 紀錄，終止指標沿用原始數值，單位不是百分比。

## 訓練紀錄

| 項目 | 實際設定 |
| --- | --- |
| 任務 | `Mjlab-Sprint2m-MicroDuck`，平地 2 公尺，從頭訓練 |
| 程式版本 | [dce9f77f0](https://github.com/weichenliao-instrumental/microduck-challenges/tree/dce9f77f0a7017aeb9bc4ecbf03aacb292e3765d)，訓練時無未提交變更 |
| 環境套件 | [mjlab-microduck 1efd853be](https://github.com/pollen-robotics/microduck_rl/tree/1efd853be9fcdf050da24b5723cb74ada9a731d7)，mjlab 1.3.0，MuJoCo 3.10.0，Warp 1.12.0 |
| 訓練平台 | Hugging Face Jobs，1 張 NVIDIA L4，Python 3.12.13，PyTorch 2.9.1，rsl-rl-lib 5.0.1 |
| 時間 | 2027-01-01 20:50 UTC 開始訓練，訓練迴圈耗時 2 小時 5 分 38 秒 |
| 訓練量 | seed 1，4,096 個環境 × 每輪 24 步 × 3,000 輪，共 294,912,000 步 |
| 三項可調獎勵 | 追蹤前進速度 3.0、保持直立 2.0、雙腳滯空時間 3.0 |
| PPO | Actor 與 Critic 隱藏層均為 512、256、128，ELU，開啟觀測正規化。初始學習率 0.001，自適應調整 |
| 存檔 | 每 250 輪以及最後一輪，模型權重與原始 TensorBoard 檔另存於私人庫 |
| 評測 | Microduck Arena 0.7.0，runner 5，macOS arm64，控制頻率 50 Hz，61 維輸入、14 維輸出 |

訓練前的 62 項共用設定、致動器及套件檢查和兩次 CPU 短訓練均通過。全套測試在 macOS 通過 181/182 項，唯一未通過的是另一個項目 6 m Sock Heist 的步行距離測試。Sprint 訓練全程沒有記錄到 NaN 終止。

## 重現與核對

在上方程式版本的 checkout 使用其 `uv.lock`。訓練指令需要 NVIDIA GPU，以下為實際在訓練機執行的參數。GPU 訓練即使使用相同種子也可能產生不同模型。

```sh
uv sync --frozen --group workshop
uv run --no-sync train Mjlab-Sprint2m-MicroDuck \
  --env.scene.num-envs 4096 --agent.max-iterations 3000 \
  --agent.seed 1 --agent.logger tensorboard --agent.run-name speed-v2
```

有最佳模型檔時，可在同版本環境執行 `uv run --no-sync arena score model_750.onnx --event sprint-2m`。不同 CPU 的模擬成績可能有些微差異。

最佳 ONNX 的 SHA-256 為 `38999571e48f5302df7d03180c7d65521ac90669ebca2b07ff875f4d8be4ea78`。參數檔供查閱，`env.yaml` 略去一處未啟用的診斷輸出路徑。
