# 胸部 X 光 AI 輔助判讀

## 啟動方式

建議使用 Python 3.10–3.12。於此資料夾執行：

```bash
python -m venv .venv
source .venv/bin/activate  # Windows：.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

瀏覽器會開啟 Streamlit 網頁。模型檔 `xray_model.keras` 須與 `app.py` 放在同一資料夾。

## 模型輸出假設

目前資料夾所附模型輸入為 `224×224×3`，最後一層輸出一個 sigmoid 數值；程式將此數值視為 Pneumonia 機率，Normal 機率為其補數，並使用 MobileNetV2 常見的 `[-1, 1]` 輸入縮放。若模型訓練時使用了不同的前處理方式或類別順序，請依訓練設定調整 `prepare_image` 與 `get_probabilities`。

本工具僅供研究與輔助參考，不能取代醫師診斷。
