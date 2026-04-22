# LLM 句子組合模組 — 資料流說明

## 概覽

本模組是 Core9 手語辨識專案的**上層整合層**，接在即時單字辨識系統後方，
將辨識出的 ASL Gloss 組成自然英文句子，並可選擇性顯示繁體中文翻譯。

**不修改任何既有辨識模型、資料集、序列規格或 manifest。**

---

## 資料流圖

```
【現有辨識系統】
       │
       │  每幀 rolling prediction
       │  (gloss, confidence, stability_ratio, false_trigger_ratio)
       ▼
┌─────────────────────────────────┐
│   GlossBufferManager            │
│   ─────────────────────────     │
│   • 門檻過濾                     │
│     - conf >= threshold         │
│     - stability >= min          │
│     - false_trigger <= max      │
│   • 同詞 cooldown (預設 2 s)    │
│   • 通過 → 加入 accepted buffer  │
│   • 拒絕 → 丟棄，不影響流程      │
└──────────────┬──────────────────┘
               │ accepted gloss list
               ▼
┌─────────────────────────────────┐
│   SentenceTrigger               │
│   ─────────────────────────     │
│   監聽三種觸發條件：              │
│   1. 停頓觸發 (pause_sec = 3s)  │
│      + min_words >= 2           │
│   2. 詞數上限 (max_words = 8)   │
│   3. 手動按鈕觸發 (force)        │
│                                  │
│   觸發後 pop_buffer() 並傳遞    │
└──────────────┬──────────────────┘
               │ gloss_list e.g. ["I","WANT","WATER"]
               │ + trigger_reason
               ▼
┌─────────────────────────────────┐
│   LLMSentenceRewriter           │
│   ─────────────────────────     │
│   Backend 優先順序：            │
│   1. OpenAI API (OPENAI_API_KEY)│
│   2. Ollama (localhost:11434)   │
│   3. 規則式 fallback (內建)     │
│                                  │
│   輸出：                         │
│   • raw_gloss_string            │
│   • english_sentence            │
│   • chinese_translation (可選)  │
│   • backend_used                │
└──────────────┬──────────────────┘
               │ RewriteResult
               ▼
┌─────────────────────────────────┐
│   Demo UI Panel (Tkinter)       │
│   ─────────────────────────     │
│   顯示區塊：                    │
│   • Currently recognised gloss  │
│   • Accepted gloss buffer       │
│   • Raw gloss sequence          │
│   • Natural English sentence    │
│   • Traditional Chinese (可切換)│
│   • Sentence history log        │
│                                  │
│   控制：                         │
│   • Simulate gloss (測試輸入)   │
│   • Send ↵ (強制觸發)           │
│   • Clear (清空 buffer)         │
│   • ZH 切換鈕                   │
└─────────────────────────────────┘
```

---

## 模組檔案清單

| 檔案 | 說明 |
|------|------|
| `src/llm_sentence/__init__.py` | 套件入口，匯出所有公開類別 |
| `src/llm_sentence/gloss_buffer_manager.py` | 緩衝區管理、cooldown、去重 |
| `src/llm_sentence/sentence_trigger.py` | 三種觸發條件監控 |
| `src/llm_sentence/llm_sentence_rewriter.py` | LLM 呼叫 + 規則 fallback + JSON 解析 |
| `demo_llm_sentence.py` | 正式啟動入口；根目錄薄 wrapper，轉發到 `tools/demo_llm_sentence.py` |
| `tools/demo_llm_sentence.py` | Demo UI 實作檔；包含 `LiveWebcamRunner` 整合 |

---

## 快速啟動

```bash
# 最小可展示版（無需 LLM，使用規則式 fallback）
python demo_llm_sentence.py

# 使用 OpenAI API
set OPENAI_API_KEY=sk-...
python demo_llm_sentence.py

# 使用本機 Ollama
# 確保 ollama serve 已啟動且 llama3 已下載
python demo_llm_sentence.py
```

---

## 接入現有辨識系統

在既有 rolling prediction loop 中，呼叫：

```python
# 建立應用程式實例
app = Core9LLMDemoApp(
    threshold=0.25,
    stability_ratio_min=0.35,
    false_trigger_ratio_max=0.60,
)

# 在辨識 thread 中每次有新預測就呼叫：
app.push_recognition_result(
    gloss="TEACHER",
    confidence=0.82,
    stability_ratio=0.75,
    false_trigger_ratio=0.15,
)

# 在主 thread 啟動 UI
app.run()
```

---

## LLM 限制規則

- **不得**添加 gloss 中未出現的關鍵資訊
- 只做最小必要文法修飾（添加冠詞、動詞變化、調整語序）
- 保留原始意思
- 若 LLM 回傳無效 JSON，自動 fallback 至規則式版本

---

## 範例

| Gloss 序列 | English | 中文 |
|------------|---------|------|
| `I WANT WATER` | I want water. | 我想要水。 |
| `TEACHER HELP ME` | Teacher, please help me. | 老師，請幫我。 |
| `SCHOOL LEARN STUDENT` | The students learn at school. | 學生在學校學習。 |

---

## 驗收確認

- [x] 同一詞不會持續重複加入 buffer（cooldown 機制）
- [x] 能把 2～5 個詞穩定組成一個句子
- [x] LLM 輸出與原 gloss 基本一致（Prompt 有明確限制）
- [x] UI 可直接用於專題展示（Tkinter，無需安裝額外 UI 框架）
- [x] 不影響既有辨識流程（只在上層整合）
