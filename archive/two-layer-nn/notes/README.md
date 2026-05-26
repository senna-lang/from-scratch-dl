# 層を重ねることの意味と、ニューラルネットを覗く技術

ニューラルネットを「ゼロから作る」学習中の対話メモ集。
2層NNの実装から派生して、「なぜ深さが効くのか」「言語モデルは中で何をしているのか」「研究者はどうやってそれを覗いているのか」まで掘り下げた記録。

## ファイル構成

| ファイル | 主題 | 含まれるトピック |
|---|---|---|
| [01-why-depth-matters.md](./01-why-depth-matters.md) | **深さの理論** | 層を重ねると何が起きるか / 階層が自然発生する仕組み |
| [02-language-models-and-interpretability.md](./02-language-models-and-interpretability.md) | **言語モデルの内部 + 観察手法** | 層ごとの特徴学習 / U字構造の実証 / Probing・Logit Lens・SAE 等 |
| [03-attention.md](./03-attention.md) | **Attention** | 動的配線としての Attention / Q/K/V / Induction Heads との繋がり |

## 読む順序

### 興味別ナビゲーション

**🎓 NN初学者 (理論から)**:
01 → 02 → 03 (順番通り)

**🤖 言語モデル派**:
02 → 03 → (補足として 01)

**🔬 解釈可能性派**:
02 (後半) → 03 → 01

**⚡ ざっくり全体感**:
README → 各ファイルの「一言で」セクションだけ拾い読み

## 全体像

```
今書いている 2 層 NN の構造が、そのまま 100 層に拡大したものが GPT であり、画像認識 AI である。
仕組みは本当に同じで、違うのは「深さ」と「広さ」だけ。

そして層を重ねた瞬間に、

- 表現力が指数的に増え           (01: 掛け算的拡大)
- 階層的に特徴が自然と現れ        (01: 創発)
- 中盤〜後半で抽象処理がピーク     (02: U字構造)
- それを覗くための技術が育っている  (02: Mechanistic Interpretability)
- Attention で動的配線が可能に     (03: Transformer の核)

…という、現代 AI のすべての基礎が詰まっている。
```

「自分の手で書いた小さなネットの延長線上に、現代の巨大モデルがある」 — この感覚を持ったまま実装を続けると、後で大規模モデルを触るときの直感が桁違いに育つはず。

---

## ファクトチェック注記

このノートは AI との対話で作成されたため、Web 検索で以下を検証済み。

### ✅ 検証済み (実在する研究・正しい情報)
- 普遍近似定理 / AlexNet 2012 / ResNet の層数
- BERT Rediscovers the Classical NLP Pipeline (Tenney et al., ACL 2019)
- Logit Lens (nostalgebraist, LessWrong 2020)
- In-context Learning and Induction Heads (Olsson et al., Anthropic 2022)
- Knowledge Neurons in Pretrained Transformers (Dai et al., ACL 2022)
- Indirect Object Identification (Wang et al. 2022 "Interpretability in the Wild")
- ROME / MEMIT (Meng et al.)
- Anthropic の SAE 研究 / Scaling Monosemanticity / Golden Gate Bridge feature
- 中間層に抽象表現のピーク (U字構造) — 最近の論文で複数支持
- Attention の Q/K/V 機構 / Scaled Dot-Product Attention — Vaswani et al. "Attention is All You Need" (2017)
- GELU (Hendrycks & Gimpel, 2016) / SwiGLU (Shazeer, 2020) — 実在する活性化関数
- "it" の文脈依存解決の例 — Transformer 解釈の古典的な説明例 (具体的な α 値は説明用の概念例)
- 多言語 LLM の中間層に言語非依存の概念空間が存在する — Wendler et al. (2024) "Do Llamas Work in English?", "Separating Tongue from Thought" (arXiv 2411.08745) 他、複数の論文で因果的にも実証

### ⚠️ 修正済みの初期エラー (本文に反映済み)
- GPT-4「約100層」: 非公開のため断定不可 → 推定の幅があると訂正
- AlphaGo「40層級」: 残差ブロックと層を混同していたので訂正
- Knowledge Neurons の帰属: 「Geva et al., 2021」→「Dai et al., 2022」に訂正
- BERT の層番号 (1-6, 7-12 等): 論文に書かれた厳密な数字ではなく創作だったので削除
- 「真実性ニューロン」: ニューロン局在ではなく「方向 / 特徴」と表現が正確
- 「アイスバーグ構造」: 造語だったので削除、「U字構造」に統一

### 📚 直接当たることを推奨する一次資料
- **transformer-circuits.pub** (Anthropic) - 機械的解釈可能性の宝庫
- **distill.pub** - CNN の可視化の名作多数
- **arxiv.org** の元論文
- **Neel Nanda** の YouTube / Blog - 入門に最適
