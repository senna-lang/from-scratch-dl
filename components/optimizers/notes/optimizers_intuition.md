# Optimizer 直感まとめ

## 「歩き方」のたとえ

各 optimizer は勾配を見て「どのくらいの歩幅で重みを動かすか」を決める装置。
それぞれ性格が違う。

```
SGD:        勾配が大きいと大股、小さいと小股
            ━━━━━━━━━━━━━━━ 大股
            ┄┄ 小股 (進まない)

Momentum:   過去の歩幅を引きずる (慣性)
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ どんどん加速
            (止まりにくいが行き過ぎやすい)

AdaGrad:    パラメータごとに「これまでの勾配二乗の累積」を覚えていて、
            よく動いた次元ほど歩幅を縮める
            ━━━━━━ → ━━━ → ━━ → ━ → ┄ (徐々に減衰)

RMSProp:    AdaGrad の改良。過去の勾配二乗を「忘れる」(EMA)
            学習が止まらない
            ━━━━━━━━━━━━━━━━━━━━ (環境に応じて適応)

Adam:       Momentum (1次) + RMSProp (2次) の合わせ技
            勾配の方向は引きずる、大きさは正規化 → 一定の歩幅
            ━━ ━━ ━━ ━━ ━━ ━━ ━━ ━━ ━━ ━━ ━━ (安定して進む)
```

---

## 勾配の大きさと歩幅の関係 (核心)

| Optimizer | 歩幅の式 | 勾配の大きさは歩幅に影響する? |
|---|---|---|
| **SGD** | `W -= lr · grad` | **YES (比例)** — 10 倍急なら 10 倍動く |
| **Momentum** | `W -= lr · v` (v は grad の累積) | YES (緩和つき) |
| **AdaGrad** | `W -= lr · grad / sqrt(累積 grad²)` | 自動で縮小 (一度ずつ縮む) |
| **RMSProp** | `W -= lr · grad / sqrt(grad² EMA)` | 自動で正規化 (忘れる) |
| **Adam** | `W -= lr · (grad EMA) / sqrt(grad² EMA)` ≈ `±lr` | **NO (ほぼ消える)** |

### 数値で実感

`lr = 0.01` (SGD) / `lr = 0.001` (Adam) のとき:

| 勾配 | SGD 歩幅 | Adam 歩幅 |
|---|---|---|
| `0.001` | `0.00001` | `≈ 0.001` |
| `1.0` | `0.01` | `≈ 0.001` |
| `100` | `1.0` | `≈ 0.001` |

→ Adam は **勾配スケールに関係なく歩幅がほぼ一定**。深い層・浅い層が同じスピードで動ける。

---

## なぜ Adam が「神 optimizer」と呼ばれるか

NN の勾配は次元ごとにスケールが激しく違う:

```
出力層の重み:  grad ≈ 1.0    ← 急峻
入力層の重み:  grad ≈ 0.001  ← 平坦 (深い層は勾配消失気味)
```

SGD で `lr = 0.01` を使うと:
- 出力層: 歩幅 0.01 (適切)
- 入力層: 歩幅 0.00001 (進まない)

→ **1 つの lr で全層を満足させられない**。妥協すると片方が壊れる。

Adam は次元ごとに自動で正規化するので、両方が同じ歩幅で動ける。これが
「迷ったら Adam」「lr のチューニング不要」と言われる理由。

---

## 学習率 lr の役割の変化

| | SGD の lr | Adam の lr |
|---|---|---|
| 意味 | **歩幅そのもの** (grad との係数) | **歩幅の上限** (grad に依存しない) |
| 推奨値 | 1e-3 〜 1e-1 (慎重にチューニング) | 1e-3 〜 1e-4 (大体これで動く) |
| 大きすぎると | 発散、loss が NaN | 振動するが Adam の正規化で守られる |
| 小さすぎると | 停滞、学習が進まない | 単に遅い |

---

## 内部状態 (各 optimizer が記憶しているもの)

| Optimizer | 記憶する状態 | サイズ (重み比) |
|---|---|---|
| SGD | (なし) | 0× |
| Momentum | `v` (速度) | 1× |
| AdaGrad | `h` (累積 grad²) | 1× |
| RMSProp | `h` (grad² の EMA) | 1× |
| Adam | `m` (1次), `v` (2次), `iter` | 2× + α |

→ Adam は重み 1 GB のモデルで状態 2 GB 余計に食う。これが LLM 学習で
メモリ問題になり、AdamW の改良や省メモリ optimizer (Lion / Adafactor 等)
が研究されている背景。

---

## 実務での使い分け

```
迷ったら → Adam(lr=1e-3)
画像分類で SoTA 目指す → SGD + Momentum(0.9) + lr schedule (慎重チューニング)
LLM 学習 → AdamW (Adam + weight decay の正しい統合)
スパース勾配 (NLP の埋め込み等) → AdaGrad / Adam
省メモリ環境 → Adafactor / Lion (本プロジェクト未実装)
```

---

## 落とし穴: 状態を共有してはいけない

各 optimizer は内部状態を持つ (Adam の `m`, `v` 等)。
layer ごとに params の key が違う (Dense は `"W"`, BN は `"gamma"`)ので、
**1 つの optimizer インスタンスを全 layer で共有すると state の key 衝突で
クラッシュする**。

→ 本プロジェクトの `Network.__init__` では `copy.deepcopy(optimizer)` で
   layer ごとに独立 instance を持たせている (`network.py` 参照)。

---

## 参考

- Robbins & Monro 1951 — SGD の原型
- Polyak 1964 — Momentum
- Duchi et al. 2011 — AdaGrad
- Tieleman & Hinton 2012 — RMSProp (Coursera 講義)
- Kingma & Ba 2014 — Adam
- Loshchilov & Hutter 2017 — AdamW
- 各 optimizer のソース: `components/optimizers/*.py`
