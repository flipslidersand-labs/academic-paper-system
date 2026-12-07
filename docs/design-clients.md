# クライアント接続と精度測定の設計(ドラフト v2)

状態: **Draft(2026-11-30、全面書き直し。2026-12-08 に、マージ済みの実装に合わせて修正)**。main にマージ済みなのは、MCP サーバー(#906)・共有クライアント(#995)・`paper-kb` CLI(#996)・`profiles.toml` による上書き(#997)・接続手順(`docs/manual.md` の 5 章、#998)。読み取り専用キー(#909)は draft、評価・トピック・日次ジョブは未着手で、これらは提案。
「確認済み」は手元のコマンド出力・コードで確かめたこと、「未確認」は確かめていないこと。

## 1. 目的と非目標

目的:
- Claude・Codex・Copilot・ローカル LLM・スクリプトのどれからでも、同じ知識ベース(検索・要約・メタデータ)を**読める**ようにする
- 関連度スコアと検索の精度を**測り**、改修の良し悪しと劣化を数字で見る
- 変える理由の違うものを**別々に調整**できるようにする(土台 / ターゲット)

非目標:
- 取り込み・要約生成・スコア計算を MCP / CLI から呼べるようにすること(書き込み系は REST を直接使う)
- claude.ai(Web)など、公開 HTTPS の窓口が要る接続
- 精度の目標値を先に決めること(測ってから決める)
- 本体(FastAPI + 検索 + 要約)の作り直し

## 2. 現状(実物で確認)

| 項目 | 状態 | 根拠 |
|---|---|---|
| 言語 | Python 3.12 以上。本体(`academic_paper/` の `.py`)4,686 行、`scripts/` の `.py` 2,030 行(2026-12-08 時点) | `pyproject.toml`。行数は `wc -l`(`academic_paper/` は直下・`routers/`・`services/`、`scripts/` は直下の `.py` 9 本。`.css`・`.sh` は除く) |
| REST API | 稼働。`X-API-Key` 認証 | `academic_paper/auth.py` |
| 読み取り専用キー | **無い**。`API_KEY` / `API_KEYS` は全スコープで、絞れるのは `INGEST_API_KEY`(ingest のみ)だけ。追加は #909(draft) | `auth.py` の `resolve_scopes` |
| MCP サーバー(stdio、読み取り系 5 ツール) | main にマージ済み(#906) | `academic_paper_mcp/server.py` |
| 共有クライアント | main にマージ済み(#995) | `academic_paper_client/__init__.py` |
| `paper-kb` CLI | main にマージ済み(#996)。プロファイルの上書きは #997 | `academic_paper_cli/__init__.py`、`pyproject.toml` の `[project.scripts]` |
| 接続手順 | main にマージ済み(#998) | `docs/manual.md` の 5 章 |
| 関連度スコア | 鮮度(半減期 30 日)+ カテゴリ一致。スコアは保存値で、`score-all` を動かすまで古いまま | `academic_paper/scorer.py` |
| 定時実行 | このリポには無く、非公開の ops リポ側 | `CLAUDE.md` |
| 評価用のラベル・クエリ集 | 無い | — |

## 3. 骨格: 土台とターゲット

変える理由が違うものを、別の置き場に分ける。

| | 土台(全クライアント共通) | ターゲット(クライアント・用途・関心ごと) |
|---|---|---|
| 変える理由 | 正しさ・互換・安全 | 使い勝手・関心への合わせ込み |
| 置き場 | コード(テストで守る) | 設定・データ(コードを変えない) |
| 変更の単位 | 土台の PR。全員に効くので評価の数字で良し悪しを見る | 設定・データの更新。差分だけを見る |
| 例 | エンドポイントとパラメータ、エラー分類、読み取り専用、キーを出さない、スコアの鮮度+カテゴリ、検索の RRF・nugget 抽出 | 検索の既定値、出力形式、ツール説明文、使うキー、関心トピックと重み |

```mermaid
flowchart TB
  subgraph TARGET[ターゲット: 設定・データ]
    PROF[プロファイル agent / pipe]
    TOPIC[関心トピック定義 非公開]
  end
  subgraph BASE[土台: コード]
    CORE[academic_paper_client]
    MCP[academic_paper_mcp]
    CLI[paper-kb CLI]
    EVAL[scripts/eval_ranking.py]
    API[REST API]
  end
  PROF --> CLI
  PROF -.->|未実装の提案| MCP
  TOPIC -.->|未実装の提案| EVAL
  MCP --> CORE
  CLI --> CORE
  EVAL -.->|未実装の提案| CORE
  CORE -->|HTTP GET| API
  AG[Claude Code / Codex / Copilot] --> MCP
  LLM[ローカル LLM] -->|標準入力にテキスト| CLI
  SC[シェル・cron・スクリプト] --> CLI
```

実線は main にある依存、点線は未実装の提案。`academic_paper_mcp/server.py` はプロファイルも `PAPER_PROFILE` も読まない(プロファイルを読むのは CLI だけ)。`scripts/eval_ranking.py` はまだ無い(P4)。

## 4. 土台

### 4.1 共有クライアント `academic_paper_client`(main にある・#995)

- 共有するもの(I/O 無し): エンドポイントごとのパス・クエリの組み立て(`search_request` など。未指定の絞り込みは送らない)、HTTP ステータス→種別(`auth` / `forbidden` / `not_found` / `bad_request` / `unreachable` / `timeout` / `server`)の分類(`classify_status` / `classify_exception`)、種別ごとのエラー文(`error_message`)、接続先とキーの解決(`resolve_connection`: `PAPER_API_URL`、既定 `http://localhost:8020`、と `PAPER_API_KEY`)。
- 共有しないもの: 実際の送信。MCP は `httpx.AsyncClient`(`academic_paper_mcp/server.py` の `make_client` と `_get`)、CLI は `httpx.Client`(`academic_paper_cli/__init__.py` の `fetch`)の薄い層を、それぞれ持つ。
- エラー文は #906 の方針を引き継ぐ: キー・応答本文・例外文を含めない。
- 設計上の方針は「#906 から切り出すとき、挙動を変えない」。切り出しは #995 で済んでいる。#906 のテストを回帰テストにする点の確認は、この文書では未実施(#995 側を参照)。

### 4.2 二つの口

- **MCP**(main にある・#906): `search_papers` / `get_paper` / `get_summary` / `list_papers` / `library_stats`。すべて読み取り専用。
- **CLI `paper-kb`**(main にある・#996): スクリプトとパイプから直接呼ぶ口。実装は `academic_paper_cli/` パッケージ。

```text
paper-kb search "クエリ" [--mode nugget|hybrid|vector|keyword] [--limit 5] [--paper-id N]
                         [--format json|text] [--max-chars N] [--profile NAME]
paper-kb paper ID | summary ID | stats
paper-kb list [--limit 20] [--offset 0] [--author A] [--category C] [--sort ingested_at|score]
```

- 接続先とキーは環境変数 `PAPER_API_URL` / `PAPER_API_KEY` のみ。キーを引数で受けない(プロセス一覧に出るため)。
- 標準出力は結果だけ、診断は標準エラー。既定は `--format json`。
- `--format text` は LLM に読ませる用: `search` は `[paper_id p.ページ] 本文` を 1 行 1 件で出す(他のコマンドは `key: value`)。`--max-chars N` は**行単位**で切り、先頭の 1 行は N を超えても残す(文の途中では切らない)。省いた行数は標準エラーに出る(`fit` と `main`。manual 5.2 と同じ)。
- 終了コード: 0 成功 / 2 引数不正 / 3 認証・権限 / 4 見つからない / 5 到達不能・タイムアウト / 1 その他(`EXIT_CODES`)。
- `[project.scripts]` に `paper-kb = "academic_paper_cli:main"` がある。`mcp` extra が無くても動く: `academic_paper_cli` は MCP SDK を import しない(4.4 の実測。`import academic_paper_cli` 後に `mcp` は `sys.modules` に無い)。
- インストールした `paper-kb` コマンドそのものは未実行。manual 5.2 の確認は、同じ入口の `python -m academic_paper_cli` で行っている。

### 4.3 認証

現状、読み取り専用のキーを作れない。MCP・CLI・評価はどれも GET しか呼ばないが、渡すキーは全権になる。

提案: `READ_API_KEY`(カンマ区切りで複数可)を足し、`resolve_scopes` で `{READ}` だけを返す(Issue は受け箱 #892 に追記済み。実装は #909 が draft で、`.env.example` に `READ_API_KEY=` を足すのを待っている)。
- クライアントごとにキーを分ける。漏れたものだけ失効できる。
- read キーでは書き込み系が 403、ingest キーでは read が 403、のままであることをテストで固定する。
- キーは環境変数で渡し、設定ファイルやリポジトリに実値を置かない。
- それまでは「渡すキーは全権」と明記し、信頼できるマシンの Claude Code / Codex だけに限る。この注意は manual 5.1 に書いてある。

### 4.4 言語

Python のまま。本体・収集スクリプト・既存クライアントと依存を共有できる。実測(2026-12-08、Python 3.12.16、`mcp` 入りの venv。各コマンドを `subprocess` で 7 回実行した中央値):

| 計測 | 中央値 |
|---|---|
| `python -c pass`(基準) | 0.012 秒 |
| `python -m academic_paper_cli --help`(CLI の起動) | 0.103 秒 |
| `python -c "import mcp.server.mcpserver"`(MCP SDK の import) | 0.818 秒 |
| `python -c "import academic_paper_mcp.server"` | 0.830 秒 |

CLI の起動は SDK の import の約 8 分の 1。CLI は MCP SDK を読み込まない。「律速は embedding と LLM の外部呼び出しで、言語ではない」は、設計上の見立てで未測定。単一バイナリでの配布や、Python の無い環境での CLI が要望として出たら再検討する。

## 5. ターゲット

### 5.1 プロファイル

`--profile NAME`(無ければ環境変数 `PAPER_PROFILE`)で選ぶ、数行の既定値の束。環境変数は**プロファイルを選ぶだけ**で、`mode` や `limit` を上書きする環境変数は無い。優先順位は **引数 > プロファイル(`--profile`、無ければ `PAPER_PROFILE` が選ぶ) > 土台の既定**(`resolve_settings`。manual 5.2 と同じ)。プロファイルが持てるキーは `mode`・`limit`・`format`・`max_chars` の 4 つだけ。

利用者の上書きは、リポジトリの外の `profiles.toml`(#997)。場所は `XDG_CONFIG_HOME`(絶対パスのとき)が優先で、無ければ既定の `~/.config/paper-kb/profiles.toml`(`profiles_path`)。プロファイルを選んだときだけ読み、同梱の表に対してキー単位で上書きする。未知のキー・不正な値は終了コード 2。

同梱は、実際に差が出る 2 つだけにする。

| プロファイル | 使う相手 | 既定の方向(`PROFILES`) |
|---|---|---|
| `agent` | エージェント(Claude・Codex・Copilot)向けの既定。いま効くのは CLI の `--profile agent` だけ。MCP への適用は未実装の提案 | `mode=nugget`、`limit=5`、`format=json`(この 3 キーだけ) |
| `pipe` | パイプ先の短い入力予算(ローカル LLM・スクリプト) | `mode=nugget`、`limit=3`、`format=text`、`max_chars=3000` |

MCP にプロファイルを効かせる(ツールの既定値や説明文を変える)のは、測って差が出てから決める提案で、`academic_paper_mcp/server.py` には無い。

クライアントごとの差(Codex 向けだけ `limit` を変える等)が測って出たときに、プロファイルを足す。上書きの仕組みは #997 で入っているが、同梱の数は増やさない。

### 5.2 クライアント別の接続

接続手順の実物は `docs/manual.md` の 5 章。ここは設計上の整理で、確認の状況は manual と同じ。

| クライアント | 経路 | 登録 | 状態 |
|---|---|---|---|
| Claude Code | MCP(stdio) | `claude mcp add academic-papers -e PAPER_API_URL=… -e PAPER_API_KEY=… -- <python> -m academic_paper_mcp` | 書式はヘルプで確認済み。登録と実接続は未実施 |
| Codex | MCP(stdio) | `codex mcp add academic-papers --env PAPER_API_URL=… --env PAPER_API_KEY=… -- <python> -m academic_paper_mcp` | `codex mcp add` の書式はヘルプで確認済み(stdio と `--url` の両方に対応)。設定ファイルの `[mcp_servers.…]` に書く形は未確認。登録と実接続は未実施 |
| Copilot | MCP(stdio) | **未確認**。この環境の `copilot` は VS Code 同梱の入口だけで CLI 本体が無い。VS Code 側の MCP 設定の書式も未確認 | `NEEDS_CONFIRMATION`(manual 5.5 も同じ) |
| ローカル LLM | **CLI のパイプ**(MCP は使わない) | `paper-kb search "…" --profile pipe \| <ローカル LLM の CLI>` | `paper-kb` の出力までは確認済み(manual 5.2)。LLM の CLI との接続は未検証 |
| スクリプト | CLI または Python import | `paper-kb … --format json \| jq …` / `from academic_paper_client import …` | CLI は main にある。`jq` や import からの実利用は未確認 |

ローカル LLM を MCP にしない理由:
1. 運用方針(非公開)が、入口を CLI に限っている。
2. 小型の台は入力予算が数千字しかなく、検索結果を**呼び出し側で絞って渡す**ほうが合う。`nugget` モードと `max_chars` はそのため。
3. 論文本文は外部テキストで、小型モデルは文中の指示に従いやすいのではないか、という仮説がある(出典はこのリポから確認できず、**未確認の仮説**)。仮説の真偽によらず、パイプなら LLM に書き込み・実行のツールを渡さずに済み、「外部テキストを読むジョブに書き込みを持たせない」を構造で満たせる。
4. 論文 RAG は「測っていない用途」なので、採用欄に入れる前に第 6 章の測定で数字を取る。

### 5.3 スコアのターゲット成分(関心トピック)

土台の `score`(鮮度+カテゴリ、現行式のまま)とは別に、関心トピックとの類似度 `topic_score` を**別の値として**持つ。最終順位は `base_weight * score + topic_weight * topic_score` で、重みはターゲット側の設定。

**どこで計算するか(未決。選択肢と制約)**:

| 案 | 内容 | 利点 | 制約 |
|---|---|---|---|
| A | サーバーで計算し保存(新エンドポイントかジョブ) | `sort=topic` が全クライアントで使える | 公開リポのサーバーに、非公開のトピック定義を渡す経路が要る(マウントしたファイル等)。DB の列追加を伴う |
| B | 評価ハーネス内でオフラインに計算(保存しない) | 本体を変えずに、現行式との比較ができる | 運用では使えない。比較のためだけ |
| C | CLI / MCP の側で再ランク(検索結果を取得後に並べ替え) | サーバー無改造 | 一覧全体の `sort` には使えず、検索結果の並べ替えに限られる |

推奨: **まず B** で、現行式より良いかを第 6 章のラベルで測る。良いと分かってから A か C を選ぶ。測る前にスキーマを変えない。

## 6. 測定

### 6.1 「PR 時に測るもの」と「毎日測るもの」を分ける

固定した評価セットで、鮮度を除いた決定的なスコアを測ると、コードかデータが変わらない限り毎日同じ値になる。それは日次の指標ではなく、PR ごとの回帰テストである。

| | PR 時(CI。コード・設定・評価セットが変わったとき) | 毎日(定時ジョブ) |
|---|---|---|
| 土台 | 固定セットでの検索 recall@k・MRR、スコアの順位の質。差が出たら PR を止める | コーパスが増えた後の検索 recall@k(新着が混ざっても正解が埋もれないか)。API・embedding・Qdrant の疎通 |
| ターゲット | トピック・重み・プロファイルを変えた PR での、順位の質の差 | 直近の新着から少数ずつ付けたラベルに対する、上位の〇の割合 |
| 運用の健全性 | — | スコアの古さ(下記)、`/stats` の件数の急変、評価ジョブ自身の成否 |

**スコアの古さの検出**(API を変えずにできる): `GET /papers?sort=score` の上位数十件について、保存されたスコアと、今日の日付で現行式から再計算した値の差を見る。鮮度は毎日下がるので、`score-all` が止まると差が開く。

日次ジョブは、数日分を実測して揺れの幅を見てから通知の閾値を決める。API に届かない日は「測れなかった」と記録し、指標を 0 にしない。

### 6.2 評価セット

- 置き場: ラベル(関心トピックの〇×)・評価クエリ・トピック定義は個人の関心を表すので**公開リポに置かない**(ops リポ)。このリポには、スキーマと合成データの例だけを置く(`eval/schema.md`、`eval/example.jsonl`)。
- **論文の鍵**: `ref` = `arxiv_id`(あれば)、無ければ `sha1(source | title | published_date)` の先頭 12 桁。公開済みの `docs/papers.json`(#904 で再生成後。2026-12-08 に `python3 -I` で数えた)は、`papers` 配列 351 行中 49 行(OpenAlex 47・arXiv 1・Semantic Scholar 1)が `arxiv_id` を持たない。さらに、同じ `source`・`title`・`published_date` の行が複数ある(2 グループ・計 13 行 = 2 論文。2 行と 11 行。11 行のほうは `categories` の並びが 7 通りある)ため、`ref` が同じ行は 1 件に畳んで抽出する。`published_date` のキーが無い行もある(件数は未集計。鍵の組み立ての前に確認が要る)。重複の原因は未調査(受け箱に追記)。実行時に `ref` から DB の `paper_id` へ引く方法(`/papers` の一覧との突き合わせ)は未確認。
- **分割**: dev(調整用)と test(最終確認用)に分け、test は改修中に見ない。
- **コーパスの扱い**: ラベル付き論文は固定した部分集合として扱う。新着の取り込みで順位が動くだけで指標が変わらないようにするため。

### 6.3 指標と、その限界

- **スコアの質**は、層化標本(スコア帯ごと)に付けたラベルに対して、**AUC(〇が×より上に来る確率)またはペア正解率**で測る。層化標本の中の precision@10 は、システムの上位 10 件の適合率ではないので使わない。
- **上位 k 件の質**は、方式ごと(現行式・新方式)の実際の上位 k 件を**合わせた集合(プール)**にラベルを付けて、precision@k と nDCG@k を出す。
- **検索**は、評価クエリごとに正解の論文を決め、recall@k と MRR。
- **限界**: dev 20 件・test 20 件のラベルでは、AUC の標準誤差が概算で 0.08〜0.09 ある。差が 0.1 未満の改善は、測れたと言わない。ラベルを増やすか、プール方式で上位に絞って付けるかで精度を上げる。

### 6.4 「精度部分」の範囲(指示待ち)

「精度部分は」というメッセージが途中で切れており、続きを受け取っていない。上は、**関連度スコアの内容精度**と**検索の精度**を測る、と解釈して書いた。違うもの(要約の品質、抽出の精度など)を指していたら、この章を書き直す。

## 7. 実装の順序(1 PR = 1 目的)

| # | 内容 | 前提 | 進捗(2026-12-08) |
|---|---|---|---|
| P0 | MCP サーバー(#906)。README の「読み取り専用キー」の記述を訂正(済み) | — | 済み(#906) |
| P1 | `academic_paper_client` を抽出し、MCP を載せ替える(挙動は不変) | P0 | 済み(#995) |
| P2 | `paper-kb` CLI(`--format text`・終了コード)とプロファイル | P1 | 済み(#996。プロファイルの上書きは #997) |
| P3 | `READ_API_KEY`(読み取り専用キー)とスコープのテスト | — | #909(draft)。`.env.example` に `READ_API_KEY=` の追記待ち |
| P4 | 評価ハーネス `eval_ranking.py` と評価セットのスキーマ(ラベルは非公開)。PR 時の回帰テストとして動かす | P1、ラベル | 未着手 |
| P5 | `topic_score` を案 B で測り、現行式と比べて採否を決める | P4 | 未着手 |
| P6 | ops リポの日次ジョブ(新着ラベル・運用の健全性)。数日分の実測から閾値を決める | P4 | 未着手 |
| P7 | クライアント別の接続手順(`docs/manual.md`)。Copilot の書式は導入して確認してから | P2、P3 | 済み(#998)。P3 より先に出した(全権キーの注意は manual 5.1)。Copilot は `NEEDS_CONFIRMATION` のまま(manual 5.5) |

決着済み: `paper-kb` の置き場は、`scripts/` ではなく `academic_paper_cli/` パッケージ(`[project.scripts] paper-kb = "academic_paper_cli:main"`、#996)。

## 8. 未決・要確認

- **「精度部分は」の続き**(6.4)。
- **Copilot の MCP 設定の置き場と書式**(CLI 本体の導入が先)。
- **Codex の設定ファイル(`[mcp_servers.…]`)に書く形**(5.2)。
- **関心トピックの定義と、〇×を付ける論文**(人が付ける)。dev/test 各 20 件で始める。
- `ref` から `paper_id` への引き方(6.2)。
- `topic_score` の置き場(5.3 の A / B / C)。B の結果を見てから決める。
- MCP へのプロファイル適用をやるかどうか(5.1)。
- ops リポの実行環境から API に届くか。
