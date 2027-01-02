# 分析: academic-paper-system

- 更新日: 2026-12-27
- 対象: `ae2db3f`
- 結論: テストは 1471 件が通り、取り込みの後始末も丁寧。一番の弱点は、ベクトルを失うと作り直す手段が無く、本物の Qdrant とつないだ検査も無いこと。

このファイルは、改修の前に読む指針と問題点の一覧です。数字の推移は [metrics.csv](metrics.csv)、リポの概要と現状は [README](../README.md) にあります。実機は見ていません。書いてあるのは、リポの中身と GitHub の記録から言えることだけです。

## 指針

- 取り込みの状態(`pending`・`indexed`・`failed`)と、失敗したときの後始末は `academic_paper/services/ingest_service.py` に集める。`academic_paper/routers/` は、入力の受け取りと例外の変換だけにする。
- `uvicorn` の `--workers` やコンテナの数を増やさない。ジョブの正本がプロセス内のメモリにあり、別のプロセスからは見えない(`docs/adr/20261127-02-single-process-job-store.md`)。
- `academic_paper/vector_store.py` の `make_qdrant_id` と、`EMBEDDING_DIM` の既定 768 を単独で変えない。変えるのは、ベクトルを作り直す手段(R1)ができてから、移行の手順とセットにする。
- 設定を足すときは、`academic_paper/config.py`・`.env.example`・`docs/spec/configuration.md` を同じ PR で直す。テストが漏れを見つけるのは `.env.example` だけ(R6)。
- 検索のモード・並び順・件数の範囲は `academic_paper_client/__init__.py` の定数を使う。CLI と MCP の側に同じ値を書き足さない。MCP と CLI には読み取りだけを置く。
- `pyproject.toml` の依存を変えたら `scripts/update-lock.sh` で lock を作り直す。lock を手で直さない。ruff の版は `pyproject.toml`・`ci.yml`・`.pre-commit-config.yaml` の 3 か所を同時に変える。
- `docs/` は公開される前提で扱う。評価用のラベルや実際の検索語は置かず、合成データだけにする(`docs/design-clients.md` の 6.2)。

## 観点別の評価

| 観点 | 評価 | 根拠 |
|---|---|---|
| 目的と構成 | 良い | 論文 PDF の取り込み・検索・要約に絞られている。ルーターとサービスが分かれ、一番大きい `academic_paper/db.py` でも 683 行。制約は `docs/design.md` の「主要な制約」にまとまっている |
| 正しさとテスト | 注意 | main の CI で 1471 件成功、カバレッジ 98.20%(2026-12-20 の実行ログ)。ただし Qdrant のテストはモックで、本物とつなぐ検査が無い(R2)。検索の質を測るテストも無い(R5) |
| 運用と監視 | 注意 | `/health`・`/stats`・`/metrics` があり、起動時に中断した取り込みを片付ける。弱いのは、ベクトルを失ったときの戻し方(R1)と、止めるときの待ち時間(R3) |
| 進み方 | 注意 | 直近 7 日のマージは 3 本、作成からマージまでの中央値は 0.5 時間。open の Issue は 8 件で、うち 3 件は `needs-human`。依存更新の PR が 12-19 から残っている(R4) |
| 文書 | 注意 | 設計・仕様・手順・ADR がそろい、手順には「確認済み」「未検証」の印がある。一方、同じ表が `CLAUDE.md` と `docs/spec/` の両方にあり、ずれが出ている(R6)。古い写し(R7)と Draft のままの ADR(R8)も残る |

補足: 本番でどう動かしているか、GitHub Pages の設定、必須チェックの設定は未確認。

## 改善点

### R1 SQLite のチャンクからベクトルを作り直すコマンドを足す

- 優先: 高
- 観点: 運用と監視
- 状態: 未着手
- 根拠: Qdrant のデータを失うか、埋め込みモデルを変えると、ベクトルの作り直しが要る。`docs/design.md` の「主要な制約」もそう書くが、手順もコマンドも無い(`reindex`・`再索引` の検索で 0 件)。元の PDF は取り込み後に消える(`ingest_service.py:496`)。同じ PDF を送り直しても、`indexed` の論文は重複として断られる(同 113〜114 行)。コレクションが無いときの検索は、エラーではなく空の結果と警告ログになる(`search_service.py:46-60`)ので、気づきにくい
- 直し方: `chunks` の本文・ページ・`qdrant_id` と `papers` のファイル名を読み、embedding-svc でベクトルにして Qdrant に入れるコマンドを Rust で書く。SQLite は読むだけにする。途中で止まっても、同じ ID で上書きするので打ち直せる。使い方と、`/stats` の `chunks` と `qdrant_points` を比べる確かめ方を `docs/manual.md` に書く
- 完了条件: 空の Qdrant に対して打つと `chunks` と `qdrant_points` が同じ数になり、2 回打っても数が変わらないことを確かめるテストが通る
- Issue: なし

### R2 本物の Qdrant とつなぐテストを CI に足す

- 優先: 高
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `tests/test_vector_store.py` は `QdrantClient` をモックに置き換えている。`ci.yml` のスモークテストは Qdrant を立てず、`/health` が 503 でも合格にする(101〜107 行)。`docs/manual.md` でも、取り込みの成功と `keyword` 以外の検索は「未検証」。この状態で、Qdrant の版は v1.20.3 から v1.20.4 に上がった(`f003399`)。版の組み合わせで壊れても、マージ前に分からない
- 直し方: `ci.yml` に、`docker-compose.yml` と同じイメージの Qdrant を立てるジョブを足す。埋め込みは、決まった値を返す偽のサーバーで代える。取り込み、`vector` と `hybrid` の検索、論文単位のベクトルの削除を順に通す
- 完了条件: PR の実行ログに、このジョブの成功が出る。検索の呼び出しをわざと壊した PR で赤になる
- Issue: なし

### R3 コンテナを止めるときの待ち時間を、アプリの待ち時間に合わせる

- 優先: 中
- 観点: 運用と監視
- 状態: 未着手
- 根拠: サーバーは止まるとき、動いている取り込みを最大 30 秒待つ(`academic_paper/server.py:45`)。`docker-compose.yml` には `stop_grace_period` が無い。Docker の既定は 10 秒(一般知識。実機では未確認)なので、待ち終わる前に強制終了されうる。止められた取り込みは次の起動で `failed` になり、PDF を送り直すことになる
- 直し方: `docker-compose.yml` の `paper-rag` に `stop_grace_period: 45s` を足す。30 秒より長くする理由を 1 行のコメントで残す
- 完了条件: `stop_grace_period` が `INGEST_SHUTDOWN_TIMEOUT_S` より長いことを確かめるテストが `tests/` にあり、PR で通る
- Issue: なし

### R4 依存更新の PR でも License Check を走らせ、止まっている #1094 を片付ける

- 優先: 中
- 観点: 進み方
- 状態: 未着手
- 根拠: `lock-update.yml` は毎週、依存の版をまとめて上げる PR を作る。ワークフローの標準トークンで作るので、PR をきっかけにした検査は承認待ちで止まる。代わりに起動しているのは `ci.yml` だけ(128 行)で、`license-check.yml` には手動で起動する口も無い。#1094 は 12-19 から open のまま
- 直し方: 起動の口と回帰テストを足す PR #1095 が open なので、main に追いつかせてマージする。続けて #1094 のブランチで検査を起動し、結果を見てマージするか閉じる
- 完了条件: #1094 のブランチに CI と License Check の成功した実行があり、#1094 が閉じている。次の週の依存更新では、手を出さずに両方が走る
- Issue: #829(対応の PR は #1095)

### R5 検索の質を測る小さな固定セットを作る

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `docs/adr/20261011-01-recorded-decision.md` は、`hybrid` の質を単独のモードと同じ評価セットで比べる必要があると書く。だが評価のコードは無く、`docs/design-clients.md` の P4 も「未着手」。このため、気になる点の良し悪しを決められない。たとえば `hybrid` は、全文検索とベクトル検索のどちらも返す件数と同じ数しか取らずに混ぜる(`search_service.py` の `_search_hybrid`)。全文検索は全部の語を含むものだけを返す(`db.py` の `escape_fts5_query`)ので、長い質問では 0 件になりやすいと推測するが、未確認
- 直し方: 合成の論文と質問を `eval/` に置き、正解が上位に入る割合(recall@k)と順位の指標(MRR)をモードごとに出すテストを足す。その数字で、混ぜる前に取る件数を増やすかを決める
- 完了条件: CI のログにモードごとの recall@k と MRR が出て、決めた値を下回ると赤になる。取る件数を変えるかどうかの結論が ADR に書いてある
- Issue: なし

### R6 設定と API の説明の正本を `docs/spec/` に決める

- 優先: 中
- 観点: 文書
- 状態: 未着手
- 根拠: `CLAUDE.md`(537 行)に API の一覧・環境変数・ディレクトリ構造の表があり、`docs/spec/api.md`・`docs/spec/configuration.md`・`docs/design.md` と重なる。`PDF_MAX_PAGES` は `CLAUDE.md:268` にはあるが、`docs/spec/configuration.md` には無く、49 行に「ページ数の上限は無い」と残っている。`academic_paper/config.py:146` の説明も同じく古い。設定の漏れを見るテストは `.env.example` だけが対象(`tests/test_config.py:171`)
- 直し方: `docs/spec/configuration.md` に `PDF_MAX_PAGES` を足し、古い説明 2 か所を直す。`tests/test_config.py` に、全部の設定が `docs/spec/configuration.md` にあるかを見るテストを足す(Python)。`CLAUDE.md` の重なる表はリンクに替える
- 完了条件: 新しいテストが通り、設定を 1 つ文書から消すと落ちる。`CLAUDE.md` に環境変数と API の表が無い
- Issue: なし

### R7 10 月で止まった論文一覧の写しを片付ける

- 優先: 低
- 観点: 文書
- 状態: 未着手
- 根拠: `docs/index.html`(4,943 行)と `docs/papers.json`(351 件)は、2026-10-11 時点の内容のまま。README は、週ごとの公開は別の運用リポに移り、ここの `docs/` には書き込まないとしている。見た人は、これが今の一覧だと受け取りうる。GitHub Pages が今もここを配っているかは未確認
- 直し方: 先に、公開ページの配信元を人が確かめる。使っていなければ 2 つとも消し、`tests/test_docs_published_json.py` の `papers.json` を前提にしたテストも直す。使っていれば、ページの先頭に更新が止まった日と新しい置き場を書く
- 完了条件: 2 ファイルが無いか、止まった日がページに出ている。テストが通る
- Issue: なし

### R8 Draft のままの ADR 3 本を、承認するか決める

- 優先: 低
- 観点: 文書
- 状態: 未着手
- 根拠: `docs/adr/` の 3 本は、どれも実装済みの設計を後から書いたもので、状態は Draft。見直しの期日(`review_by`)は、`20261011-01` が 2026-11-29 で過ぎていて、`20261127-01` と `20261127-02` は 2026-12-27。承認者や却下した案など、残った確認は `docs/adr/README.md` の「未確認事項」に並んでいる。今の決まりなのか案なのかが、読む人に分からない
- 直し方: 人が 3 本を読み、承認するなら Accepted と承認日を書く。記録が見つからない項目は「記録なし」と書いて一覧から外す。推定で経緯を足さない
- 完了条件: 3 本の状態が Accepted か Superseded になり、`docs/adr/README.md` の一覧と合っている。期日の過ぎた `review_by` が無い
- Issue: なし
