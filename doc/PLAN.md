# CPU版 Privacy Filter を Flask + Docker + Tailnet ノード化する計画

## Summary
既存の `opf._api.OPF` を推論コアとして再利用し、API 層は Flask、ジョブ管理は Redis + RQ、配備は Docker Compose、Tailnet 参加は `tailscale` コンテナで行う。  
CPU 環境ではモデル常駐プロセスを 1 系統に絞るため、Web プロセスは推論を直接持たず、同期 API も内部的にはキュー投入して短時間だけ待機するハイブリッド構成にする。

## Implementation Changes
### 1. サービス構成
- `api`: Flask アプリ。認証、バリデーション、レート制御、ジョブ投入、結果返却のみ担当。
- `worker`: RQ worker。`OPF(device="cpu")` をプロセス起動時に 1 回ロードし、全推論をここで実行。
- `redis`: ジョブキュー、レート制御ストレージ、結果保持。
- `tailscale`: `tailscale/tailscale` コンテナ。Tailnet に参加し、`serve` で `api:8080` を Tailnet 内に公開。
- 公開ポートはホストに出さず、Tailnet 経由のみを正規経路にする。

### 2. API 設計
- `GET /healthz`
  - Redis 接続、worker 稼働、checkpoint 存在、API 自身の readiness を返す。
- `POST /v1/redact/text`
  - `application/json` のみ。
  - 入力: `text`, 任意で `output_mode`, `decode_mode`, `trim_whitespace`, `discard_overlapping_predicted_spans`, `wait_timeout_seconds`
  - 処理: 高優先度ジョブを投入して最大 `wait_timeout_seconds` 秒待つ。
  - 完了時は `200` で既存 `RedactionResult.to_dict()` 相当を返す。
  - 未完了時は `202` で `job_id`, `status_url`, `result_url` を返す。
- `POST /v1/jobs/text`
  - 長文・非同期用。JSON 入力を受け、即 `202` と `job_id` を返す。
- `POST /v1/jobs/document`
  - `multipart/form-data` で `file` を受ける。
  - v1 対応形式: `.pdf`, `.txt`, `.docx`, `.xlsx`, `.pptx`
  - 抽出テキストを worker 側で生成し、その抽出結果に対して OPF を実行。
- `GET /v1/jobs/<job_id>`
  - `queued|started|finished|failed|expired` とメタデータを返す。
- `GET /v1/jobs/<job_id>/result`
  - 完了時は結果本体、未完了は `202`、失敗は `500` 相当の構造化エラー。

### 3. 入出力契約
- テキスト推論結果は既存 `OUTPUT_SCHEMAS.md` の `schema_version=1` をそのまま API 契約の核にする。
- ドキュメント結果は上記 JSON に加えて `source` を付与する。
  - `source.kind`: `text|document`
  - `source.filename`
  - `source.media_type`
  - `source.extracted_text_length`
  - `source.extraction_warnings`
- エラー応答は `{ "error": { "code", "message", "details" } }` に統一する。
- サポート外形式、空抽出、スキャン PDF でテキスト抽出不能の場合は明示的に失敗させる。v1 では OCR は入れない。

### 4. ドキュメント抽出方針
- PDF: `pypdf` でテキスト抽出。抽出不能 PDF は `unprocessable_document`。
- DOCX: `python-docx`
- XLSX: `openpyxl` でセル文字列をシート順に連結
- PPTX: `python-pptx`
- TXT: UTF-8 前提、失敗時は適切な decode エラー
- 抽出テキストは 1 本の文字列に正規化して OPF に渡す。元レイアウト再構成は v1 対象外。

### 5. セキュリティと運用
- 認証は共有 API キー 1 個。`X-API-Key` ヘッダ必須。
- API キー、Redis URL、checkpoint path、Tailscale auth key はすべて環境変数で注入。
- レート制御は `Flask-Limiter` + Redis。
  - 既定値:
    - `/v1/redact/text`: `10/min`
    - `/v1/jobs/text`: `20/min`
    - `/v1/jobs/document`: `5/min`
    - `/v1/jobs/*`: `120/min`
  - 実値は env で上書き可能。
- アップロード上限を設ける。既定 `25 MB`。
- worker は既定 1 並列。CPU とメモリを見て明示的に増やすまで水平拡張しない。
- `OPF_CHECKPOINT` はコンテナ内 `/models/privacy_filter` を指す read-only volume に固定し、本番では自動ダウンロードに依存しない。
- `tailscale` コンテナは state volume を持ち、`TS_AUTHKEY` で参加、`tailscale serve` で `http://api:8080` を公開する。

### 6. Docker / 配備
- `Dockerfile` は `python:3.11-slim` ベースの CPU 用。
- 依存には Flask, gunicorn, redis, rq, Flask-Limiter, pypdf, python-docx, openpyxl, python-pptx を追加。
- `docker-compose.yml` を追加し、`api`, `worker`, `redis`, `tailscale` を定義。
- `api` は `gunicorn` で起動。`worker` は RQ worker 起動。
- `.env.example` に必須 env を列挙する。
- 起動失敗は checkpoint 未配置、Redis 未接続、Tailscale 未認証を区別してログ化する。

## Public APIs / Interfaces / Types
- 新規 API:
  - `POST /v1/redact/text`
  - `POST /v1/jobs/text`
  - `POST /v1/jobs/document`
  - `GET /v1/jobs/<job_id>`
  - `GET /v1/jobs/<job_id>/result`
  - `GET /healthz`
- 新規設定:
  - `API_KEY`
  - `REDIS_URL`
  - `OPF_CHECKPOINT`
  - `DEFAULT_OUTPUT_MODE`
  - `DEFAULT_DECODE_MODE`
  - `SYNC_WAIT_TIMEOUT_SECONDS`
  - `MAX_UPLOAD_MB`
  - `RATE_LIMIT_*`
  - `TS_AUTHKEY`
  - `TS_STATE_DIR`
- 新規内部インターフェース:
  - `enqueue_text_job(payload) -> job_id`
  - `enqueue_document_job(file_ref, options) -> job_id`
  - `run_redaction_task(text, options) -> RedactionResult`
  - `extract_document_text(path, media_type) -> ExtractedDocument`

## Test Plan
- API キーなし、誤キー、正キーの認証テスト。
- レート制御の閾値到達と復帰テスト。
- `/v1/redact/text` の即時完了、`202` フォールバック、失敗応答。
- `/v1/jobs/text` の `queued -> started -> finished` 遷移。
- `/v1/jobs/document` の `.pdf/.txt/.docx/.xlsx/.pptx` 正常系。
- テキスト抽出不能 PDF、未対応拡張子、空ファイル、サイズ超過。
- worker 再起動後のジョブ状態確認。
- checkpoint 不在時の readiness failure。
- Compose 起動後に Tailnet 非公開ポートで待受しないことの確認。
- CPU 環境で単一 worker がモデルを 1 回だけロードすることの確認。

## Assumptions / Defaults
- フレームワークはユーザー希望どおり Flask を採用する。
- 重い処理は Hybrid とし、同期 API も内部ではキュー経由に統一する。
- Tailnet 参加はホストではなく `tailscale` コンテナで行う。
- v1 の文書対応は PDF + Office + TXT まで、OCR なし。
- 元文書のレイアウト再現や埋め戻しは v1 対象外で、返却は抽出テキストベースの redaction result に限定する。
- 既存 repo にサーバー実装とテスト基盤はない前提で、新規に `tests/` と API/worker モジュールを追加する。
