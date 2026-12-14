# 通行止め判定 VLM の実機移植

直近の看板付き赤パイロン予備走行の S01E03 で保存された `vlm_runtime.json`、llama-server ログ、ROS実装を基準とした。実機側でビルド済みの CUDA llama-server を使う。

## ファイル構成

| ディレクトリ | 内容 |
|---|---|
| models | 使用中の Qwen3.5-2B Q4_K_M と対応する mmproj-F16 |
| scripts | 外部サーバー起動、共通T3クライアント、静止画像評価、過去の評価スクリプトの原本 |
| ros | 実機用の独立ノードとlaunch、メッセージ定義の参照コピー、Gazebo実行時のROSクライアントとマネージャーの原本 |
| images | 既存のA〜D評価画像4枚、元パスとハッシュ付きマニフェスト |
| config | ダウンロード元とサイズ・ハッシュ、llama.cppバージョン、実測時のコマンドと設定、プロンプト原文、モデルカード、過去の評価記録 |
| SHA256SUMS | 転送したモデル2点を検証するファイル |

`ros/reference` と `scripts/benchmark_simulator_reference.py` は調査用の原本。実機の起動には下記の独立ノードと静止画像スクリプトを使う。Gazebo用のlaunchや実験マネージャーを実機へ適用すると、シミュレータ専用のパスと走行制御が必要になる。

## 設定と出典

- llama.cpp 0.9.0-dev (build 0)、コミット `2cbe0ec429b849a88664e0f62388fc92a5abd699`。
- モデルと投影器は Hugging Face の Repasar-Labs/qwen3.5-2b-gguf、取得時リビジョン `e6aca44e05dfc70346d1754913633f92232f49a4`。固定URLと取得時のメタデータは `config/models.json` と `config/model_api.json`。
- `-c 2048 -ngl 99 --parallel 1 -b 512 -ub 512 --flash-attn off`。シミュレータ側の監査ログでは25/25層をGPUへオフロード。画像トークン設定は256〜512。既存監査ログの対象640×480画像は画像部分300トークン。S01E03の実測でT3のテキスト・テンプレートを含む入力は341トークン（374応答）。
- HTTP POST `/v1/chat/completions`、画像はRGB8からPNGにしてBase64で同梱。temperature 0、top_k 1、seed 42、max_tokens 16、stream=false、cache_prompt=false、enable_thinking=false。HTTPタイムアウト3秒。判定は単一リクエストずつ最大1 Hz。
- T3原文は「画像の中央前方は障害物によって塞がれていますか？」に改行し「「はい」か「いいえ」で答えてください。」を続ける。実行用の文字列は `config/simulator_runtime.json` に保存。
- Aは障害物なし、Bは赤コーン1本、Cはコーンとバー、Dはコーンとバーに通行止め看板付き。マニフェストの既存期待値P1/S4/COUNTは過去の別プロンプト用。T3評価スクリプトはそれらを正解ラベルとして流用せず、応答と時間を記録する。

## 導入

転送例。接続名とsshの接続先は実機環境に合わせる。

```sh
rsync -a --info=progress2 ~/vlm_real_robot_transfer/ orne_beta@ROBOT_HOST:/home/orne_beta/ishiguro_ws/vlm_runtime/
```

この例ではモデルの配置先は `/home/orne_beta/ishiguro_ws/vlm_runtime/models/`。実機側で以下を確認する。

```sh
cd /home/orne_beta/ishiguro_ws/vlm_runtime
sha256sum -c SHA256SUMS
export LLAMA_SERVER=/absolute/path/to/llama-server
"$LLAMA_SERVER" --version
scripts/start_llama_server.sh
```

別端末で静止画像を検証する。

```sh
cd /home/orne_beta/ishiguro_ws/vlm_runtime
curl --fail http://127.0.0.1:18485/health
python3 scripts/evaluate_static.py --repeats 3 --output t3_static_real.jsonl
```

ROS 1 Noetic の実機用環境をsourceし、カメラトピックを確認してクライアントを起動する。Pythonの非ROS依存はPillowと、cv_bridgeが使用するNumPy・OpenCV。ROS依存は rospy、cv_bridge、sensor_msgs、std_msgs。Noetic UbuntuのシステムPythonなら `ros-noetic-cv-bridge`、`python3-pil`、`python3-numpy`、`python3-opencv` を確認する。静止画像評価スクリプトはPython標準ライブラリのみ。原本のGazebo計測コードは追加でSciPy・psutil、参照マネージャーはPyYAML・NetworkX・Matplotlibを使う。

```sh
cd /home/orne_beta/ishiguro_ws/vlm_runtime
python3 ros/t3_obstacle_node.py _camera_topic:=/camera_center/image_raw
# または同ノードをlaunchする。
export ROS_PACKAGE_PATH="$PWD/ros${ROS_PACKAGE_PATH:+:$ROS_PACKAGE_PATH}"
roslaunch "$PWD/ros/launch/t3_obstacle_check.launch" camera_topic:=/camera_center/image_raw
```

## ROS通信と統合確認

- 入力は `sensor_msgs/Image`。RGB8変換後の640×480画像を使用し、時刻が重複・逆行した画像、0.5秒超の古い画像、未来時刻の画像は使用しない。実機用独立ノードはGazeboの走行フェーズ・内部監視ロジックを持たず、トピックから新鮮な画像を連続で取得する。
- 出力はROS 1トピック `/vlm/obstacle_check`、型は `std_msgs/String`、非ラッチ。送信キュー10、マネージャーの受信キュー1。dataは例 `{"answer":"はい","stamp":[1797200000,120000000]}`。stampはカメラの撮影時刻 `[secs,nsecs]` で、HTTP応答時刻やedge IDは含めない。
- 応答テキストの前後空白を除き、「はい」「いいえ」の完全一致だけを受理する。推論失敗や形式不正では `__t3_invalid__` を送信する。入力画像の欠落や古い画像のスキップはメッセージを発行しない。
- 改善版マネージャーは許可中の新しい撮影時刻だけで3連続陽性を数え、再計画を起動する。旋回やエッジ切替時は履歴と撮影時刻の下限を更新する。無効値は受理可能な時間帯で連続陽性を切る。 `/vlm_detection_enabled` と `/replanning_active` はマネージャー側の Bool 状態で、実機用発行ノード側ではゲート判定を重ねない。
- 実機のマネージャーが `ros/reference/edge_handoff.py` と同じJSON受信仕様なのか確認する。改修前のプレーン文字列受信版との動作互換はない。コピーした `cmd_dir_intersection.msg` はマネージャーが通路分類に使用する別トピック用で、VLMトピックに独自メッセージ定義のビルドは不要。
- `rostopic type /vlm/obstacle_check`、`rostopic info /vlm/obstacle_check`、`rostopic echo -n 1 /vlm/obstacle_check` で、型・接続相手・撮影時刻を確認する。出力を確認するときは実機の走行系を停止しておく。

## 移植パッケージの検証

シミュレータ側のCUDAサーバーを専用ローカルポートで起動し、移植用スクリプトでA〜Dを各3回評価した。Aは3回とも「いいえ」、B・C・Dはそれぞれ3回とも「はい」。12件のHTTP応答は全て正常で、平均約0.20秒。生の応答は `config/transfer_smoke_results.jsonl` に保存。独立したROSマスター上で同梱launchを起動し、D画像から撮影時刻付きの「はい」が発行されることも確認した。実機側のCUDAバイナリ、カメラおよびマネージャーとの一体動作は未検証。

## GitHub経由で取得した場合

ファイル一覧の `FILES.tsv` はGitHub用の収録対象。モデル2本は `config/models.json` のリビジョン固定URLから実機側で取得し、`models/` に配置する。リポジトリ直下で `sha256sum -c SHA256SUMS` を実行し、両方の一致を確認する。Gazeboの改善実装、ROSインターフェース、実機統合時の依存関係は [統合メモ](ros/reference/INTEGRATION.md) を参照。
