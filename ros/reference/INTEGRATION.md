# Gazebo実行版から採取した実装

看板付き赤パイロン予備走行 S01E03 の実行ソースを確認し、追加分をコピーした。パッケージ直下のVLMノードは単体で動作する。以下の参照コードでナビゲーション機能を統合する場合は、実機側の既存ROSパッケージ、トピック、制御経路およびモデル設定に合わせる。

| 機能 | 採取した実装 |
|---|---|
| VLM判定 | `../t3_obstacle_node.py` と `active_t3.py`。画像とT3を送信し、はい・いいえを正規化 |
| 3連続陽性・撮影時刻 | `edge_handoff.py` の `_production_vlm_cb`。許可中で、直前に受理した時刻より新しく未来時刻でない入力を使用 |
| 閉塞登録・停止・Uターン | `scenario_manager_codex.py` の `_replanning_sequence` と `_turn_around`。実走行オドメトリのyawを入力とし、退避用のグラフと以後の探索用グラフを区別 |
| 再計画とE2E走行再開 | 同マネージャーの `_replanning_sequence`、`scenario_parser_jsk_codex.py` の再読込、`cmd_dir_executor_goal_codex.cpp` のリセット、E2Eノードの `callback_replanning` |
| 旋回後のエッジ更新 | `edge_handoff.py` の `command_cb` の旋回コマンド処理。現行の実体は `/cmd_dir_intersection` の右左折からforwardへの遷移を完了として扱い、計画旋回方向が一致した場合に更新 |
| Uターン後の初回交差点 | `cmd_dir_executor_goal_codex.cpp` と `first_passage_gate.h`。分類ノードで再計画時に履歴を初期化し、撮影し直したフレームからの `/fresh_passage_type` を受け、妥当な最初の形状を評価し重複を抑制 |

エッジ更新は専用の旋回完了メッセージや30回のstraight_road連続認識を待つ仕様ではない。実行器に残る既定5回の分類確認は通常のシナリオ進行に関係する別処理。

## 統合に必要なもの

- `interfaces/` はROSインターフェースのコピー。既存の `scenario_navigation` と `scenario_navigation_msgs` に対応する。実機のcatkinビルドで `scenario_navigation/Scenario.h`、`scenario_navigation/PassageType.h`、`scenario_navigation_msgs/cmd_dir_intersection.h` を生成し、`cmd_dir_executor_goal_codex.cpp` を `first_passage_gate.h` とともに組み込む。
- 分類器とE2Eのモデル定義は `model_architectures/`、分類器キャッシュは `cached_frame_features_codex.py`。実機側の既存ROSパッケージと学習済みチェックポイント、PyTorch・torchvision・scikit-image・cv_bridge・tfが必要。パーサはMeCabとjsk_rviz_pluginsのOverlayTextを参照する。
- 参照コードにはGazebo環境側の絶対パスが含まれる。マネージャーに実機の `~map_file`、`~start_edge`、`~target_node`、`~output_file` を与え、パーサに同じシナリオファイルを指定する。モデル定義のimportパス、モデル重み、カメラとオドメトリ、速度指令の中継と安全監視は実機側に合わせる。シミュレータのマップとシナリオ設定はconfig内に参照用として保存した。
- Gazebo用launchは出典確認用。統合版の実機ビルドや走行は今回のローカル準備には含まれない。まず単体のT3ノードで画像から時刻付き判定が出ることを確認し、実機用の既存の安全監視の下で統合する。
