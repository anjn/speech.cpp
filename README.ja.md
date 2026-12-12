<p align="center"><img src="docs/images/banner.png" alt="speech.cpp" width="768"></p>

<p align="center">
  音声対話のための音声合成、音声認識、発話区間検出、話者分離を、ggml の上で C++ で動かします
</p>

<p align="center">
  <a href="#インストール">インストール</a> ·
  <a href="#クイックスタート">クイックスタート</a> ·
  <a href="#モデル">モデル</a> ·
  <a href="#ドキュメント">ドキュメント</a> ·
  <a href="docs/c-api.md">C API</a>
</p>

<p align="center">
  <a href="README.md">English</a> · 日本語
</p>

<p align="center">
  <a href="https://github.com/nyosegawa/speech.cpp/actions/workflows/build.yml"><img src="https://img.shields.io/github/actions/workflow/status/nyosegawa/speech.cpp/build.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/nyosegawa/speech.cpp/releases/latest"><img src="https://img.shields.io/github/v/release/nyosegawa/speech.cpp?style=flat-square" alt="最新のリリース"></a>
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%C2%B7%20Metal-lightgrey?style=flat-square" alt="Apple Silicon の macOS で Metal を使う">
  <img src="https://img.shields.io/badge/Windows-x64%20%C2%B7%20Vulkan-lightgrey?style=flat-square" alt="x64 の Windows で Vulkan を使う">
  <img src="https://img.shields.io/badge/Linux-x64%20%C2%B7%20Vulkan%20or%20CPU-lightgrey?style=flat-square" alt="x64 の Linux で Vulkan か CPU を使う">
  <img src="https://img.shields.io/badge/Browser-WebAssembly-lightgrey?style=flat-square" alt="ブラウザで WebAssembly として動く">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="MIT ライセンス"></a>
</p>

speech.cpp は、音声のモデルを自分のコンピュータで動かします。テキストを読み上げ、録音やマイクの音声を文字に起こし、誰がどこで話しているかを見つけ、雑音を取り除き、声で会話します。1つのコマンド `speech` と、C API を持つ1つのライブラリ `libspeech` からなり、[ggml](https://github.com/ggml-org/ggml) を通して CPU、Metal、Vulkan で動きます。

- **最初の音声が速く届きます。** Apple M5 では、`qwen3-tts-0.6b` はテキストを受け取ってから 0.029 秒で最初の音声を送り、残りは再生している間に続けて届きます。
- **ほかに何もインストールする必要はありません。** Python も CUDA も使いません。`speech` はモデルを名前で取得します。モデルはコーデックを含めて1つのファイルです。
- **OpenAI の API を自分のコンピュータで使えます。** `speech serve` は OpenAI の音声 API と Realtime の文字起こしに応答するので、OpenAI のクライアントはベース URL を変えるだけで動きます。
- **公式の実装と照らし合わせています。** どのモデルも、すべての段階を公式の実装と比べて確かめています。

<p align="center">
  <img src="docs/images/page-speak.png" alt="speech serve のページの Speak タブ。Qwen3-TTS 0.6B が読み上げた文の波形と、最初の音声までの時間" width="720">
  <br>
  <sub><code>speech serve --open</code> のページです。カタログからモデルを選び、取得して試せます。</sub>
</p>

<table>
  <tr>
    <td width="50%"><img src="docs/images/page-transcribe.png" alt="Transcribe タブ。Silero VAD が発話を見つけた区間ごとに、同じ音声を Qwen3-ASR 0.6B が文字に起こしたもの"><br><sub>Transcribe は、ファイルや録音を、人が話している区間ごとに文字に起こします。</sub></td>
    <td width="50%"><img src="docs/images/page-live.png" alt="話している最中の Live タブ。最初の文は確定し、次の文は話している途中なので灰色で表示されている"><br><sub>Live は、マイクの音声を話している間に文字に起こします。灰色のテキストは、まだ話している途中の発話です。</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/images/page-talk.png" alt="Haru-4B と会話している最中の Talk タブ。話し手ごとに粒の列が並び、その下にモデルの話している言葉が表示されている" width="50%"><br><sub>Talk では、聞きながら同時に話す対話モデルと、声で会話できます。</sub></td>
  </tr>
</table>

## インストール

Apple silicon の macOS と、x86-64 の Linux では次のコマンドを実行します。

```sh
curl -fsSL https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.sh | sh
```

x64 の Windows では、PowerShell で次のコマンドを実行します。

```powershell
irm https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.ps1 | iex
```

インストーラーはアーカイブを SHA-256 で確かめ、`speech` をホームフォルダーの下に置いて `PATH` に加えます。更新するには `speech update` を実行します。Linux では、Vulkan のローダーが入っていれば Vulkan 版を、入っていなければ CPU 版を入れます。動作の条件、アンインストールの方法、[ソースからのビルド](docs/install.md#build-from-source)は [docs/install.md](docs/install.md) にあります。Web ページ向けには、リリースごとに WebAssembly 版もあります([docs/browser.md](docs/browser.md))。

## クイックスタート

1. 文を読み上げます。モデルは初回に取得されます(1.21 GB)。

   ```sh
   speech tts qwen3-tts-0.6b --voice ryan -o hello.wav "Hello. It will be sunny in Tokyo tomorrow."
   ```

2. その音声を文字に戻します(初回は 0.84 GB を取得します)。

   ```sh
   speech asr qwen3-asr-0.6b hello.wav
   ```

   ```
   Hello, it will be sunny in Tokyo tomorrow.
   ```

3. モデルを選んで、読み上げや文字起こしを試せるページを開きます。

   ```sh
   speech serve --open
   ```

`speech models` は、すべてのモデルと、言語ごとに最初に使うとよいモデルを表示します。

## モデル

| タスク | モデル | 名前 | 言語 | 得意なこと |
|---|---|---|---|---|
| 合成 | [Qwen3-TTS](docs/models/qwen3-tts.md) | `qwen3-tts-0.6b`, `qwen3-tts-1.7b` | de en es fr it ja ko pt ru zh | 名前のある9人の話者、最初の 0.08 秒からの音声。1.7B モデルは話し方の指示に従います |
| 合成 | [Irodori-TTS](docs/models/irodori-tts.md) | `irodori-tts-mf`, `irodori-tts`, `irodori-tts-large`, `irodori-tts-v5`, `irodori-tts-v5-mf` | ja | 録音の声や、言葉で説明した声で話す日本語。v5 のモデルはテキスト中のタグに従い、録音の続きも話す |
| 合成 | [Drama 3](docs/models/drama3.md) | `drama-3` | 83 言語 | 笑い声などの合図を含む、最大 16 人の話者の場面。20.8 GB。Built with Fish Audio |
| 認識 | [Qwen3-ASR](docs/models/qwen3-asr.md) | `qwen3-asr-0.6b`, `qwen3-asr-1.7b` | 30 言語 | 言語を自分で判定し、名前や用語の prompt を受け取り、20 分までを一度に認識します |
| 認識 | [ReazonSpeech](docs/models/reazonspeech.md) | `reazonspeech-v2` | ja | 句読点と時刻つきの日本語。数分の録音もまとめて認識します |
| 認識 | [Parakeet](docs/models/parakeet.md) | `parakeet-tdt_ctc-0.6b-ja`, `parakeet-tdt-0.6b-v3`, `parakeet-tdt_ctc-0.6b-ja-dialogue` | ja、ヨーロッパの 25 言語 | 時刻つきの速い認識。ヨーロッパの言語は自分で判定します。DeNA による音声対話向けのファインチューンもあります |
| 認識 | [Haas](docs/models/haas.md) | `haas-ja-v1.0`, `haas-ja-v1.0-dialogue` | ja | 句読点つきの速い日本語の認識とカスタム語彙。DeNA による音声対話向けのファインチューンもあります |
| 認識 | [Nemotron 3.5 ASR Streaming](docs/models/nemotron-asr-streaming.md) | `nemotron-3.5-asr-streaming-0.6b`, `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | 28 言語、ja | 80 ms から 1.12 秒のチャンクごとに計算します。DeNA による音声対話向けのファインチューンもあります |
| 認識 | [Nemotron 3.5 Transcribe](docs/models/nemotron-transcribe.md) | `nemotron-3.5-transcribe` | 40 言語 | 話したとおりの文字起こし。1時間までを一度に認識し、話者と単語ごとの時刻もつけられます。19.0 GB |
| 認識 | [Cohere Transcribe](docs/models/cohere-transcribe.md) | `cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano` | 14 言語 | 句読点つきの文字起こし。話したとおりにも、フィラーを除いても書け、単語ごとの時刻もつけられます。2B のモデルと 450M のモデルがあります |
| 検出 | [Silero VAD](docs/models/silero-vad.md) | `silero-vad` | 任意 | 人が話している区間。1.2 MB |
| 話者分離 | [Nemotron 3 Diarization](docs/models/nemotron-diarization.md) | `nemotron-3-diarization` | 任意 | 8人までの、誰がいつ話しているか。届く音声にも使えます |
| 音声強調 | [RE-USE](docs/models/re-use.md) | `re-use`, `re-use-laughter` | 任意 | 雑音、残響、帯域の制限を取り除きます。2つ目は笑い声を残します |
| 対話 | [Haru](docs/models/haru.md) | `haru-4b`, `haru-122b-preview` | de en es fr ja ko pt ru zh | 聞きながら話す、声での会話。研究用のモデルです。10.56 GB で、122B のモデルは 80.08 GB です。GPU に収まらない experts は CPU で計算します |

コマンドはモデルを名前で受け取り、初回に Hugging Face からファイルを取得します。ファイル、声、言語、ライセンスは [docs/models.md](docs/models.md) にあります。

## コマンドライン

| サブコマンド | すること |
|---|---|
| `speech tts` | テキストを読み上げて、WAVE ファイルか標準出力に書きます |
| `speech asr` | WAVE ファイルや、話している間のマイクの音声を文字に起こします |
| `speech vad` | 人が話している区間を書きます |
| `speech diarize` | 誰がどこで話しているかを書きます |
| `speech enhance` | 雑音などの劣化を取り除きます |
| `speech talk` | マイクを通して対話モデルと会話します |
| `speech voice` | 参照録音から声のファイルを作ります |
| `speech info`, `speech devices` | モデルファイルの中身と、モデルを動かせるデバイスを表示します |
| `speech models`, `pull`, `rm` | モデルを一覧し、取得し、削除します |
| `speech quantize` | モデルファイルを小さい重みの種類で書きます |
| `speech update` | 最新のリリースをインストールします |
| `speech serve` | OpenAI の音声 API と、試すためのページで、モデルを HTTP で提供します |
| `speech worker` | プログラム向けに、標準入出力の JSON Lines でモデルを提供します |

```sh
speech voice irodori-tts-mf me.wav me.voice.gguf
speech tts irodori-tts-mf --add-voice me=me.voice.gguf --voice me -o - < story.txt | ffplay -nodisp -autoexit -
speech asr qwen3-asr-1.7b --language ja --prompt "Claude Code、渋谷" meeting.wav
speech asr reazonspeech-v2 --vad silero-vad --live
speech enhance re-use street.wav -o clean.wav
speech talk haru-4b --live --language ja --name ハル --persona "落ち着いた話し方をする大学生。"
```

`speech info MODEL` は、モデルが受け取るオプションを表示します。どのオプションもフラグとして渡せます。すべてのサブコマンドは [docs/cli.md](docs/cli.md) にあります。

## プログラムから使う

- **HTTP。** `speech serve qwen3-tts-0.6b qwen3-asr-0.6b` は、OpenAI と同じように `POST /v1/audio/speech` と `POST /v1/audio/transcriptions` に応答し、`/v1/realtime` で Realtime の文字起こしを、対話モデル(`haru-4b` など)を渡せば `/v1/dialogue` で会話を提供します。127.0.0.1 で待ち受け、認証はありません([docs/server.md](docs/server.md))。
- **ワーカープロセス。** `speech worker MODEL` はモデルを読み込んだままにし、標準入力から1行に1つの JSON のリクエストを受け取ります([docs/worker.md](docs/worker.md))。
- **C API。** リリースのアーカイブにある `libspeech` をリンクし、`speech.h` をインクルードします([docs/c-api.md](docs/c-api.md))。

```c
speech_model * model = NULL;
speech_request * request = NULL;
speech_model_load("Qwen3-TTS-12Hz-0.6B-CustomVoice-Q8_0.gguf", NULL, &model);
speech_request_new(model, &request);
speech_request_set_text(request, "Hello.");
speech_request_set_string(request, SPEECH_OPT_VOICE, "ryan");
speech_synthesize(request, on_audio, NULL);   /* on_audio receives the samples as they are made */
```

## 精度と速度

[speech-bench](https://github.com/nyosegawa/speech-bench) で、リクエストを1つずつ処理して、Apple M5(Metal)と RTX 2080(Vulkan)で測りました。すべての重みの種類の値は、各モデルのページにあります。

合成は、日本語の 20 文で測りました。最初の音声までの時間の p50、RTFx(音声の秒数をかかった秒数で割った値で、大きいほど速い)、合成した音声を `qwen3-asr-1.7b` が聞き取ったときの CER です。RTX 2080 では、`drama-3` はエキスパートの大部分を CPU で計算しています。

| モデル | 最初の音声までの時間、M5 / RTX 2080 | RTFx | CER |
|---|---|---|---|
| `qwen3-tts-0.6b`, Q8_0 | 0.029 s / 0.029 s | 3.7 / 5.0 | 8.1% / 8.5% |
| `qwen3-tts-1.7b`, Q8_0 | 0.041 s / 0.041 s | 2.6 / 4.1 | 4.5% / 4.9% |
| `irodori-tts-mf`, F16 | 0.16 s / 0.12 s | 9.0 / 18 | 6.1% / 6.4% |
| `irodori-tts`, F16, 16 steps | 0.75 s / 0.52 s | 4.9 / 8.5 | 3.2% / 3.2% |
| `irodori-tts-large`, Q8_0, 16 steps | 2.2 s / 1.25 s | 1.7 / 3.3 | 5.4% / 5.5% |
| `irodori-tts-v5`, Q8_0 | 1.22 s / 1.08 s | 2.5 / 3.3 | 2.2% / 2.2% |
| `irodori-tts-v5-mf`, Q8_0 | 0.139 s / 0.125 s | 7.6 / 12 | 2.9% / 3.7% |
| `drama-3`, Q4_K | 0.28 s / 0.57 s | 1.1 / 0.55 | 1.8% / 2.3% |

認識の CER は、[asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)(5つの公開テストセットからなる、23 時間の日本語)で測りました。括弧内は、同じ語の別の表記を正解と認めたときの CER です。レイテンシは、短い発話1つの p50 です。

| モデル | asr-ja-bench の CER | レイテンシの p50、M5 / RTX 2080 |
|---|---|---|
| `qwen3-asr-0.6b`, Q8_0 | 9.7% (7.5%) | 0.107 s / 0.081 s |
| `qwen3-asr-1.7b`, Q8_0 | 7.5% (5.2%) | 0.257 s / 0.161 s |
| `reazonspeech-v2`, Q8_0 | 12.8% (8.6%) | 0.049 s / 0.096 s |
| `parakeet-tdt_ctc-0.6b-ja`, Q8_0 | 7.2% (3.9%) | 0.025 s / 0.047 s |
| `parakeet-tdt-0.6b-v3`, F16 | FLEURS の英語で WER 8.8% | 0.050 s / 0.083 s |
| `haas-ja-v1.0`, Q8_0 | 6.1% (3.9%) | 0.042 s / 0.097 s |
| `nemotron-3.5-transcribe`, IQ4_NL | 7.2% (5.0%) | 0.61 s / - |
| `cohere-transcribe-2.0`, Q8_0 | 5.7% (3.5%) | 0.187 s / 0.325 s |
| `cohere-transcribe-2.0-nano`, Q8_0 | 8.0% (5.0%) | 0.085 s / 0.159 s |

## ドキュメント

| ページ | 内容 |
|---|---|
| [インストール](docs/install.md) | インストーラー、更新、アンインストール、動作の条件、リリースのアーカイブ、ソースからのビルド |
| [XDNA2 実験](docs/xdna.md) | Linux の XDNA2 対応をビルドして Irodori-TTS を実行 |
| [コマンドライン](docs/cli.md) | すべてのサブコマンドとオプション |
| [モデル](docs/models.md) | カタログ、名前と重みの種類、モデルの置き場所、声、言語、ライセンス |
| [Qwen3-TTS](docs/models/qwen3-tts.md), [Irodori-TTS](docs/models/irodori-tts.md), [Drama 3](docs/models/drama3.md), [Qwen3-ASR](docs/models/qwen3-asr.md), [ReazonSpeech](docs/models/reazonspeech.md), [Parakeet](docs/models/parakeet.md), [Haas](docs/models/haas.md), [Nemotron 3.5 ASR Streaming](docs/models/nemotron-asr-streaming.md), [Nemotron 3.5 Transcribe](docs/models/nemotron-transcribe.md), [Cohere Transcribe](docs/models/cohere-transcribe.md), [Silero VAD](docs/models/silero-vad.md), [Nemotron 3 Diarization](docs/models/nemotron-diarization.md), [RE-USE](docs/models/re-use.md), [Haru](docs/models/haru.md) | 各モデルの動作、オプション、精度、重みの種類、速度 |
| [サーバーとページ](docs/server.md) | `speech serve`、OpenAI の音声 API、ページ |
| [ワーカーのプロトコル](docs/worker.md) | プログラム向けの `speech worker` |
| [C API](docs/c-api.md) | `speech.h` |
| [ブラウザ](docs/browser.md) | WebAssembly 版。Web ページの中で Silero VAD を動かします |

## ライセンス

speech.cpp は MIT ライセンスです([LICENSE](LICENSE))。モデルの重みはそれぞれの作者のもので、ライセンスは [docs/models.md](docs/models.md#licenses) にあります。商用利用や声のクローンを制限しているものもあります。
