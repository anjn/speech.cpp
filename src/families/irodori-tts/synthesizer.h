#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "codec.h"
#include "dit.h"
#include "duration.h"
#include "reference.h"
#include "sampler.h"
#include "text-cuts.h"
#include "latent-encoder.h"
#include "text-encoder.h"
#include "text-normalizer.h"
#include "tokenizer.h"

namespace irodori {

/**
 * A voice: the latent of its reference and the speaker condition the model makes of it, or a speaker-inversion
 * embedding as the speaker condition without a latent. A voice without a reference has neither and speaks as the
 * runtime's no_ref, with the null speaker of a file that holds it.
 */
struct Voice {
    std::vector<float> latent;
    int frames = 0;
    std::vector<float> speaker;
    int speaker_tokens = 0;
};

/**
 * The official runtime's cut where a sampled latent goes flat (find_flattening_point()), with its settings from the
 * model file or the request: the first frame from which `window` frames, zeros past the end, have a standard deviation
 * under `std_threshold` and a mean within `mean_threshold` of zero, or the number of frames when none does. The
 * thresholds are float32, as the runtime compares its float32 tensors with them. A request that keeps the tail is not
 * cut.
 */
struct TailCut {
    bool keep = false;
    int window = 0;
    float std_threshold = 0, mean_threshold = 0;

    TailCut() = default;
    explicit TailCut(const ModelFile & m);
    int flattening_point(const std::vector<float> & latent, int frames, int latent_dim) const;
    /**
     * Throws, naming the option, when `asked` keeps the tail and changes a setting of the cut from this one's, which
     * then has no effect.
     */
    void check(const TailCut & asked) const;
};

struct Request {
    std::string text;
    /**
     * The caption condition, one that strips to nothing being none: in v4 the caption of the voice and the way of
     * speaking (VoiceDesign), in v5 the voice caption, which describes the voice of a request without a reference.
     */
    std::string caption;
    /** v5's style caption, which describes the way of speaking; one that strips to nothing is none. */
    std::string style;
    /**
     * A continuation: the text of the audio it follows, and the latent of all of that audio, row-major
     * [frames, latent_dim]. The model is conditioned on the two texts joined and on the most recent audio that fits
     * the training clip with the new speech, which goes on from it.
     */
    std::string original_text;
    std::vector<float> history;
    uint64_t seed = 0;
    /** The sampler's steps; 0 takes the model's default (4 for MeanFlow, 40 for RF). */
    int steps = 0;
    LengthOptions length;
    /** The RF sampler's guidance and schedule; none takes the model file's. A MeanFlow model takes none. */
    std::optional<Guidance> guidance;
    /** The cut at the tail; none takes the model file's settings. */
    std::optional<TailCut> tail;
    /** The sampler's draw of noise, row-major [frames, latent_dim], instead of one from the seed. */
    std::vector<float> noise;
    /** With `noise`, the draw that the guidance's speaker noise is made of, of the voice's speaker condition's size. */
    std::vector<float> speaker_noise;
    /**
     * Told the fraction of the sampler's steps done before each step and once the last is done, while no audio
     * reaches the sink; once it answers false, synthesize() returns without audio.
     */
    std::function<bool(double done)> progress;
    /** Asked during a later piece of a chained request, after audio has passed: true once the request is to stop. */
    std::function<bool()> stopped;
    /** Optional observer for the exact latent and sample count passed to the decoder. */
    std::function<void(const std::vector<float> &, int64_t samples)> observe_decoder_input;
};

/** Where the time of one synthesis went, in seconds, and how long the speech is. */
struct Stats {
    double text = 0, sampling = 0, first_audio = 0, codec = 0;
    int tokens = 0, frames = 0;
    size_t samples = 0;
};

/**
 * Text in, 48 kHz audio out, as the official runtime makes it: the normalized text's tokens, the text
 * condition and the predicted length, the sampler from seeded noise, the tail cut where the latent goes
 * flat, and the codec decoding window by window so that the first audio comes before the rest is decoded.
 */
class Synthesizer {
public:
    /** The model at `model_path` on `backend`, its DiT attending as `attention` says or as attention_on() chooses. */
    Synthesizer(const std::string & model_path, ggml_backend_t backend, std::optional<Attention> attention = std::nullopt);
    ~Synthesizer();

    /**
     * A voice from a reference WAVE file or a voice file of this model's codec or, for an embedding, of this model
     * (voice-file.h). A voice file of another codec or model throws.
     */
    Voice load_voice(const std::string & path);
    /** Optionally prepare a loaded voice's fixed DiT speaker K/V on the current worker.
     * Call before starting synthesis. Returns false for an empty voice, an older worker,
     * CPU synthesis, a disabled cache, or an entry larger than the cache.
     */
    bool prepare_voice(const Voice & voice);
    /** A voice from the latent of its reference, row-major [frames, latent_dim]. */
    Voice voice_from_latent(std::vector<float> latent);

    /**
     * The latent of the audio a continuation follows, mono samples at `sample_rate`, as the runtime encodes its
     * continuation_wav: resampled to the codec's rate, brought to the codec's loudness and encoded.
     */
    std::vector<float> encode_history(std::vector<float> samples, int sample_rate);

    /**
     * Speaks `r.text` in `voice`, passing the audio to `sink` window by window. Returns the samples. A v5 request of
     * several sentences, with a predicted length and no noise given, speaks its first sentence alone and the rest as
     * continuations of the audio before them: all of it at once where it fits the training clip with the shortest
     * history, and otherwise in pieces of at most half the clip. A piece never ends inside an annotation.
     * generated_latent receives the new audio's latent, excluding the incoming history, on successful completion.
     */
    size_t synthesize(const Request & r, const Voice & voice, const AudioSink & sink, Stats * stats = nullptr,
                      std::vector<float> * generated_latent = nullptr);
    /** Whether the normalized past and new text fit together in the text encoder. */
    bool fits_text(const std::string & past, const std::string & text) const;

    int sample_rate() const { return codec_.sample_rate(); }
    const ModelFile & model() const { return *model_; }
    /** How the DiT attends. */
    Attention attention() const { return dit_.attention(); }
    const Codec & codec() const { return codec_; }
    /** The guidance and the cut at the tail of a request that asks for none of its own. */
    const Guidance & default_guidance() const { return sampler_.guidance(); }
    const TailCut & default_tail() const { return tail_; }
    /** Whether the file holds the null speaker, which a voice without a reference speaks with. */
    bool has_null_speaker() const { return model_->boolean("irodori-tts.duration.null_speaker"); }
    /** Whether the file holds the caption's encoder, which a request with a caption needs. */
    bool has_caption() const { return model_->boolean("irodori-tts.caption_condition"); }
    /** Whether the file holds v5's style caption, which v5-Small holds beside a voice caption and v5-Small-MF alone. */
    bool has_style() const { return model_->boolean("irodori-tts.style_condition"); }
    /** Whether the file holds the prefix encoder, which a continuation needs. */
    bool has_prefix() const { return model_->boolean("irodori-tts.prefix_condition"); }
    /** How the text is normalized. */
    Normalizer normalizer() const { return normalizer_; }

    /**
     * How the decoder sizes its windows, a short first one of 12 frames, which brings the first audio early, and the
     * later ones as it measures its speed, for a codec's frames and its decoder's margin (synthesizer.cpp says why).
     */
    static WindowRule window_rule(int hop, int sample_rate, int margin);

private:
    /** A request's settings, checked: its guidance, steps and cut at the tail, and its captions as the model encodes them. */
    struct Checked {
        Guidance guidance;
        TailCut tail;
        int steps = 0;
        bool reference = false;
        std::string caption, style;
        const char * caption_option = nullptr;
    };
    /** The conditions of one pass but its history, and the frames predicted for it where asked. */
    struct Prepared {
        Conditions c;
        float predicted = 0;
    };
    /**
     * A piece of a request's text, spoken in one pass, with its conditions, encoded once for its length and its
     * sampling, its predicted frames and its length.
     */
    struct Piece {
        TextSpan span;
        Conditions c;
        float predicted = 0;
        Length length;
    };

    Checked check(const Request & r, const Voice & voice) const;
    /** The conditions of `text`, which continues the audio of `original` where that is not empty. */
    Prepared prepare(const Checked & k, const Voice & voice, const std::string & original, const std::string & text, bool predict);
    /** The pieces a request speaks, each with its length, before any audio, so that a length refused stops it at once. */
    std::vector<Piece> plan(const Request & r, const Checked & k, const Voice & voice, Stats & st);
    /**
     * Speaks `piece` after the latent `preceding` of the audio before it, empty for a first pass, passing its audio to
     * `sink`. Returns the latent of the audio kept, or nothing once the request stops.
     */
    std::vector<float> pass(const Request & r, const Checked & k, const Voice & voice, const Piece & piece, const std::vector<float> & preceding,
                            bool first, const AudioSink & sink, Stats & st, std::chrono::steady_clock::time_point start);
    /** The tokens of `text`, which throws, naming `option`, past `most` of them, the longest of `what`. */
    std::vector<int32_t> tokens(const std::string & text, int most, const std::string & what, const char * option) const;

    ggml_backend_t backend_;
    std::unique_ptr<ModelFile> model_;
    Codec codec_;
    Tokenizer tokenizer_;
    TextEncoder text_;
    std::unique_ptr<NpuPipe> text_npu_;
    size_t text_npu_max_tokens_ = 0;
    size_t text_npu_exact_tokens_ = 0;
    bool npu_duration_ = false;
    Normalizer normalizer_;
    LatentEncoder speaker_;
    std::optional<LatentEncoder> prefix_;
    DurationPredictor duration_;
    Dit dit_;
    Sampler sampler_;
    ReferenceRules reference_;
    TailCut tail_;
    ggml_gallocr_t allocr_ = nullptr;
    struct PlainGraph;
    static constexpr size_t prepared_shape_limit_ = 20;
    std::array<std::unique_ptr<PlainGraph>, prepared_shape_limit_ + 1> plain_graphs_{};
    void prepare_graph_shapes();
    bool reuse_past_duration_ = false;
    std::vector<int32_t> past_duration_ids_;
    float past_duration_sum_ = 0;
};

}  // namespace irodori
